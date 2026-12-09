//go:build unit

package handler

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func capacityShedSSEOverloadResponse(retryAfterSec string) *http.Response {
	stream := fmt.Sprintf(
		"event: response.created\n"+
			"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_shed\"}}\n\n"+
			"event: error\n"+
			"data: {\"type\":\"error\",\"error\":{\"type\":\"service_unavailable_error\",\"code\":\"server_is_overloaded\",\"message\":\"Our servers are currently overloaded. Please try again later.\",\"headers\":{\"retry-after\":%q}}}\n\n",
		retryAfterSec,
	)
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(bytes.NewBufferString(stream)),
	}
}

func capacityShedHTTPOverloadResponse(retryAfterMs string) *http.Response {
	h := http.Header{"Content-Type": []string{"application/json"}}
	if retryAfterMs != "" {
		h.Set("Retry-After-Ms", retryAfterMs)
	}
	return &http.Response{
		StatusCode: http.StatusServiceUnavailable,
		Header:     h,
		Body: io.NopCloser(bytes.NewBufferString(
			`{"error":{"type":"service_unavailable_error","code":"server_is_overloaded","message":"Our servers are currently overloaded. Please try again later."}}`,
		)),
	}
}

func TestOpenAIGatewayHandlerResponses_LongOverloadRetryAfterSwitchesImmediately(t *testing.T) {
	gin.SetMode(gin.TestMode)

	upstream := newAstraProCapturedUpstream(capacityShedSSEOverloadResponse("315"), astra200())
	handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
	c, rec := newAstraProFailoverContext(t, astraProRequestBody)

	handler.Responses(c)

	_, accountIDs, _ := upstream.snapshot()
	require.Equal(t, []int64{1, 2}, accountIDs)
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, "completed", gjson.GetBytes(rec.Body.Bytes(), "status").String())
}

func TestOpenAIGatewayHandlerResponses_ShortOverloadRetryAfterSwitchesImmediatelyForNonPool(t *testing.T) {
	gin.SetMode(gin.TestMode)

	upstream := newAstraProCapturedUpstream(capacityShedHTTPOverloadResponse("10"), astra200())
	handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
	c, rec := newAstraProFailoverContext(t, astraProRequestBody)

	handler.Responses(c)

	_, accountIDs, _ := upstream.snapshot()
	require.Equal(t, []int64{1, 2}, accountIDs)
	require.Equal(t, http.StatusOK, rec.Code)
}

func TestOpenAIGatewayHandlerResponses_AllAccountsLongOverloadRunsPoolPassAndReturns503(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	answers := make([]*http.Response, maxTransientCapacitySwitches+1)
	for i := range answers {
		answers[i] = capacityShedSSEOverloadResponse("315")
	}
	upstream := newAstraProCapturedUpstream(answers...)
	handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
	c, rec := newAstraProFailoverContext(t, astraProRequestBody)

	handler.Responses(c)

	_, accountIDs, _ := upstream.snapshot()
	require.Len(t, accountIDs, maxTransientCapacitySwitches+1)
	require.Equal(t, []int64{1, 2, 1, 2}, accountIDs[:4])
	require.Equal(t, http.StatusServiceUnavailable, rec.Code)
	require.Equal(t, "server_is_overloaded", gjson.GetBytes(rec.Body.Bytes(), "error.code").String())
	require.Contains(t, gjson.GetBytes(rec.Body.Bytes(), "error.message").String(), "servers are currently overloaded")
}

type skipWSRecordingUpstream struct {
	service.HTTPUpstream
	mu         sync.Mutex
	accountIDs []int64
	skipWS     []bool
	answers    []*http.Response
}

func (u *skipWSRecordingUpstream) Do(req *http.Request, _ string, accountID int64, _ int) (*http.Response, error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.accountIDs = append(u.accountIDs, accountID)
	u.skipWS = append(u.skipWS, service.IsOpenAICodexWSSkipColdDial(req.Context()))
	var resp *http.Response
	if len(u.answers) > 0 {
		resp = u.answers[0]
		u.answers = u.answers[1:]
	}
	if resp == nil {
		resp = astra200()
	}
	return resp, nil
}

func TestOpenAIGatewayHandlerResponses_FailoverRetrySkipsCodexWSTransport(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	upstream := &skipWSRecordingUpstream{
		answers: []*http.Response{
			capacityShedHTTPOverloadResponse("10"),
			capacityShedHTTPOverloadResponse("10"),
			astra200(),
		},
	}
	handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
	c, rec := newAstraProFailoverContext(t, astraProRequestBody)

	handler.Responses(c)

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, []int64{1, 2, 1}, upstream.accountIDs)
	require.Equal(t, []bool{false, true, true}, upstream.skipWS, "attempt 0 keeps WS auto-upgrade while switchCount>=1 failover retries skip cold WS dial")
}

type dynamicSchedulableAccountRepo struct {
	service.AccountRepository
	mu       sync.Mutex
	accounts []service.Account
}

func (r *dynamicSchedulableAccountRepo) setSchedulable(id int64, schedulable bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.accounts {
		if r.accounts[i].ID == id {
			r.accounts[i].Schedulable = schedulable
		}
	}
}

func (r *dynamicSchedulableAccountRepo) GetByID(_ context.Context, id int64) (*service.Account, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.accounts {
		if r.accounts[i].ID == id {
			acct := r.accounts[i]
			return &acct, nil
		}
	}
	return nil, service.ErrNoAvailableAccounts
}

func (r *dynamicSchedulableAccountRepo) schedulableForPlatform(platform string) []service.Account {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]service.Account, 0, len(r.accounts))
	for _, a := range r.accounts {
		if a.Platform == platform && a.Schedulable {
			out = append(out, a)
		}
	}
	return out
}

func (r *dynamicSchedulableAccountRepo) ListSchedulableByGroupIDAndPlatform(_ context.Context, _ int64, platform string) ([]service.Account, error) {
	return r.schedulableForPlatform(platform), nil
}

func (r *dynamicSchedulableAccountRepo) ListSchedulableByPlatform(_ context.Context, platform string) ([]service.Account, error) {
	return r.schedulableForPlatform(platform), nil
}

func (r *dynamicSchedulableAccountRepo) ListSchedulableUngroupedByPlatform(_ context.Context, platform string) ([]service.Account, error) {
	return r.schedulableForPlatform(platform), nil
}

func newStickyOpenAIResponsesTestHandler(t *testing.T, repo service.AccountRepository, cache service.GatewayCache, upstream service.HTTPUpstream) *OpenAIGatewayHandler {
	t.Helper()
	cfg := &config.Config{RunMode: config.RunModeSimple}
	gatewayService := service.NewOpenAIGatewayService(
		repo,
		nil, nil, nil, nil, nil,
		cache,
		cfg,
		nil, nil, nil, nil, nil,
		upstream,
		nil, nil, nil, nil, nil, nil, nil, nil,
	)
	billingService := service.NewBillingCacheService(nil, nil, nil, nil, nil, nil, cfg, nil)
	t.Cleanup(billingService.Stop)
	concurrencyService := service.NewConcurrencyService(nil)
	handler := NewOpenAIGatewayHandler(
		gatewayService,
		concurrencyService,
		billingService,
		service.NewAPIKeyService(nil, nil, nil, nil, nil, nil, cfg),
		nil, nil, nil, nil,
		cfg,
	)
	handler.maxAccountSwitches = 10
	return handler
}

func newTwoOAuthAccounts() []service.Account {
	return []service.Account{
		{
			ID:            1,
			Name:          "sticky-account-1",
			Platform:      service.PlatformOpenAI,
			Type:          service.AccountTypeOAuth,
			Status:        service.StatusActive,
			Schedulable:   true,
			Priority:      0,
			Credentials:   map[string]any{"access_token": "token-1"},
			AccountGroups: []service.AccountGroup{{AccountID: 1, GroupID: 3132}},
		},
		{
			ID:            2,
			Name:          "sticky-account-2",
			Platform:      service.PlatformOpenAI,
			Type:          service.AccountTypeOAuth,
			Status:        service.StatusActive,
			Schedulable:   true,
			Priority:      1,
			Credentials:   map[string]any{"access_token": "token-2"},
			AccountGroups: []service.AccountGroup{{AccountID: 2, GroupID: 3132}},
		},
	}
}

func TestOpenAIGatewayHandlerResponses_StickyPoolPassRotatesAwayFromLastFailedAccount(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	repo := &dynamicSchedulableAccountRepo{accounts: newTwoOAuthAccounts()}
	cache := &stickyWritebackCache{accountID: 1}
	upstream := newAstraProCapturedUpstream(
		capacityShedHTTPOverloadResponse("10"), // Pass 0: acct 1 (sticky)
		capacityShedHTTPOverloadResponse("10"), // Pass 0: acct 2 (sticky rebinds to 2)
		capacityShedHTTPOverloadResponse("10"), // Pass 1: must pick acct 1, NOT immediately re-pick acct 2
		astra200(),                             // Pass 1: deferred acct 2 released and succeeds
	)
	handler := newStickyOpenAIResponsesTestHandler(t, repo, cache, upstream)
	c, rec := newAstraProFailoverContext(t, astraProRequestBody)
	c.Request.Header.Set("session_id", "sticky-pass-rotate-sess")

	handler.Responses(c)

	_, accountIDs, _ := upstream.snapshot()
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, []int64{1, 2, 1, 2}, accountIDs, "pass boundary must not immediately re-pick sticky-bound account 2")
}

type callbackUpstream struct {
	service.HTTPUpstream
	doFunc func(req *http.Request, accountID int64) (*http.Response, error)
}

func (u *callbackUpstream) Do(req *http.Request, _ string, accountID int64, _ int) (*http.Response, error) {
	return u.doFunc(req, accountID)
}

func TestOpenAIGatewayHandlerResponses_StickyPoolPassFallsBackToDeferredAccountWhenOthersUnavailable(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	repo := &dynamicSchedulableAccountRepo{accounts: newTwoOAuthAccounts()}
	cache := &stickyWritebackCache{accountID: 1}
	var attempts []int64
	upstream := &callbackUpstream{
		doFunc: func(_ *http.Request, accountID int64) (*http.Response, error) {
			attempts = append(attempts, accountID)
			switch len(attempts) {
			case 1:
				return capacityShedHTTPOverloadResponse("10"), nil
			case 2:
				// Simulate account 1 becoming unschedulable before Pass 1 starts:
				// only deferred account 2 remains, so ReleaseDeferred must fall back to 2.
				repo.setSchedulable(1, false)
				return capacityShedHTTPOverloadResponse("10"), nil
			default:
				return astra200(), nil
			}
		},
	}
	handler := newStickyOpenAIResponsesTestHandler(t, repo, cache, upstream)
	c, rec := newAstraProFailoverContext(t, astraProRequestBody)
	c.Request.Header.Set("session_id", "sticky-pass-fallback-sess")

	handler.Responses(c)

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, []int64{1, 2, 2}, attempts)
}

func TestOpenAIGatewayHandlerResponses_TransientFailoverPreservesStickyUntilAlternateSucceeds(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	t.Run("all_attempts_503_keeps_original_sticky_binding", func(t *testing.T) {
		repo := &dynamicSchedulableAccountRepo{accounts: newTwoOAuthAccounts()}
		cache := &stickyWritebackCache{accountID: 1}
		answers := make([]*http.Response, maxTransientCapacitySwitches+1)
		for i := range answers {
			answers[i] = capacityShedHTTPOverloadResponse("10")
		}
		upstream := newAstraProCapturedUpstream(answers...)
		handler := newStickyOpenAIResponsesTestHandler(t, repo, cache, upstream)
		c, rec := newAstraProFailoverContext(t, astraProRequestBody)
		c.Request.Header.Set("session_id", "sticky-preserve-exhausted-sess")

		handler.Responses(c)

		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
		require.Equal(t, int64(1), cache.accountID, "failed transient failover attempts must never overwrite original sticky account 1")
	})

	t.Run("alternate_account_success_updates_sticky_binding", func(t *testing.T) {
		repo := &dynamicSchedulableAccountRepo{accounts: newTwoOAuthAccounts()}
		cache := &stickyWritebackCache{accountID: 1}
		var stickyDuringAcct2 int64
		upstream := &callbackUpstream{
			doFunc: func(_ *http.Request, accountID int64) (*http.Response, error) {
				if accountID == 1 {
					return capacityShedHTTPOverloadResponse("10"), nil
				}
				stickyDuringAcct2 = cache.accountID
				return astra200(), nil
			},
		}
		handler := newStickyOpenAIResponsesTestHandler(t, repo, cache, upstream)
		c, rec := newAstraProFailoverContext(t, astraProRequestBody)
		c.Request.Header.Set("session_id", "sticky-rebind-on-success-sess")

		handler.Responses(c)

		require.Equal(t, http.StatusOK, rec.Code)
		require.Equal(t, int64(1), stickyDuringAcct2, "sticky binding must still point to account 1 before alternate account 2 succeeds")
		require.Equal(t, int64(2), cache.accountID, "sticky binding should update to account 2 once account 2 succeeds")
	})
}
