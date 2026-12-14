//go:build unit

package handler

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/model"
	"github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"go.uber.org/zap"
)

const (
	preContentHandlerCreated = `data: {"type":"response.created","response":{"id":"resp_pc","object":"response","model":"gpt-5.4","status":"in_progress","output":[]}}` + "\n\n"
	preContentHandlerFailed  = `data: {"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"An error occurred while processing your request."}}}` + "\n\n"
	preContentHandlerSuccess = preContentHandlerCreated +
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","content":[]}}` + "\n\n" +
		`data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"answer from second account"}` + "\n\n" +
		`data: {"type":"response.completed","response":{"id":"resp_pc","object":"response","model":"gpt-5.4","status":"completed","output":[],"usage":{"input_tokens":3,"output_tokens":4,"total_tokens":7}}}` + "\n\n"
)

// preContentFailoverUpstream hands each upstream request to respond, which
// gets the 1-based call number.
type preContentFailoverUpstream struct {
	service.HTTPUpstream
	mu      sync.Mutex
	hits    []int64
	respond func(call int) (*http.Response, error)
}

func (u *preContentFailoverUpstream) Do(req *http.Request, _ string, accountID int64, _ int) (*http.Response, error) {
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
	}
	u.mu.Lock()
	u.hits = append(u.hits, accountID)
	call := len(u.hits)
	u.mu.Unlock()
	return u.respond(call)
}

func (u *preContentFailoverUpstream) calls() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return len(u.hits)
}

func preContentSSEResponse(body io.ReadCloser) *http.Response {
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: body}
}

// preContentStallThenFail stalls past one keepalive tick after the first event
// and then fails with failed.
func preContentStallThenFail(failed string) *http.Response {
	pr, pw := io.Pipe()
	go func() {
		_, _ = io.WriteString(pw, preContentHandlerCreated)
		time.Sleep(1300 * time.Millisecond)
		_, _ = io.WriteString(pw, failed)
		_ = pw.Close()
	}()
	return preContentSSEResponse(pr)
}

type unexpectedEOFReader struct{}

func (unexpectedEOFReader) Read([]byte) (int, error) { return 0, io.ErrUnexpectedEOF }

type preContentFailoverScenario struct {
	accounts    []service.Account
	respond     func(call int) (*http.Response, error)
	passthrough *service.ErrorPassthroughService
	requestBody string
}

func preContentAccounts(count int) []service.Account {
	accounts := make([]service.Account, 0, count)
	for i := 0; i < count; i++ {
		accounts = append(accounts, service.Account{
			ID: int64(9201 + i), Name: "openai-apikey", Platform: service.PlatformOpenAI, Type: service.AccountTypeAPIKey,
			Status: service.StatusActive, Schedulable: true, Concurrency: 1, Priority: i + 1,
			Credentials: map[string]any{"api_key": "sk-test", "base_url": "http://upstream.example"},
		})
	}
	return accounts
}

func servePreContentFailoverMessages(t *testing.T, accountCount int) (*httptest.ResponseRecorder, *preContentFailoverUpstream) {
	t.Helper()
	return serveMessagesScenario(t, preContentFailoverScenario{
		accounts: preContentAccounts(accountCount),
		respond: func(call int) (*http.Response, error) {
			if call == 1 {
				return preContentStallThenFail(preContentHandlerFailed), nil
			}
			return preContentSSEResponse(io.NopCloser(strings.NewReader(preContentHandlerSuccess))), nil
		},
	})
}

func serveMessagesScenario(t *testing.T, sc preContentFailoverScenario) (*httptest.ResponseRecorder, *preContentFailoverUpstream) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	groupID := int64(9101)
	repo := &grokCredentialHandlerRepo{accounts: sc.accounts, missingOnGet: map[int64]bool{}}
	upstream := &preContentFailoverUpstream{respond: sc.respond}
	cfg := &config.Config{RunMode: config.RunModeSimple}
	cfg.Gateway.MaxAccountSwitches = 3
	cfg.Gateway.StreamKeepaliveInterval = 1
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	billingCache := service.NewBillingCacheService(nil, nil, nil, nil, nil, nil, cfg, nil)
	t.Cleanup(billingCache.Stop)
	gateway := service.NewOpenAIGatewayService(
		repo, nil, nil, nil, nil, nil, nil, cfg, nil, nil,
		service.NewBillingService(cfg, nil), nil, billingCache, upstream,
		&service.DeferredService{}, nil, nil, nil, nil, nil, nil, nil,
	)
	cache := &concurrencyCacheMock{
		acquireUserSlotFn:    func(context.Context, int64, int, string) (bool, error) { return true, nil },
		acquireAccountSlotFn: func(context.Context, int64, int, string) (bool, error) { return true, nil },
	}
	h := NewOpenAIGatewayHandler(gateway, service.NewConcurrencyService(cache), billingCache, &service.APIKeyService{}, nil, sc.passthrough, nil, nil, cfg)
	apiKey := &service.APIKey{
		ID: 9102, GroupID: &groupID,
		User:  &service.User{ID: 9103, Status: service.StatusActive},
		Group: &service.Group{ID: groupID, Platform: service.PlatformOpenAI, Status: service.StatusActive, AllowMessagesDispatch: true},
	}
	router := gin.New()
	router.Use(func(c *gin.Context) {
		c.Set(string(middleware.ContextKeyAPIKey), apiKey)
		c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: apiKey.User.ID, Concurrency: 1})
		service.BindErrorPassthroughService(c, sc.passthrough)
		c.Next()
	})
	router.POST("/v1/messages", h.Messages)

	rec := httptest.NewRecorder()
	requestBody := sc.requestBody
	if requestBody == "" {
		requestBody = `{"model":"gpt-5.4","max_tokens":32,"messages":[{"role":"user","content":"hello"}],"stream":true}`
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(requestBody))
	req.Header.Set("Content-Type", "application/json")
	router.ServeHTTP(rec, req)
	return rec, upstream
}

// requireEndsWithSSEError checks that a response already committed as SSE ends
// with an Anthropic error event and never carries a bare JSON line.
func requireEndsWithSSEError(t *testing.T, body string) {
	t.Helper()
	lastEvent := body[strings.LastIndex(strings.TrimRight(body, "\n"), "\n\n")+2:]
	require.True(t, strings.HasPrefix(lastEvent, "event: error\ndata: {"), "last event: %q", lastEvent)
	require.Contains(t, lastEvent, `"type":"error"`)
	for _, line := range strings.Split(body, "\n") {
		require.False(t, strings.HasPrefix(line, "{"), "bare JSON line in SSE body: %q", line)
	}
}

func TestOpenAIMessagesFailsOverAfterKeepaliveOnlyWrite(t *testing.T) {
	rec, upstream := servePreContentFailoverMessages(t, 2)

	body := rec.Body.String()
	require.Equal(t, 2, upstream.calls(), "body: %q", body)
	require.Equal(t, 1, strings.Count(body, "event: message_start"), "body: %q", body)
	require.Contains(t, body, "answer from second account")
}

func TestOpenAIMessagesKeepaliveThenFailoverExhaustedEndsWithSSEError(t *testing.T) {
	rec, upstream := servePreContentFailoverMessages(t, 1)

	body := rec.Body.String()
	require.Equal(t, 1, upstream.calls(), "body: %q", body)
	require.Contains(t, body, "event: ping")
	requireEndsWithSSEError(t, body)
}

func TestOpenAIMessagesFailoverThenSecondAccountReadErrorEndsWithSSEError(t *testing.T) {
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts: preContentAccounts(2),
		respond: func(call int) (*http.Response, error) {
			if call == 1 {
				return preContentStallThenFail(preContentHandlerFailed), nil
			}
			return preContentSSEResponse(io.NopCloser(unexpectedEOFReader{})), nil
		},
	})

	body := rec.Body.String()
	require.Equal(t, 2, upstream.calls(), "body: %q", body)
	require.NotContains(t, body, "message_start")
	requireEndsWithSSEError(t, body)
}

func TestOpenAIMessagesFailoverThenSecondAccountCredentialErrorEndsWithSSEError(t *testing.T) {
	accounts := preContentAccounts(2)
	accounts[1].Credentials = map[string]any{"base_url": "http://upstream.example"}
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts: accounts,
		respond: func(call int) (*http.Response, error) {
			return preContentStallThenFail(preContentHandlerFailed), nil
		},
	})

	body := rec.Body.String()
	require.Equal(t, 1, upstream.calls(), "body: %q", body)
	require.NotContains(t, body, "message_start")
	requireEndsWithSSEError(t, body)
}

func TestOpenAIMessagesSlotAcquireFailureAfterKeepaliveIsSSE(t *testing.T) {
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	c.Header("Content-Type", "text/event-stream")
	_, err := io.WriteString(c.Writer, "event: ping\ndata: {\"type\":\"ping\"}\n\n")
	require.NoError(t, err)
	streamStarted := true

	h := &OpenAIGatewayHandler{}
	selection := &service.AccountSelectionResult{Account: &service.Account{ID: 9201}}
	_, result := h.acquireResponsesAccountSlot(c, nil, "", selection, true, &streamStarted, zap.NewNop())

	require.Equal(t, openAISlotAcquireFailed, result)
	body := rec.Body.String()
	lastEvent := body[strings.LastIndex(strings.TrimRight(body, "\n"), "\n\n")+2:]
	require.True(t, strings.HasPrefix(lastEvent, "event: error\ndata: {"), "last event: %q", lastEvent)
}

func newFailedFrameCodeRule(code string) *service.ErrorPassthroughService {
	status := http.StatusTeapot
	rule := &model.ErrorPassthroughRule{
		ID: 1, Name: "frame code rule", Enabled: true, Priority: 1,
		Keywords: []string{code}, MatchMode: model.MatchModeAny,
		Platforms: []string{model.PlatformOpenAI}, ResponseCode: &status, PassthroughBody: true,
	}
	return service.NewErrorPassthroughService(&errorPassthroughRepoStub{rules: []*model.ErrorPassthroughRule{rule}}, nil)
}

// A failed frame that triggers a failover is no longer written in-band, so its
// passthrough rule has to apply once the failover is exhausted. The rule is
// keyed on the frame's own code, which the generic failover envelope lacks.
func TestOpenAIMessagesFailoverExhaustedAppliesFailedFrameRule(t *testing.T) {
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts:    preContentAccounts(1),
		passthrough: newFailedFrameCodeRule("rate_limit_exceeded"),
		respond: func(call int) (*http.Response, error) {
			failed := `data: {"type":"response.failed","response":{"status":"failed","error":{"code":"rate_limit_exceeded","message":"Rate limit reached for gpt-5.4"}}}` + "\n\n"
			return preContentSSEResponse(io.NopCloser(strings.NewReader(preContentHandlerCreated + failed))), nil
		},
	})

	body := rec.Body.String()
	t.Logf("status=%d body=%q", rec.Code, body)
	require.Equal(t, 1, upstream.calls(), "body: %q", body)
	require.Equal(t, http.StatusTeapot, rec.Code, "body: %q", body)
	require.Equal(t, "upstream_error", gjson.Get(body, "error.type").String(), "body: %q", body)
	require.Equal(t, "Rate limit reached for gpt-5.4", gjson.Get(body, "error.message").String(), "body: %q", body)
}

const preContentRateLimitFailed = `data: {"type":"response.failed","response":{"status":"failed","error":{"code":"rate_limit_exceeded","message":"Rate limit reached for gpt-5.4"}}}` + "\n\n"

func requireFailedFrameRuleJSON(t *testing.T, rec *httptest.ResponseRecorder) {
	t.Helper()
	body := rec.Body.String()
	t.Logf("status=%d content-type=%q body=%q", rec.Code, rec.Header().Get("Content-Type"), body)
	require.Equal(t, http.StatusTeapot, rec.Code, "body: %q", body)
	require.Contains(t, rec.Header().Get("Content-Type"), "application/json")
	require.Equal(t, "upstream_error", gjson.Get(body, "error.type").String(), "body: %q", body)
	require.Equal(t, "Rate limit reached for gpt-5.4", gjson.Get(body, "error.message").String(), "body: %q", body)
}

// The failed frame is the first event of the stream, so it triggers the
// failover before any output and used to reach the generic mapping unchecked.
func TestOpenAIMessagesFirstEventFailedFrameExhaustedAppliesRule(t *testing.T) {
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts:    preContentAccounts(1),
		passthrough: newFailedFrameCodeRule("rate_limit_exceeded"),
		respond: func(call int) (*http.Response, error) {
			return preContentSSEResponse(io.NopCloser(strings.NewReader(preContentRateLimitFailed))), nil
		},
	})

	require.Equal(t, 1, upstream.calls())
	requireFailedFrameRuleJSON(t, rec)
}

func TestOpenAIMessagesNonStreamFailedFrameExhaustedAppliesRule(t *testing.T) {
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts:    preContentAccounts(1),
		passthrough: newFailedFrameCodeRule("rate_limit_exceeded"),
		requestBody: `{"model":"gpt-5.4","max_tokens":32,"messages":[{"role":"user","content":"hello"}],"stream":false}`,
		respond: func(call int) (*http.Response, error) {
			return preContentSSEResponse(io.NopCloser(strings.NewReader(preContentHandlerCreated + preContentRateLimitFailed))), nil
		},
	})

	require.Equal(t, 1, upstream.calls())
	requireFailedFrameRuleJSON(t, rec)
}

// A failover triggered by an HTTP status keeps the built-in exhaustion mapping:
// no passthrough rule is looked up for it.
func TestOpenAIMessagesHTTPStatusFailoverExhaustedIgnoresPassthroughRule(t *testing.T) {
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts:    preContentAccounts(1),
		passthrough: newFailedFrameCodeRule("rate_limit_exceeded"),
		respond: func(call int) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusBadGateway,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"error":{"code":"rate_limit_exceeded","message":"Rate limit reached for gpt-5.4"}}`)),
			}, nil
		},
	})

	body := rec.Body.String()
	t.Logf("status=%d body=%q", rec.Code, body)
	require.Equal(t, 1, upstream.calls(), "body: %q", body)
	require.NotEqual(t, http.StatusTeapot, rec.Code, "body: %q", body)
	require.Equal(t, "Upstream service temporarily unavailable", gjson.Get(body, "error.message").String(), "body: %q", body)
}

type e2eTimingStickyCacheStub struct {
	service.GatewayCache
	mu       sync.Mutex
	sessions map[string]int64
}

func (c *e2eTimingStickyCacheStub) GetSessionAccountID(_ context.Context, groupID int64, sessionHash string) (int64, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if id, ok := c.sessions[sessionHash]; ok {
		return id, nil
	}
	return 0, nil
}

func (c *e2eTimingStickyCacheStub) SetSessionAccountID(_ context.Context, _ int64, sessionHash string, accountID int64, _ time.Duration) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.sessions == nil {
		c.sessions = make(map[string]int64)
	}
	c.sessions[sessionHash] = accountID
	return nil
}

func (c *e2eTimingStickyCacheStub) RefreshSessionTTL(_ context.Context, _ int64, _ string, _ time.Duration) error {
	return nil
}

func (c *e2eTimingStickyCacheStub) DeleteSessionAccountID(_ context.Context, _ int64, sessionHash string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.sessions, sessionHash)
	return nil
}

func TestOpenAIUsageResultWithE2ETimingShallowCopy(t *testing.T) {
	require.Nil(t, openAIUsageResultWithE2ETiming(nil, time.Now(), time.Now()))

	singleTTFT := 25
	orig := &service.OpenAIForwardResult{
		Model:        "gpt-5.4",
		Duration:     40 * time.Millisecond,
		FirstTokenMs: &singleTTFT,
	}
	requestStart := time.Now().Add(-200 * time.Millisecond)
	forwardStart := requestStart.Add(150 * time.Millisecond)

	usageRes := openAIUsageResultWithE2ETiming(orig, requestStart, forwardStart)
	require.NotNil(t, usageRes)
	require.NotSame(t, orig, usageRes)
	require.NotSame(t, orig.FirstTokenMs, usageRes.FirstTokenMs)
	require.Equal(t, 40*time.Millisecond, orig.Duration, "must not mutate original result Duration")
	require.Equal(t, 25, *orig.FirstTokenMs, "must not mutate original result FirstTokenMs")
	require.GreaterOrEqual(t, usageRes.Duration, 195*time.Millisecond)
	require.NotNil(t, usageRes.FirstTokenMs)
	require.Equal(t, 175, *usageRes.FirstTokenMs)
}

func TestOpenAIHTTPFailover_RecordsE2EUsageTimingWhileKeepingSingleAttemptScheduleTTFT(t *testing.T) {
	gin.SetMode(gin.TestMode)
	service.EnableOpenAIAdvancedSchedulerStickyWeightedForTest(t)

	const (
		attempt1Delay = 160 * time.Millisecond
		attempt2Delay = 20 * time.Millisecond
		// Threshold sits strictly between single-attempt TTFT (~20ms) and E2E TTFT (>=180ms).
		stickyEscapeThresholdMs = 100
	)

	endpoints := []struct {
		name     string
		path     string
		body     string
		register func(r *gin.Engine, h *OpenAIGatewayHandler)
	}{
		{
			name: "responses",
			path: "/v1/responses",
			body: `{"model":"gpt-5.4","prompt_cache_key":"pck-e2e-resp","input":"hello","stream":true}`,
			register: func(r *gin.Engine, h *OpenAIGatewayHandler) {
				r.POST("/v1/responses", h.Responses)
			},
		},
		{
			name: "messages",
			path: "/v1/messages",
			body: `{"model":"gpt-5.4","max_tokens":32,"metadata":{"user_id":"user-e2e-msg"},"messages":[{"role":"user","content":"hello"}],"stream":true}`,
			register: func(r *gin.Engine, h *OpenAIGatewayHandler) {
				r.POST("/v1/messages", h.Messages)
			},
		},
		{
			name: "chat_completions",
			path: "/v1/chat/completions",
			body: `{"model":"gpt-5.4","prompt_cache_key":"pck-e2e-chat","messages":[{"role":"user","content":"hello"}],"stream":true}`,
			register: func(r *gin.Engine, h *OpenAIGatewayHandler) {
				r.POST("/v1/chat/completions", h.ChatCompletions)
			},
		},
	}

	for _, ep := range endpoints {
		t.Run(ep.name, func(t *testing.T) {
			groupID := int64(9301)
			accounts := preContentAccounts(2)
			repo := &grokCredentialHandlerRepo{accounts: accounts, missingOnGet: map[int64]bool{}}
			usageRepo := &openAIWSUsageHandlerUsageLogRepoStub{created: make(chan *service.UsageLog, 4)}
			stickyCache := &e2eTimingStickyCacheStub{}

			upstream := &preContentFailoverUpstream{
				respond: func(call int) (*http.Response, error) {
					if call == 1 {
						// Attempt 1 stalls before failing with 503 overload (streaming pre-content overload on chat too).
						pr, pw := io.Pipe()
						go func() {
							_, _ = io.WriteString(pw, preContentHandlerCreated)
							time.Sleep(attempt1Delay)
							_, _ = io.WriteString(pw, `data: {"type":"response.failed","response":{"status":"failed","error":{"code":"server_is_overloaded","message":"Our servers are currently overloaded."}}}`+"\n\n")
							_ = pw.Close()
						}()
						return preContentSSEResponse(pr), nil
					}
					// Attempt 2 (and sticky Request 2) emits its response after attempt2Delay so all
					// 3 HTTP entrypoints record a positive single-attempt TTFT well below the escape threshold.
					pr, pw := io.Pipe()
					go func() {
						time.Sleep(attempt2Delay)
						_, _ = io.WriteString(pw, preContentHandlerCreated)
						_, _ = io.WriteString(pw, `data: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","content":[]}}`+"\n\n")
						_, _ = io.WriteString(pw, `data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"ok"}`+"\n\n")
						_, _ = io.WriteString(pw, `data: {"type":"response.completed","response":{"id":"resp_ok","object":"response","model":"gpt-5.4","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}}`+"\n\n")
						_ = pw.Close()
					}()
					return preContentSSEResponse(pr), nil
				},
			}

			cfg := &config.Config{RunMode: config.RunModeSimple}
			cfg.Default.RateMultiplier = 1
			cfg.Gateway.MaxAccountSwitches = 3
			cfg.Gateway.OpenAIScheduler.StickyEscapeEnabled = true
			cfg.Gateway.OpenAIScheduler.StickyEscapeTTFTMs = stickyEscapeThresholdMs
			cfg.Security.URLAllowlist.AllowInsecureHTTP = true

			billingCache := service.NewBillingCacheService(nil, nil, nil, nil, nil, nil, cfg, nil)
			t.Cleanup(billingCache.Stop)
			gateway := service.NewOpenAIGatewayService(
				repo, usageRepo, nil, nil, nil, nil, stickyCache, cfg, nil, nil,
				service.NewBillingService(cfg, nil), nil, billingCache, upstream,
				&service.DeferredService{}, nil, nil, nil, nil, nil, nil, nil,
			)
			cache := &concurrencyCacheMock{
				acquireUserSlotFn:    func(context.Context, int64, int, string) (bool, error) { return true, nil },
				acquireAccountSlotFn: func(context.Context, int64, int, string) (bool, error) { return true, nil },
			}
			h := NewOpenAIGatewayHandler(gateway, service.NewConcurrencyService(cache), billingCache, &service.APIKeyService{}, nil, nil, nil, nil, cfg)

			apiKey := &service.APIKey{
				ID: 9302, GroupID: &groupID,
				User:  &service.User{ID: 9303, Status: service.StatusActive},
				Group: &service.Group{ID: groupID, Platform: service.PlatformOpenAI, Status: service.StatusActive, AllowMessagesDispatch: true},
			}

			var capturedOpsTTFT int64
			router := gin.New()
			router.Use(func(c *gin.Context) {
				c.Set(string(middleware.ContextKeyAPIKey), apiKey)
				c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: apiKey.User.ID, Concurrency: 1})
				c.Next()
				capturedOpsTTFT, _ = getContextInt64(c, service.OpsTimeToFirstTokenMsKey)
			})
			ep.register(router, h)

			// Request 1: fails on Account 1 after attempt1Delay, succeeds on Account 2 after attempt2Delay.
			rec1 := httptest.NewRecorder()
			req1 := httptest.NewRequest(http.MethodPost, ep.path, bytes.NewBufferString(ep.body))
			req1.Header.Set("Content-Type", "application/json")
			req1.Header.Set("session_id", "sess-e2e-"+ep.name)
			router.ServeHTTP(rec1, req1)
			require.Equal(t, http.StatusOK, rec1.Code, "body: %s", rec1.Body.String())
			require.Equal(t, 2, upstream.calls(), "expected failover from account 1 to account 2")

			var log1 *service.UsageLog
			select {
			case log1 = <-usageRepo.created:
			case <-time.After(3 * time.Second):
				t.Fatal("timed out waiting for UsageLog")
			}
			upstream.mu.Lock()
			require.Len(t, upstream.hits, 2)
			firstHitAccount, winnerAccount := upstream.hits[0], upstream.hits[1]
			upstream.mu.Unlock()
			require.NotEqual(t, firstHitAccount, winnerAccount, "failover must switch to a different account")

			minExpectedE2EMs := int((attempt1Delay + attempt2Delay).Milliseconds()) - 15
			require.Equal(t, winnerAccount, log1.AccountID)
			require.NotNil(t, log1.DurationMs)
			require.GreaterOrEqual(t, *log1.DurationMs, minExpectedE2EMs, "usage_logs duration_ms must reflect full E2E duration")
			require.NotNil(t, log1.FirstTokenMs)
			require.GreaterOrEqual(t, *log1.FirstTokenMs, minExpectedE2EMs, "usage_logs first_token_ms must reflect preAttemptMs + singleAttemptTTFT")
			require.GreaterOrEqual(t, capturedOpsTTFT, int64(minExpectedE2EMs), "OpsTimeToFirstTokenMsKey must match E2E TTFT")

			// Request 2 with the same sticky session must NOT escape winnerAccount under StickyEscapeTTFTMs=100ms,
			// proving ReportOpenAIAccountScheduleResult received winnerAccount's single-attempt TTFT (~20ms), not E2E (~180ms).
			rec2 := httptest.NewRecorder()
			req2 := httptest.NewRequest(http.MethodPost, ep.path, bytes.NewBufferString(ep.body))
			req2.Header.Set("Content-Type", "application/json")
			req2.Header.Set("session_id", "sess-e2e-"+ep.name)
			router.ServeHTTP(rec2, req2)
			require.Equal(t, http.StatusOK, rec2.Code)
			require.Equal(t, 3, upstream.calls())
			upstream.mu.Lock()
			thirdHitAccount := upstream.hits[2]
			upstream.mu.Unlock()
			require.Equal(t, winnerAccount, thirdHitAccount, "winnerAccount must keep sticky binding when single-attempt TTFT < threshold")
			require.Equal(t, int64(1), gateway.SnapshotOpenAIAccountSchedulerMetrics().StickySessionHitTotal,
				"scheduler TTFT EWMA must not be polluted by failover E2E TTFT")
		})
	}
}
