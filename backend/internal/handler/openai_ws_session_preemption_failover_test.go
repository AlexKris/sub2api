//go:build unit

package handler

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	coderws "github.com/coder/websocket"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

type wsPreemptionTestAccountRepo struct {
	service.AccountRepository
	accounts []service.Account
}

func (r *wsPreemptionTestAccountRepo) filterPlatforms(platforms []string) []service.Account {
	out := make([]service.Account, 0, len(r.accounts))
	for _, a := range r.accounts {
		if a.Schedulable && slices.Contains(platforms, a.Platform) {
			out = append(out, a)
		}
	}
	return out
}

func (r *wsPreemptionTestAccountRepo) ListSchedulableByPlatform(_ context.Context, platform string) ([]service.Account, error) {
	return r.filterPlatforms([]string{platform}), nil
}

func (r *wsPreemptionTestAccountRepo) ListSchedulableByGroupIDAndPlatform(_ context.Context, _ int64, platform string) ([]service.Account, error) {
	return r.filterPlatforms([]string{platform}), nil
}

func (r *wsPreemptionTestAccountRepo) ListSchedulableUngroupedByPlatform(_ context.Context, platform string) ([]service.Account, error) {
	return r.filterPlatforms([]string{platform}), nil
}

func (r *wsPreemptionTestAccountRepo) ListSchedulableByPlatforms(_ context.Context, platforms []string) ([]service.Account, error) {
	return r.filterPlatforms(platforms), nil
}

func (r *wsPreemptionTestAccountRepo) ListSchedulableByGroupIDAndPlatforms(_ context.Context, _ int64, platforms []string) ([]service.Account, error) {
	return r.filterPlatforms(platforms), nil
}

func (r *wsPreemptionTestAccountRepo) ListSchedulableUngroupedByPlatforms(_ context.Context, platforms []string) ([]service.Account, error) {
	return r.filterPlatforms(platforms), nil
}

func (r *wsPreemptionTestAccountRepo) GetByID(_ context.Context, id int64) (*service.Account, error) {
	for i := range r.accounts {
		if r.accounts[i].ID == id {
			acct := r.accounts[i]
			return &acct, nil
		}
	}
	return nil, service.ErrNoAvailableAccounts
}

func (r *wsPreemptionTestAccountRepo) SetRateLimited(context.Context, int64, time.Time) error {
	return nil
}

func newOAuthWSPreemptionTestServer(
	t *testing.T,
	accounts []service.Account,
	upstreamWSURL string,
	compositePool bool,
) string {
	t.Helper()

	cfg := &config.Config{}
	cfg.RunMode = config.RunModeSimple
	cfg.Default.RateMultiplier = 1
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.Enabled = true
	cfg.Gateway.OpenAIWS.OAuthEnabled = true
	cfg.Gateway.OpenAIWS.APIKeyEnabled = true
	cfg.Gateway.OpenAIWS.ResponsesWebsocketsV2 = true
	cfg.Gateway.OpenAIWS.ModeRouterV2Enabled = false
	cfg.Gateway.OpenAIWS.DialTimeoutSeconds = 3
	cfg.Gateway.OpenAIWS.ReadTimeoutSeconds = 5
	cfg.Gateway.OpenAIWS.WriteTimeoutSeconds = 3
	cfg.Gateway.OpenAIWS.IngressInterTurnIdleTimeoutSeconds = 5
	cfg.Gateway.MaxAccountSwitches = 10

	accountRepo := &wsPreemptionTestAccountRepo{accounts: accounts}
	rateLimitSvc := service.NewRateLimitService(accountRepo, nil, cfg, nil, nil)
	billingCacheSvc := service.NewBillingCacheService(nil, nil, nil, nil, nil, nil, cfg, nil)
	t.Cleanup(billingCacheSvc.Stop)

	gatewaySvc := service.NewOpenAIGatewayService(
		accountRepo, nil, nil, nil, nil, nil, nil, cfg, nil, nil,
		service.NewBillingService(cfg, nil), rateLimitSvc, billingCacheSvc,
		nil, &service.DeferredService{},
		nil, nil, nil, nil, nil, nil, nil,
	)
	gatewaySvc.RedirectOpenAIWSConnPoolForTest(t, upstreamWSURL)

	concurrencyCache := &concurrencyCacheMock{
		acquireUserSlotFn: func(context.Context, int64, int, string) (bool, error) {
			return true, nil
		},
		acquireAccountSlotFn: func(context.Context, int64, int, string) (bool, error) {
			return true, nil
		},
	}
	h := &OpenAIGatewayHandler{
		gatewayService:      gatewaySvc,
		billingCacheService: billingCacheSvc,
		apiKeyService:       &service.APIKeyService{},
		concurrencyHelper:   NewConcurrencyHelper(service.NewConcurrencyService(concurrencyCache), SSEPingFormatNone, time.Second),
		maxAccountSwitches:  10,
	}

	groupID := int64(4281)
	groupPlatform := service.PlatformOpenAI
	if compositePool {
		groupPlatform = service.PlatformComposite
	}
	apiKey := &service.APIKey{
		ID:      1881,
		GroupID: &groupID,
		User:    &service.User{ID: 1781, Status: service.StatusActive},
		Group:   &service.Group{ID: groupID, Platform: groupPlatform, Status: service.StatusActive},
	}

	router := gin.New()
	router.Use(func(c *gin.Context) {
		if compositePool {
			ctx := service.WithCompositeCandidatePlatforms(c.Request.Context(), []string{service.PlatformOpenAI, service.PlatformAnthropic})
			c.Request = c.Request.WithContext(ctx)
		}
		c.Set(string(middleware.ContextKeyAPIKey), apiKey)
		c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: apiKey.User.ID, Concurrency: 4})
		c.Next()
	})
	router.GET("/openai/v1/responses", h.ResponsesWebSocket)

	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http") + "/openai/v1/responses"
}

func makeOAuthWSPreemptionAccounts(count int) []service.Account {
	accounts := make([]service.Account, 0, count)
	for i := 1; i <= count; i++ {
		accounts = append(accounts, service.Account{
			ID:          int64(i),
			Name:        fmt.Sprintf("oauth-ws-preempt-%d", i),
			Platform:    service.PlatformOpenAI,
			Type:        service.AccountTypeOAuth,
			Status:      service.StatusActive,
			Schedulable: true,
			Concurrency: 4,
			Priority:    i,
			Credentials: map[string]any{
				"access_token":       fmt.Sprintf("oauth-tok-%d", i),
				"chatgpt_account_id": fmt.Sprintf("chatgpt-acct-%d", i),
			},
			Extra: map[string]any{
				"openai_oauth_responses_websockets_v2_enabled": true,
				"openai_oauth_responses_websockets_v2_mode":    service.OpenAIWSIngressModeShared,
			},
		})
	}
	return accounts
}

func dialWSWithSessionHeaders(t *testing.T, wsURL, sessionID, threadID string) *coderws.Conn {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	hdr := http.Header{}
	hdr.Set("User-Agent", "codex_cli_rs/0.167.0")
	hdr.Set("originator", "codex_cli_rs")
	hdr.Set("session-id", sessionID)
	hdr.Set("thread-id", threadID)
	conn, _, err := coderws.Dial(ctx, wsURL, &coderws.DialOptions{HTTPHeader: hdr})
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.CloseNow() })
	return conn
}

func writeWSText(t *testing.T, conn *coderws.Conn, msg string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	require.NoError(t, conn.Write(ctx, coderws.MessageText, []byte(msg)))
}

func readWSCompletedEvent(t *testing.T, conn *coderws.Conn) []byte {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for {
		_, data, err := conn.Read(ctx)
		require.NoError(t, err, "client WS must not be closed/preempted before response.completed")
		if gjson.GetBytes(data, "type").String() == "response.completed" {
			return data
		}
	}
}

func TestResponsesWebSocket_OAuthFailoverDoesNotSelfPreempt(t *testing.T) {
	gin.SetMode(gin.TestMode)

	const overloadedEvent = `{"type":"response.failed","response":{"id":"resp_503","status":"failed","error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded. Please try again later."}}}`

	var (
		mu       sync.Mutex
		seenTurn []string
	)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var acctID int64
		_, _ = fmt.Sscanf(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer oauth-tok-"), "%d", &acctID)

		conn, err := coderws.Accept(w, r, &coderws.AcceptOptions{CompressionMode: coderws.CompressionContextTakeover})
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()

		for {
			readCtx, cancelRead := context.WithTimeout(r.Context(), 5*time.Second)
			_, payload, readErr := conn.Read(readCtx)
			cancelRead()
			if readErr != nil {
				return
			}
			isTurn2 := strings.Contains(string(payload), "turn-2-body")

			mu.Lock()
			var reply string
			if !isTurn2 {
				seenTurn = append(seenTurn, fmt.Sprintf("t1:acct%d", acctID))
				if acctID == 1 {
					reply = overloadedEvent
				} else {
					reply = `{"type":"response.completed","response":{"id":"resp_turn1_ok","model":"gpt-5.4","output":[],"usage":{"input_tokens":2,"output_tokens":1}}}`
				}
			} else {
				seenTurn = append(seenTurn, fmt.Sprintf("t2:acct%d", acctID))
				if acctID == 2 {
					reply = overloadedEvent
				} else {
					reply = `{"type":"response.completed","response":{"id":"resp_turn2_ok","model":"gpt-5.4","output":[],"usage":{"input_tokens":3,"output_tokens":2}}}`
				}
			}
			mu.Unlock()

			writeCtx, cancelWrite := context.WithTimeout(r.Context(), 3*time.Second)
			writeErr := conn.Write(writeCtx, coderws.MessageText, []byte(reply))
			cancelWrite()
			if writeErr != nil {
				return
			}
		}
	}))
	defer upstream.Close()

	wsURL := newOAuthWSPreemptionTestServer(t, makeOAuthWSPreemptionAccounts(3), "ws"+strings.TrimPrefix(upstream.URL, "http"), false)
	client := dialWSWithSessionHeaders(t, wsURL, "sess-no-self-preempt", "thread-no-self-preempt")

	// Turn 1: Account 1 returns 503 -> failover to Account 2 must succeed without 1013 self-preemption.
	writeWSText(t, client, `{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"turn-1-body"}]}`)
	ev1 := readWSCompletedEvent(t, client)
	require.Equal(t, "resp_turn1_ok", gjson.GetBytes(ev1, "response.id").String())

	// Turn 2 (in_turn_failover): Account 2 returns 503 -> failover to another account must also succeed without 1013.
	writeWSText(t, client, `{"type":"response.create","model":"gpt-5.4","previous_response_id":"resp_turn1_ok","input":[{"type":"message","role":"user","content":"turn-2-body"}]}`)
	ev2 := readWSCompletedEvent(t, client)
	require.Equal(t, "resp_turn2_ok", gjson.GetBytes(ev2, "response.id").String())

	_ = client.Close(coderws.StatusNormalClosure, "done")

	mu.Lock()
	defer mu.Unlock()
	require.GreaterOrEqual(t, len(seenTurn), 4)
	require.Equal(t, "t1:acct1", seenTurn[0])
	require.Equal(t, "t1:acct2", seenTurn[1])
	require.Equal(t, "t2:acct2", seenTurn[2])
	require.NotEqual(t, "t2:acct2", seenTurn[3], "turn-2 failover must switch to another account without self-preempting")
}

func TestResponsesWebSocket_ExternalNewerConnectionStillPreemptsOlder(t *testing.T) {
	gin.SetMode(gin.TestMode)

	firstStarted := make(chan struct{}, 1)
	releaseFirst := make(chan struct{})
	t.Cleanup(func() {
		select {
		case <-releaseFirst:
		default:
			close(releaseFirst)
		}
	})

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := coderws.Accept(w, r, &coderws.AcceptOptions{CompressionMode: coderws.CompressionContextTakeover})
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()

		for {
			readCtx, cancelRead := context.WithTimeout(r.Context(), 5*time.Second)
			_, payload, readErr := conn.Read(readCtx)
			cancelRead()
			if readErr != nil {
				return
			}
			if strings.Contains(string(payload), "hold-first-conn") {
				select {
				case firstStarted <- struct{}{}:
				default:
				}
				select {
				case <-releaseFirst:
				case <-r.Context().Done():
					return
				}
				return
			}
			writeCtx, cancelWrite := context.WithTimeout(r.Context(), 3*time.Second)
			_ = conn.Write(writeCtx, coderws.MessageText, []byte(`{"type":"response.completed","response":{"id":"resp_newer_ok","model":"gpt-5.4","output":[],"usage":{"input_tokens":1,"output_tokens":1}}}`))
			cancelWrite()
		}
	}))
	defer upstream.Close()

	wsURL := newOAuthWSPreemptionTestServer(t, makeOAuthWSPreemptionAccounts(2), "ws"+strings.TrimPrefix(upstream.URL, "http"), false)

	client1 := dialWSWithSessionHeaders(t, wsURL, "sess-ext-preempt", "thread-ext-preempt")
	writeWSText(t, client1, `{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"hold-first-conn"}]}`)

	select {
	case <-firstStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for client1 upstream turn to start")
	}

	// Second distinct client with identical session/thread must preempt client1 with close 1013.
	client2 := dialWSWithSessionHeaders(t, wsURL, "sess-ext-preempt", "thread-ext-preempt")
	writeWSText(t, client2, `{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"newer-conn"}]}`)

	readCtx, cancelRead := context.WithTimeout(context.Background(), 5*time.Second)
	_, _, err1 := client1.Read(readCtx)
	cancelRead()
	require.Error(t, err1)
	var closeErr coderws.CloseError
	require.True(t, errors.As(err1, &closeErr), "expected websocket CloseError on preempted client1, got %v", err1)
	require.Equal(t, coderws.StatusTryAgainLater, closeErr.Code)
	require.Equal(t, "session preempted by a newer connection", closeErr.Reason)

	ev2 := readWSCompletedEvent(t, client2)
	require.Equal(t, "resp_newer_ok", gjson.GetBytes(ev2, "response.id").String())
	_ = client2.Close(coderws.StatusNormalClosure, "done")
}

func TestResponsesWebSocket_CompositePoolFailoverNoSelfPreemptAndExternalPreemptCancels(t *testing.T) {
	gin.SetMode(gin.TestMode)

	const overloadedEvent = `{"type":"response.failed","response":{"id":"resp_pool_503","status":"failed","error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded. Please try again later."}}}`

	holdStarted := make(chan struct{}, 1)
	holdCanceled := make(chan struct{}, 1)

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var acctID int64
		_, _ = fmt.Sscanf(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer oauth-tok-"), "%d", &acctID)

		conn, err := coderws.Accept(w, r, &coderws.AcceptOptions{CompressionMode: coderws.CompressionContextTakeover})
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()

		for {
			readCtx, cancelRead := context.WithTimeout(r.Context(), 5*time.Second)
			_, payload, readErr := conn.Read(readCtx)
			cancelRead()
			if readErr != nil {
				return
			}
			text := string(payload)
			switch {
			case strings.Contains(text, "pool-turn-1"):
				reply := `{"type":"response.completed","response":{"id":"resp_pool_t1_ok","model":"gpt-5.4","output":[],"usage":{"input_tokens":2,"output_tokens":1}}}`
				if acctID == 1 {
					reply = overloadedEvent
				}
				writeCtx, cancelWrite := context.WithTimeout(r.Context(), 3*time.Second)
				_ = conn.Write(writeCtx, coderws.MessageText, []byte(reply))
				cancelWrite()
			case strings.Contains(text, "pool-turn-2-hold"):
				select {
				case holdStarted <- struct{}{}:
				default:
				}
				// Wait for client1 wsAttemptCtx cancellation to close this upstream turn.
				for {
					waitCtx, cancelWait := context.WithTimeout(r.Context(), 5*time.Second)
					_, _, waitErr := conn.Read(waitCtx)
					cancelWait()
					if waitErr != nil {
						select {
						case holdCanceled <- struct{}{}:
						default:
						}
						return
					}
				}
			default:
				writeCtx, cancelWrite := context.WithTimeout(r.Context(), 3*time.Second)
				_ = conn.Write(writeCtx, coderws.MessageText, []byte(`{"type":"response.completed","response":{"id":"resp_pool_newer_ok","model":"gpt-5.4","output":[],"usage":{"input_tokens":1,"output_tokens":1}}}`))
				cancelWrite()
			}
		}
	}))
	defer upstream.Close()

	wsURL := newOAuthWSPreemptionTestServer(t, makeOAuthWSPreemptionAccounts(2), "ws"+strings.TrimPrefix(upstream.URL, "http"), true)

	// Part 1: Under Composite Pool, failover from Account 1 (503) to Account 2 must NOT self-preempt.
	client1 := dialWSWithSessionHeaders(t, wsURL, "sess-pool-preempt", "thread-pool-preempt")
	writeWSText(t, client1, `{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"pool-turn-1"}]}`)
	ev1 := readWSCompletedEvent(t, client1)
	require.Equal(t, "resp_pool_t1_ok", gjson.GetBytes(ev1, "response.id").String())

	// Part 2: While client1 is active in-flight on Account 2 under Composite Pool, an external
	// newer connection with the same session/thread must cancel client1's active wsAttemptCtx
	// and close client1 with 1013.
	writeWSText(t, client1, `{"type":"response.create","model":"gpt-5.4","previous_response_id":"resp_pool_t1_ok","input":[{"type":"message","role":"user","content":"pool-turn-2-hold"}]}`)
	select {
	case <-holdStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for composite pool client1 turn 2 to enter upstream")
	}

	client2 := dialWSWithSessionHeaders(t, wsURL, "sess-pool-preempt", "thread-pool-preempt")
	writeWSText(t, client2, `{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"pool-newer"}]}`)

	readCtx, cancelRead := context.WithTimeout(context.Background(), 5*time.Second)
	_, _, err1 := client1.Read(readCtx)
	cancelRead()
	require.Error(t, err1)
	var closeErr coderws.CloseError
	require.True(t, errors.As(err1, &closeErr), "expected websocket CloseError on preempted composite pool client1, got %v", err1)
	require.Equal(t, coderws.StatusTryAgainLater, closeErr.Code)
	require.Equal(t, "session preempted by a newer connection", closeErr.Reason)

	select {
	case <-holdCanceled:
	case <-time.After(3 * time.Second):
		t.Fatal("expected composite pool client1 active wsAttemptCtx to be canceled on external preemption")
	}

	ev2 := readWSCompletedEvent(t, client2)
	require.Equal(t, "resp_pool_newer_ok", gjson.GetBytes(ev2, "response.id").String())
	_ = client2.Close(coderws.StatusNormalClosure, "done")
}
