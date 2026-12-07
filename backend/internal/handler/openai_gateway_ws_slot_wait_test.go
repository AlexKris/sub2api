package handler

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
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

type wsSlotWaitConcurrencyCache struct {
	concurrencyCacheMock
	mu                   sync.Mutex
	accountBusy          bool
	userBusy             bool
	accountAcquireCalls  atomic.Int32
	userAcquireCalls     atomic.Int32
	accountWaitIncCalls  atomic.Int32
	accountWaitDecCalls  atomic.Int32
	userWaitIncCalls     atomic.Int32
	userWaitDecCalls     atomic.Int32
	onAccountWaitInc     func()
	onAccountAcquireMiss func(call int32)
}

func (c *wsSlotWaitConcurrencyCache) AcquireAccountSlot(ctx context.Context, accountID int64, maxConcurrency int, requestID string) (bool, error) {
	n := c.accountAcquireCalls.Add(1)
	c.mu.Lock()
	busy := c.accountBusy
	c.mu.Unlock()
	if busy {
		if c.onAccountAcquireMiss != nil {
			c.onAccountAcquireMiss(n)
		}
		return false, nil
	}
	return true, nil
}

func (c *wsSlotWaitConcurrencyCache) GetAccountConcurrency(ctx context.Context, accountID int64) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.accountBusy {
		return 1, nil
	}
	return 0, nil
}

func (c *wsSlotWaitConcurrencyCache) GetAccountConcurrencyBatch(ctx context.Context, accountIDs []int64) (map[int64]int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make(map[int64]int, len(accountIDs))
	for _, id := range accountIDs {
		if c.accountBusy {
			out[id] = 1
		} else {
			out[id] = 0
		}
	}
	return out, nil
}

func (c *wsSlotWaitConcurrencyCache) IncrementAccountWaitCount(ctx context.Context, accountID int64, maxWait int) (bool, error) {
	c.accountWaitIncCalls.Add(1)
	if c.onAccountWaitInc != nil {
		c.onAccountWaitInc()
	}
	return true, nil
}

func (c *wsSlotWaitConcurrencyCache) DecrementAccountWaitCount(ctx context.Context, accountID int64) error {
	c.accountWaitDecCalls.Add(1)
	return nil
}

func (c *wsSlotWaitConcurrencyCache) AcquireUserSlot(ctx context.Context, userID int64, maxConcurrency int, requestID string) (bool, error) {
	c.userAcquireCalls.Add(1)
	c.mu.Lock()
	busy := c.userBusy
	c.mu.Unlock()
	if busy {
		return false, nil
	}
	return true, nil
}

func (c *wsSlotWaitConcurrencyCache) IncrementWaitCount(ctx context.Context, userID int64, maxWait int) (bool, error) {
	c.userWaitIncCalls.Add(1)
	return true, nil
}

func (c *wsSlotWaitConcurrencyCache) DecrementWaitCount(ctx context.Context, userID int64) error {
	c.userWaitDecCalls.Add(1)
	return nil
}

func (c *wsSlotWaitConcurrencyCache) GetAccountsLoadBatch(ctx context.Context, accounts []service.AccountWithConcurrency) (map[int64]*service.AccountLoadInfo, error) {
	c.mu.Lock()
	busy := c.accountBusy
	c.mu.Unlock()
	out := make(map[int64]*service.AccountLoadInfo, len(accounts))
	for _, acc := range accounts {
		load := &service.AccountLoadInfo{AccountID: acc.ID}
		if busy {
			load.CurrentConcurrency = acc.MaxConcurrency
		}
		out[acc.ID] = load
	}
	return out, nil
}

func newOpenAIWSSlotWaitTestHarness(
	t *testing.T,
	cache *wsSlotWaitConcurrencyCache,
	turnCount int,
) (handlerServer *httptest.Server, upstreamErrCh <-chan error, cleanup func()) {
	t.Helper()
	gin.SetMode(gin.TestMode)

	errCh := make(chan error, 1)
	upstreamServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := coderws.Accept(w, r, &coderws.AcceptOptions{
			CompressionMode: coderws.CompressionContextTakeover,
		})
		if err != nil {
			errCh <- err
			return
		}
		defer func() { _ = conn.CloseNow() }()

		for turn := 1; turn <= turnCount; turn++ {
			readCtx, cancelRead := context.WithTimeout(r.Context(), 5*time.Second)
			_, payload, readErr := conn.Read(readCtx)
			cancelRead()
			if readErr != nil {
				errCh <- readErr
				return
			}
			response := fmt.Sprintf(
				`{"type":"response.completed","response":{"id":"resp_slot_wait_%d","model":%q,"usage":{"input_tokens":2,"output_tokens":1}}}`,
				turn,
				gjson.GetBytes(payload, "model").String(),
			)
			writeCtx, cancelWrite := context.WithTimeout(r.Context(), 5*time.Second)
			writeErr := conn.Write(writeCtx, coderws.MessageText, []byte(response))
			cancelWrite()
			if writeErr != nil {
				errCh <- writeErr
				return
			}
		}
		errCh <- nil
	}))

	groupID := int64(4201)
	account := service.Account{
		ID:          9901,
		Name:        "openai-ws-slot-wait-test",
		Platform:    service.PlatformOpenAI,
		Type:        service.AccountTypeAPIKey,
		Status:      service.StatusActive,
		Schedulable: true,
		Concurrency: 1,
		Credentials: map[string]any{
			"api_key":  "sk-test",
			"base_url": upstreamServer.URL,
		},
		Extra: map[string]any{
			"openai_apikey_responses_websockets_v2_enabled": true,
			"openai_apikey_responses_websockets_v2_mode":    service.OpenAIWSIngressModePassthrough,
		},
	}

	cfg := &config.Config{}
	cfg.RunMode = config.RunModeSimple
	cfg.Default.RateMultiplier = 1
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.Enabled = true
	cfg.Gateway.OpenAIWS.APIKeyEnabled = true
	cfg.Gateway.OpenAIWS.ResponsesWebsocketsV2 = true
	cfg.Gateway.OpenAIWS.ModeRouterV2Enabled = true
	cfg.Gateway.OpenAIWS.DialTimeoutSeconds = 3
	cfg.Gateway.OpenAIWS.ReadTimeoutSeconds = 5
	cfg.Gateway.OpenAIWS.WriteTimeoutSeconds = 3

	concurrencySvc := service.NewConcurrencyService(cache)
	concurrencySvc.SetAccountLoadBatchCacheTTL(0)
	billingCacheSvc := service.NewBillingCacheService(nil, nil, nil, nil, nil, nil, cfg, nil)
	gatewaySvc := service.NewOpenAIGatewayService(
		&openAIWSUsageHandlerAccountRepoStub{account: account},
		&openAIWSUsageHandlerUsageLogRepoStub{created: make(chan *service.UsageLog, turnCount+1)},
		nil,
		nil,
		nil,
		nil,
		nil,
		cfg,
		nil,
		concurrencySvc,
		service.NewBillingService(cfg, nil),
		nil,
		billingCacheSvc,
		&compositeWSHTTPUpstream{},
		&service.DeferredService{},
		nil,
		nil,
		nil,
		nil,
		nil,
		nil,
		nil,
	)

	// Enable SSE comment ping with a very short interval to prove WS slot waits
	// never touch the SSE ping path or write HTTP bytes on hijacked connections.
	h := &OpenAIGatewayHandler{
		cfg:                 cfg,
		gatewayService:      gatewaySvc,
		billingCacheService: billingCacheSvc,
		apiKeyService:       &service.APIKeyService{},
		concurrencyHelper:   NewConcurrencyHelper(concurrencySvc, SSEPingFormatComment, 5*time.Millisecond),
	}

	apiKey := &service.APIKey{
		ID:      1801,
		GroupID: &groupID,
		User:    &service.User{ID: 1701, Status: service.StatusActive},
	}
	router := gin.New()
	router.Use(func(c *gin.Context) {
		c.Set(string(middleware.ContextKeyAPIKey), apiKey)
		c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: apiKey.User.ID, Concurrency: 1})
		c.Next()
	})
	router.GET("/openai/v1/responses", h.ResponsesWebSocket)
	srv := httptest.NewServer(router)

	return srv, errCh, func() {
		srv.Close()
		upstreamServer.Close()
		billingCacheSvc.Stop()
	}
}

func TestOpenAIResponsesWebSocket_WaitPlanAcquiresAccountSlotWithout1013(t *testing.T) {
	var releaseOnce sync.Once
	cache := &wsSlotWaitConcurrencyCache{accountBusy: true}
	cache.onAccountWaitInc = func() {
		releaseOnce.Do(func() {
			time.AfterFunc(120*time.Millisecond, func() {
				cache.mu.Lock()
				cache.accountBusy = false
				cache.mu.Unlock()
			})
		})
	}

	srv, upstreamErrCh, cleanup := newOpenAIWSSlotWaitTestHarness(t, cache, 1)
	defer cleanup()

	dialCtx, cancelDial := context.WithTimeout(context.Background(), 3*time.Second)
	clientConn, _, err := coderws.Dial(
		dialCtx,
		"ws"+strings.TrimPrefix(srv.URL, "http")+"/openai/v1/responses",
		&coderws.DialOptions{CompressionMode: coderws.CompressionContextTakeover},
	)
	cancelDial()
	require.NoError(t, err)
	defer func() { _ = clientConn.CloseNow() }()

	writeCtx, cancelWrite := context.WithTimeout(context.Background(), 3*time.Second)
	err = clientConn.Write(writeCtx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","input":"hello"}`))
	cancelWrite()
	require.NoError(t, err)

	readCtx, cancelRead := context.WithTimeout(context.Background(), 5*time.Second)
	_, event, err := clientConn.Read(readCtx)
	cancelRead()
	require.NoError(t, err, "WS must wait for WaitPlan slot instead of closing with 1013")
	require.Equal(t, "response.completed", gjson.GetBytes(event, "type").String())
	require.Equal(t, "resp_slot_wait_1", gjson.GetBytes(event, "response.id").String())

	_ = clientConn.Close(coderws.StatusNormalClosure, "done")
	require.NoError(t, <-upstreamErrCh)
	require.GreaterOrEqual(t, cache.accountWaitIncCalls.Load(), int32(1), "must increment account wait count when waiting")
	require.Equal(t, cache.accountWaitIncCalls.Load(), cache.accountWaitDecCalls.Load(), "must balance account wait count decrement")
}

func TestOpenAIResponsesWebSocket_BeforeTurnWaitsForTransientAccountSlotWithout1013(t *testing.T) {
	var releaseTurn2Once sync.Once
	cache := &wsSlotWaitConcurrencyCache{accountBusy: false}
	cache.onAccountAcquireMiss = func(_ int32) {
		releaseTurn2Once.Do(func() {
			time.AfterFunc(120*time.Millisecond, func() {
				cache.mu.Lock()
				cache.accountBusy = false
				cache.mu.Unlock()
			})
		})
	}

	srv, upstreamErrCh, cleanup := newOpenAIWSSlotWaitTestHarness(t, cache, 2)
	defer cleanup()

	dialCtx, cancelDial := context.WithTimeout(context.Background(), 3*time.Second)
	clientConn, _, err := coderws.Dial(
		dialCtx,
		"ws"+strings.TrimPrefix(srv.URL, "http")+"/openai/v1/responses",
		&coderws.DialOptions{CompressionMode: coderws.CompressionContextTakeover},
	)
	cancelDial()
	require.NoError(t, err)
	defer func() { _ = clientConn.CloseNow() }()

	// Turn 1 succeeds immediately and AfterTurn releases the account slot.
	writeCtx1, cancelWrite1 := context.WithTimeout(context.Background(), 3*time.Second)
	err = clientConn.Write(writeCtx1, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","input":"turn1"}`))
	cancelWrite1()
	require.NoError(t, err)

	readCtx1, cancelRead1 := context.WithTimeout(context.Background(), 5*time.Second)
	_, event1, err := clientConn.Read(readCtx1)
	cancelRead1()
	require.NoError(t, err)
	require.Equal(t, "resp_slot_wait_1", gjson.GetBytes(event1, "response.id").String())

	// Saturate the account slot transiently before Turn 2 triggers BeforeTurn.
	cache.mu.Lock()
	cache.accountBusy = true
	cache.mu.Unlock()

	writeCtx2, cancelWrite2 := context.WithTimeout(context.Background(), 3*time.Second)
	err = clientConn.Write(writeCtx2, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","previous_response_id":"resp_slot_wait_1","input":"turn2"}`))
	cancelWrite2()
	require.NoError(t, err)

	readCtx2, cancelRead2 := context.WithTimeout(context.Background(), 5*time.Second)
	_, event2, err := clientConn.Read(readCtx2)
	cancelRead2()
	require.NoError(t, err, "BeforeTurn (turn=2) must wait for transient account slot instead of closing with 1013")
	require.Equal(t, "response.completed", gjson.GetBytes(event2, "type").String())
	require.Equal(t, "resp_slot_wait_2", gjson.GetBytes(event2, "response.id").String())

	_ = clientConn.Close(coderws.StatusNormalClosure, "done")
	require.NoError(t, <-upstreamErrCh)
}

func TestConcurrencyHelper_WaitContextNeverWritesResponseWriter(t *testing.T) {
	cache := &wsSlotWaitConcurrencyCache{accountBusy: true, userBusy: true}
	concurrencySvc := service.NewConcurrencyService(cache)
	// Configure an aggressive SSE ping interval; context-only wait helpers must never emit SSE bytes.
	helper := NewConcurrencyHelper(concurrencySvc, SSEPingFormatComment, 5*time.Millisecond)

	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodGet, "/openai/v1/responses", nil)

	time.AfterFunc(120*time.Millisecond, func() {
		cache.mu.Lock()
		cache.accountBusy = false
		cache.userBusy = false
		cache.mu.Unlock()
	})

	accountRelease, err := helper.AcquireAccountSlotWithWaitContext(c.Request.Context(), 9901, 1, 2*time.Second)
	require.NoError(t, err)
	require.NotNil(t, accountRelease)
	accountRelease()

	cache.mu.Lock()
	cache.userBusy = true
	cache.mu.Unlock()
	time.AfterFunc(120*time.Millisecond, func() {
		cache.mu.Lock()
		cache.userBusy = false
		cache.mu.Unlock()
	})

	userRelease, err := helper.AcquireUserSlotForAPIKeyWithWaitContext(c.Request.Context(), 1701, 1, 1801, 2*time.Second)
	require.NoError(t, err)
	require.NotNil(t, userRelease)
	userRelease()

	require.Equal(t, 0, rec.Body.Len(), "context-only wait helpers must never write any HTTP/SSE bytes")
	require.Empty(t, rec.Header(), "context-only wait helpers must never mutate HTTP response headers")
	require.GreaterOrEqual(t, cache.userWaitIncCalls.Load(), int32(1))
	require.Equal(t, cache.userWaitIncCalls.Load(), cache.userWaitDecCalls.Load())

	// Also verify parent cancellation returns context.Canceled cleanly instead of ConcurrencyError.
	cache.mu.Lock()
	cache.accountBusy = true
	cache.mu.Unlock()
	cancelCtx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(40*time.Millisecond, cancel)
	_, err = helper.AcquireAccountSlotWithWaitContext(cancelCtx, 9901, 1, 2*time.Second)
	require.True(t, errors.Is(err, context.Canceled))

	// And verify wait timeout classifies as ConcurrencyError{IsTimeout: true} (1013, not 1011).
	_, err = helper.AcquireAccountSlotWithWaitContext(context.Background(), 9901, 1, 30*time.Millisecond)
	var cErr *ConcurrencyError
	require.ErrorAs(t, err, &cErr)
	require.True(t, cErr.IsTimeout)
	require.True(t, isConcurrencyWaitBusyError(err))
}
