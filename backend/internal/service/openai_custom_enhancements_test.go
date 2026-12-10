package service

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/tlsfingerprint"
	coderws "github.com/coder/websocket"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestProxyResponsesWebSocketFromClient_PreOutputCapacityShedFailsOverTurn1AndTurn2(t *testing.T) {
	gin.SetMode(gin.TestMode)

	t.Run("turn1_staged_lead_then_overloaded_returns_failover_with_zero_client_frames", func(t *testing.T) {
		cfg := newOpenAIWSV2TestConfig()
		cfg.Security.URLAllowlist.Enabled = false
		cfg.Security.URLAllowlist.AllowInsecureHTTP = true
		cfg.Gateway.OpenAIWS.MinIdlePerAccount = 0

		captureConn := &openAIWSCaptureConn{events: [][]byte{
			[]byte(`{"type":"response.created","response":{"id":"resp_t1","status":"in_progress"}}`),
			[]byte(`{"type":"response.in_progress","response":{"id":"resp_t1","status":"in_progress"}}`),
			[]byte(`{"type":"error","error":{"type":"service_unavailable_error","code":"server_is_overloaded","message":"Our servers are currently overloaded. Please try again later."}}`),
		}}
		pool := newOpenAIWSConnPool(cfg)
		pool.setClientDialerForTest(&openAIWSCaptureDialer{conn: captureConn})
		defer pool.Close()

		account := &Account{
			ID:          6101,
			Name:        "ctx-pool-t1",
			Platform:    PlatformOpenAI,
			Type:        AccountTypeOAuth,
			Status:      StatusActive,
			Schedulable: true,
			Concurrency: 2,
			Credentials: map[string]any{"access_token": "tok-1"},
			Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
		}
		repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
		svc := &OpenAIGatewayService{
			accountRepo:      repo,
			rateLimitService: &RateLimitService{accountRepo: repo},
			httpUpstream:     &httpUpstreamRecorder{},
			cache:            &stubGatewayCache{},
			cfg:              cfg,
			openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
			toolCorrector:    NewCodexToolCorrector(),
			openaiWSPool:     pool,
		}

		errCh := make(chan error, 1)
		opsErrCh := make(chan bool, 1)
		wsServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := coderws.Accept(w, r, nil)
			if err != nil {
				errCh <- err
				return
			}
			defer func() { _ = conn.CloseNow() }()

			readCtx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
			_, firstMsg, readErr := conn.Read(readCtx)
			cancel()
			if readErr != nil {
				errCh <- readErr
				return
			}
			rec := httptest.NewRecorder()
			ginCtx, _ := gin.CreateTestContext(rec)
			ginCtx.Request = r.Clone(r.Context())
			proxyErr := svc.ProxyResponsesWebSocketFromClient(r.Context(), ginCtx, conn, account, "tok-1", firstMsg, nil)
			_, hasOpsStreamErr := GetOpsStreamError(ginCtx)
			opsErrCh <- hasOpsStreamErr
			errCh <- proxyErr
		}))
		defer wsServer.Close()

		dialCtx, cancelDial := context.WithTimeout(context.Background(), 3*time.Second)
		clientConn, _, err := coderws.Dial(dialCtx, "ws"+strings.TrimPrefix(wsServer.URL, "http"), nil)
		cancelDial()
		require.NoError(t, err)
		defer func() { _ = clientConn.CloseNow() }()

		writeCtx, cancelWrite := context.WithTimeout(context.Background(), 3*time.Second)
		err = clientConn.Write(writeCtx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"hello"}]}`))
		cancelWrite()
		require.NoError(t, err)

		proxyErr := <-errCh
		hasOpsStreamErr := <-opsErrCh
		require.False(t, hasOpsStreamErr, "pre-output capacity shed failover must not mark a client-visible ops stream failure")

		var failoverErr *UpstreamFailoverError
		require.ErrorAs(t, proxyErr, &failoverErr)
		require.True(t, failoverErr.RequestScopedTransient)
		require.False(t, failoverErr.RetryableOnSameAccount)

		// Client should see zero frames (server closed connection cleanly on exit without writing lead/error frames).
		readCtx, cancelRead := context.WithTimeout(context.Background(), 200*time.Millisecond)
		_, msg, readErr := clientConn.Read(readCtx)
		cancelRead()
		require.Error(t, readErr, "expected no frame delivered to client, got %s", string(msg))
	})

	t.Run("turn2_overloaded_returns_current_turn_retry_payload_with_full_history", func(t *testing.T) {
		cfg := newOpenAIWSV2TestConfig()
		cfg.Security.URLAllowlist.Enabled = false
		cfg.Security.URLAllowlist.AllowInsecureHTTP = true
		cfg.Gateway.OpenAIWS.MinIdlePerAccount = 0

		captureConn := &openAIWSCaptureConn{events: [][]byte{
			// Turn 1 events
			[]byte(`{"type":"response.created","response":{"id":"resp_turn1","status":"in_progress"}}`),
			[]byte(`{"type":"response.output_text.delta","delta":"turn1 answer"}`),
			[]byte(`{"type":"response.output_item.done","item":{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"turn1 answer"}]}}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_turn1","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"turn1 answer"}]}],"usage":{"input_tokens":10,"output_tokens":5}}}`),
			// Turn 2 events: lead frames followed by server_is_overloaded
			[]byte(`{"type":"response.created","response":{"id":"resp_turn2","status":"in_progress"}}`),
			[]byte(`{"type":"response.in_progress","response":{"id":"resp_turn2","status":"in_progress"}}`),
			[]byte(`{"type":"response.failed","response":{"id":"resp_turn2","status":"failed","error":{"code":"server_is_overloaded","message":"Our servers are currently overloaded. Please try again later."}}}`),
		}}
		pool := newOpenAIWSConnPool(cfg)
		pool.setClientDialerForTest(&openAIWSCaptureDialer{conn: captureConn})
		defer pool.Close()

		account := &Account{
			ID:          6102,
			Name:        "ctx-pool-t2",
			Platform:    PlatformOpenAI,
			Type:        AccountTypeOAuth,
			Status:      StatusActive,
			Schedulable: true,
			Concurrency: 2,
			Credentials: map[string]any{"access_token": "tok-2"},
			Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
		}
		repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
		svc := &OpenAIGatewayService{
			accountRepo:      repo,
			rateLimitService: &RateLimitService{accountRepo: repo},
			httpUpstream:     &httpUpstreamRecorder{},
			cache:            &stubGatewayCache{},
			cfg:              cfg,
			openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
			toolCorrector:    NewCodexToolCorrector(),
			openaiWSPool:     pool,
		}

		errCh := make(chan error, 1)
		wsServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := coderws.Accept(w, r, nil)
			if err != nil {
				errCh <- err
				return
			}
			defer func() { _ = conn.CloseNow() }()

			readCtx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
			_, firstMsg, readErr := conn.Read(readCtx)
			cancel()
			if readErr != nil {
				errCh <- readErr
				return
			}
			rec := httptest.NewRecorder()
			ginCtx, _ := gin.CreateTestContext(rec)
			ginCtx.Request = r.Clone(r.Context())
			errCh <- svc.ProxyResponsesWebSocketFromClient(r.Context(), ginCtx, conn, account, "tok-2", firstMsg, nil)
		}))
		defer wsServer.Close()

		dialCtx, cancelDial := context.WithTimeout(context.Background(), 3*time.Second)
		clientConn, _, err := coderws.Dial(dialCtx, "ws"+strings.TrimPrefix(wsServer.URL, "http"), nil)
		cancelDial()
		require.NoError(t, err)
		defer func() { _ = clientConn.CloseNow() }()

		// Send Turn 1
		writeCtx, cancelWrite := context.WithTimeout(context.Background(), 3*time.Second)
		err = clientConn.Write(writeCtx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"first question"}]}`))
		cancelWrite()
		require.NoError(t, err)

		// Read all 4 Turn 1 events until response.completed
		for {
			readCtx, cancelRead := context.WithTimeout(context.Background(), 3*time.Second)
			_, frame, readErr := clientConn.Read(readCtx)
			cancelRead()
			require.NoError(t, readErr)
			if gjson.GetBytes(frame, "type").String() == "response.completed" {
				break
			}
		}

		// Send Turn 2 delta referencing resp_turn1
		writeCtx2, cancelWrite2 := context.WithTimeout(context.Background(), 3*time.Second)
		err = clientConn.Write(writeCtx2, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","previous_response_id":"resp_turn1","input":[{"type":"message","role":"user","content":"follow up"}]}`))
		cancelWrite2()
		require.NoError(t, err)

		proxyErr := <-errCh
		var failoverErr *UpstreamFailoverError
		require.ErrorAs(t, proxyErr, &failoverErr)
		require.True(t, failoverErr.RequestScopedTransient)

		retryPayload, isCurrentTurn := OpenAIWSCurrentTurnRetryPayload(proxyErr)
		require.True(t, isCurrentTurn)
		require.NotEmpty(t, retryPayload, "turn 2 overload failover must provide complete retry payload for cross-account migration")
		require.False(t, gjson.GetBytes(retryPayload, "previous_response_id").Exists(), "retry payload must strip previous_response_id")
		inputItems := gjson.GetBytes(retryPayload, "input").Array()
		require.Len(t, inputItems, 3, "reconstructed input must contain turn1 user + turn1 assistant + turn2 user: %s", string(retryPayload))
		require.Contains(t, string(retryPayload), "first question")
		require.Contains(t, string(retryPayload), "turn1 answer")
		require.Contains(t, string(retryPayload), "follow up")
	})
}

func TestCodexCookieStore_PerAccountIsolationAndAllowlist(t *testing.T) {
	store := newCodexCookieStore()
	now := time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)
	store.nowFunc = func() time.Time { return now }

	acct1 := &Account{ID: 101, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	acct2 := &Account{ID: 102, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	apiKeyAcct := &Account{ID: 103, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}

	codexHTTPURL, _ := url.Parse(chatgptCodexURL)
	codexWSURL, _ := url.Parse("wss://chatgpt.com/backend-api/codex/responses")
	otherHostURL, _ := url.Parse("https://api.openai.com/v1/responses")

	respHeaders := http.Header{
		"Set-Cookie": {
			"__oailb=lb-acct1; Path=/; HttpOnly",
			"__cflb=cf-acct1; Path=/",
			"cf_chl_rc_m=ok; Path=/",
			"unrelated_secret=dropme; Path=/",
		},
	}
	store.recordHeaders(acct1, codexHTTPURL, respHeaders)
	// Non-ChatGPT host and non-OAuth accounts must be ignored.
	store.recordHeaders(acct1, otherHostURL, http.Header{"Set-Cookie": {"__oailb=wronghost; Path=/"}})
	store.recordHeaders(apiKeyAcct, codexHTTPURL, http.Header{"Set-Cookie": {"__oailb=apikey; Path=/"}})

	// Account 1 receives only allowlisted cookies on both HTTP and WS handshakes.
	h1 := http.Header{"Cookie": {"existing=keep"}}
	store.injectHeaders(acct1, codexWSURL, h1)
	got1 := h1.Get("Cookie")
	require.Contains(t, got1, "existing=keep")
	require.Contains(t, got1, "__oailb=lb-acct1")
	require.Contains(t, got1, "__cflb=cf-acct1")
	require.Contains(t, got1, "cf_chl_rc_m=ok")
	require.NotContains(t, got1, "unrelated_secret")
	require.NotContains(t, got1, "wronghost")

	// Account 2 must never receive Account 1's cookies.
	h2 := http.Header{}
	store.injectHeaders(acct2, codexHTTPURL, h2)
	require.Empty(t, h2.Get("Cookie"))

	// Non-ChatGPT host receives no cookies.
	hOther := http.Header{}
	store.injectHeaders(acct1, otherHostURL, hOther)
	require.Empty(t, hOther.Get("Cookie"))
}

func TestEncryptedContentSealAttribution_PreservesOwnSealsPerAccount(t *testing.T) {
	acctA := &Account{ID: 7001, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	acctB := &Account{ID: 7002, Platform: PlatformOpenAI, Type: AccountTypeOAuth}

	recordOpenAIEncryptedContentOwnersFromEvent(acctA, "response.output_item.done",
		[]byte(`{"type":"response.output_item.done","item":{"type":"reasoning","encrypted_content":"seal-owned-by-A"}}`))
	recordOpenAIEncryptedContentOwnersFromEvent(acctB, "response.completed",
		[]byte(`{"type":"response.completed","response":{"id":"r_b","output":[{"type":"reasoning","encrypted_content":"seal-owned-by-B"}]}}`))

	payload := []byte(`{"model":"gpt-5.4","input":[{"type":"reasoning","encrypted_content":"seal-owned-by-A","summary":[]},{"type":"reasoning","encrypted_content":"seal-owned-by-B","summary":[]},{"type":"message","role":"user","content":"hi"}]}`)

	foreignForA, foreignListForA, hasOwnForA := partitionForeignEncryptedContentDigests(payload, acctA.ID)
	require.True(t, hasOwnForA)
	require.Len(t, foreignListForA, 1)
	require.Contains(t, foreignForA, openAIEncryptedContentDigest("seal-owned-by-B"))
	require.NotContains(t, foreignForA, openAIEncryptedContentDigest("seal-owned-by-A"))

	stripped, strippedCount, err := stripOpenAIInvalidEncryptedContentRaw(payload, foreignForA)
	require.NoError(t, err)
	require.Equal(t, 1, strippedCount)
	require.Contains(t, string(stripped), "seal-owned-by-A")
	require.NotContains(t, string(stripped), "seal-owned-by-B")

	// Account-scoped invalid lineage: marking foreign digest invalid on A must not strip it on B.
	svc := &OpenAIGatewayService{cfg: newOpenAIWSV2TestConfig()}
	svc.markOpenAIWSInvalidEncryptedContentLineageForAccount(1, "sess-own-seal", acctA.ID, foreignListForA)

	invalidA := svc.sessionInvalidEncryptedContentDigestsForAccount(1, "sess-own-seal", acctA.ID)
	require.Contains(t, invalidA, openAIEncryptedContentDigest("seal-owned-by-B"))
	invalidB := svc.sessionInvalidEncryptedContentDigestsForAccount(1, "sess-own-seal", acctB.ID)
	require.Empty(t, invalidB)
}

func TestCodexWSTransport_DeltaMatchingAndShuns(t *testing.T) {
	tr := newOpenAICodexWSTransport(time.Second, time.Second, time.Second)
	defer tr.Close()
	now := time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)
	tr.nowFunc = func() time.Time { return now }

	turn1Raw := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"be concise","input":[{"type":"message","role":"user","content":"turn 1"}]}`)
	shape1, ok := computeCodexWSTurnShape(turn1Raw)
	require.True(t, ok)

	out1, _, ok := canonicalCodexWSItemHashFromRaw([]byte(`{"id":"rs_1","type":"reasoning","status":"completed","encrypted_content":"enc1","summary":[]}`))
	require.True(t, ok)
	out2, _, ok := canonicalCodexWSItemHashFromRaw([]byte(`{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"answer 1","annotations":[],"logprobs":[]}]}`))
	require.True(t, ok)

	kept := &keptCodexWSSocket{
		lastResponseID: "resp_1",
		fieldsHash:     shape1.fieldsHash,
		inputHashes:    shape1.itemHashes,
		outputHashes:   []codexWSItemDigest{out1, out2},
		outputSealed:   []bool{true, false},
	}

	// Turn 2 echoes input + normalized assistant message (without id/status/annotations and omitting reasoning) + new user turn.
	turn2Raw := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"be concise","input":[{"type":"message","role":"user","content":"turn 1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer 1"}]},{"type":"message","role":"user","content":"turn 2"}]}`)
	shape2, ok := computeCodexWSTurnShape(turn2Raw)
	require.True(t, ok)

	deltaMsg, missReason, _ := buildCodexWSDeltaMessage(kept, shape2)
	require.Empty(t, missReason)
	require.Equal(t, "response.create", gjson.GetBytes(deltaMsg, "type").String())
	require.Equal(t, "resp_1", gjson.GetBytes(deltaMsg, "previous_response_id").String())
	require.Len(t, gjson.GetBytes(deltaMsg, "input").Array(), 1)
	require.Equal(t, "turn 2", gjson.GetBytes(deltaMsg, "input.0.content").String())

	// 1009 too-big shun skips payloads >= recorded size for 10m, allows smaller payloads.
	tr.noteTooBig(11, 2*1024*1024)
	require.True(t, tr.isTooBigShunned(11, 3*1024*1024))
	require.False(t, tr.isTooBigShunned(11, 512*1024))
	now = now.Add(openAICodexWSTooBigShunTTL + time.Second)
	require.False(t, tr.isTooBigShunned(11, 3*1024*1024))

	// Dial refusal shun skips WS for 30s and expires cleanly.
	tr.noteDialRefused(11)
	require.True(t, tr.isDialShunned(11))
	now = now.Add(openAICodexWSDialShunTTL + time.Second)
	require.False(t, tr.isDialShunned(11))
}

func TestCodexWSTransport_FallsBackToHTTPOn1009MessageTooBig(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	// Upstream WS closes with 1009 StatusMessageTooBig on first read.
	var dialCount atomic.Int32
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSTooBigDialer{
		dialFunc: func() openAIWSClientConn {
			dialCount.Add(1)
			return &openAIWSTooBigReadConn{}
		},
	}
	defer wsTransport.Close()

	httpCalls := 0
	httpUpstream := &customHTTPUpstreamStub{
		doFunc: func(req *http.Request) (*http.Response, error) {
			httpCalls++
			// Confirm HTTP fallback received the full intact request body.
			bodyBytes, readErr := io.ReadAll(req.Body)
			require.NoError(t, readErr)
			require.NotEmpty(t, bodyBytes)
			sse := strings.Join([]string{
				"event: response.created",
				`data: {"type":"response.created","response":{"id":"resp_http_fallback","status":"in_progress"}}`,
				"",
				"event: response.output_text.delta",
				`data: {"type":"response.output_text.delta","delta":"from http fallback"}`,
				"",
				"event: response.completed",
				`data: {"type":"response.completed","response":{"id":"resp_http_fallback","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":3}}}`,
				"",
				"",
			}, "\n")
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader(sse)),
			}, nil
		},
	}

	account := &Account{
		ID:          6201,
		Name:        "oauth-auto-upgrade",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		httpUpstream:     httpUpstream,
		cache:            &stubGatewayCache{},
		cfg:              cfg,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}

	reqBody := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"test","input":[{"type":"message","role":"user","content":"hello"}]}`)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(reqBody))
	c.Request.Header.Set("Content-Type", "application/json")
	c.Request.Header.Set("User-Agent", "codex_cli_rs/0.173.0")

	result, err := svc.Forward(context.Background(), c, account, reqBody)
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, int32(1), dialCount.Load(), "1009 must fall back to HTTP after 1 WS attempt with zero WS retries")
	require.Equal(t, 1, httpCalls, "1009 on WS must seamlessly fall back to HTTP")
	require.Contains(t, rec.Body.String(), "from http fallback")

	// Second request of same/larger size must skip WS via 1009 shun and go straight to HTTP.
	rec2 := httptest.NewRecorder()
	c2, _ := gin.CreateTestContext(rec2)
	SetOpenAIClientTransport(c2, OpenAIClientTransportHTTP)
	c2.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(reqBody))
	c2.Request.Header.Set("Content-Type", "application/json")
	c2.Request.Header.Set("User-Agent", "codex_cli_rs/0.173.0")
	_, err = svc.Forward(context.Background(), c2, account, reqBody)
	require.NoError(t, err)
	require.Equal(t, int32(1), dialCount.Load(), "shunned size must skip WS dial completely")
	require.Equal(t, 2, httpCalls)
}

func TestCodexWSTransport_DropsTimingFoldsDeltaAndRetriesFreshOnError(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	wsConn1 := &openAIWSCaptureConn{
		events: [][]byte{
			// Turn 1: includes WS-only timing frame (must drop) + codex.rate_limits (must mirror to x-codex-* headers)
			[]byte(`{"type":"responsesapi.websocket_timing","timing":{"ms":4}}`),
			[]byte(`{"type":"codex.rate_limits","plan_type":"pro","rate_limits":{"primary":{"used_percent":22,"window_minutes":300,"reset_after_seconds":600}}}`),
			[]byte(`{"type":"response.created","response":{"id":"resp_turn1","status":"in_progress","previous_response_id":null}}`),
			[]byte(`{"type":"response.output_item.done","item":{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"answer 1","annotations":[]}]}}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_turn1","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"answer 1","annotations":[]}]}],"usage":{"input_tokens":5,"output_tokens":3}}}`),
			// Turn 2 (delta on same kept socket)
			[]byte(`{"type":"response.created","response":{"id":"resp_turn2","status":"in_progress","previous_response_id":"resp_turn1"}}`),
			[]byte(`{"type":"response.output_item.done","item":{"id":"msg_2","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"answer 2","annotations":[]}]}}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_turn2","status":"completed","output":[{"id":"msg_2","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"answer 2","annotations":[]}]}],"usage":{"input_tokens":2,"output_tokens":3}}}`),
			// Turn 3 (kept socket fails with previous_response_not_found -> must retry full on wsConn2)
			[]byte(`{"type":"error","error":{"code":"previous_response_not_found","message":"expired"}}`),
		},
	}
	wsConn2 := &openAIWSCaptureConn{
		events: [][]byte{
			[]byte(`{"type":"response.created","response":{"id":"resp_turn3","status":"in_progress","previous_response_id":null}}`),
			[]byte(`{"type":"response.output_text.delta","delta":"answer 3 fresh"}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_turn3","status":"completed","output":[],"usage":{"input_tokens":10,"output_tokens":4}}}`),
		},
	}
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSQueueDialer{conns: []openAIWSClientConn{wsConn1, wsConn2}}
	defer wsTransport.Close()

	account := &Account{
		ID:          6202,
		Name:        "oauth-auto-upgrade-delta",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		httpUpstream:     &httpUpstreamRecorder{},
		cache:            &stubGatewayCache{},
		cfg:              cfg,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}

	runTurn := func(body string) string {
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader([]byte(body)))
		c.Request.Header.Set("Content-Type", "application/json")
		c.Request.Header.Set("User-Agent", "codex_cli_rs/0.173.0")
		c.Request.Header.Set("session_id", "http-delta-session-1")
		res, err := svc.Forward(context.Background(), c, account, []byte(body))
		require.NoError(t, err)
		require.NotNil(t, res)
		return rec.Body.String()
	}

	sse1 := runTurn(`{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-http-delta-1","input":[{"type":"message","role":"user","content":"q1"}]}`)
	require.NotContains(t, sse1, "responsesapi.websocket_timing", "WS-only timing frame must not leak into HTTP SSE")
	require.Contains(t, sse1, "resp_turn1")

	sse2 := runTurn(`{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-http-delta-1","input":[{"type":"message","role":"user","content":"q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer 1"}]},{"type":"message","role":"user","content":"q2"}]}`)
	require.Contains(t, sse2, "answer 2")

	sse3 := runTurn(`{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-http-delta-1","input":[{"type":"message","role":"user","content":"q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer 1"}]},{"type":"message","role":"user","content":"q2"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer 2"}]},{"type":"message","role":"user","content":"q3"}]}`)
	require.Contains(t, sse3, "answer 3 fresh")

	wsConn1.mu.Lock()
	require.Len(t, wsConn1.writes, 3)
	turn2Wire := requestToJSONString(wsConn1.writes[1])
	wsConn1.mu.Unlock()
	require.Equal(t, "resp_turn1", gjson.Get(turn2Wire, "previous_response_id").String(), "Turn 2 must fold into delta with previous_response_id")
	require.Len(t, gjson.Get(turn2Wire, "input").Array(), 1)
	require.Equal(t, "q2", gjson.Get(turn2Wire, "input.0.content").String())

	wsConn2.mu.Lock()
	require.Len(t, wsConn2.writes, 1, "Turn 3 must transparently retry full payload on a fresh socket")
	turn3Fresh := requestToJSONString(wsConn2.writes[0])
	wsConn2.mu.Unlock()
	require.Empty(t, gjson.Get(turn3Fresh, "previous_response_id").String())
	require.Len(t, gjson.Get(turn3Fresh, "input").Array(), 5)
}

func TestCodexWSTransport_PreOutputOverloadErrorTriggersAccountFailover(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	wsConn := &openAIWSCaptureConn{
		events: [][]byte{
			[]byte(`{"type":"error","error":{"code":"server_is_overloaded","message":"Our servers are currently overloaded."}}`),
		},
	}
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSQueueDialer{conns: []openAIWSClientConn{wsConn}}
	defer wsTransport.Close()

	httpCalls := 0
	httpUpstream := &customHTTPUpstreamStub{
		doFunc: func(req *http.Request) (*http.Response, error) {
			httpCalls++
			return nil, errors.New("should not retry HTTP on same overloaded account")
		},
	}
	account := &Account{
		ID:          6203,
		Name:        "oauth-ws-overload",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		httpUpstream:     httpUpstream,
		cache:            &stubGatewayCache{},
		cfg:              cfg,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}

	reqBody := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"test","input":[{"type":"message","role":"user","content":"hi"}]}`)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(reqBody))
	c.Request.Header.Set("Content-Type", "application/json")
	c.Request.Header.Set("User-Agent", "codex_cli_rs/0.173.0")

	_, err := svc.Forward(context.Background(), c, account, reqBody)
	var failoverErr *UpstreamFailoverError
	require.ErrorAs(t, err, &failoverErr, "pre-output server_is_overloaded on WS transport must return UpstreamFailoverError")
	require.Equal(t, http.StatusServiceUnavailable, failoverErr.StatusCode)
	require.Equal(t, 0, httpCalls, "overloaded account must fail over to another account instead of retrying HTTP on the same account")
}

type openAIWSTooBigReadConn struct {
	mu     sync.Mutex
	closed bool
}

func (c *openAIWSTooBigReadConn) WriteJSON(context.Context, any) error { return nil }
func (c *openAIWSTooBigReadConn) ReadMessage(context.Context) ([]byte, error) {
	return nil, coderws.CloseError{Code: coderws.StatusMessageTooBig, Reason: "message too big"}
}
func (c *openAIWSTooBigReadConn) Ping(context.Context) error { return nil }
func (c *openAIWSTooBigReadConn) Close() error {
	c.mu.Lock()
	c.closed = true
	c.mu.Unlock()
	return nil
}

type openAIWSTooBigDialer struct {
	conn     openAIWSClientConn
	dialFunc func() openAIWSClientConn
}

func (d *openAIWSTooBigDialer) Dial(context.Context, string, http.Header, string) (openAIWSClientConn, int, http.Header, error) {
	if d.dialFunc != nil {
		return d.dialFunc(), http.StatusSwitchingProtocols, http.Header{}, nil
	}
	return d.conn, http.StatusSwitchingProtocols, http.Header{}, nil
}

type customHTTPUpstreamStub struct {
	doFunc func(req *http.Request) (*http.Response, error)
}

func (s *customHTTPUpstreamStub) Do(req *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	return s.doFunc(req)
}

func (s *customHTTPUpstreamStub) DoWithTLS(req *http.Request, _ string, _ int64, _ int, _ *tlsfingerprint.Profile) (*http.Response, error) {
	return s.doFunc(req)
}

func TestOpenAIWSConn_ActiveReadLivenessPingWatchdog(t *testing.T) {
	origQuiet, origPong := openAIWSActiveReadQuietInterval, openAIWSActiveReadPongTimeout
	openAIWSActiveReadQuietInterval = 25 * time.Millisecond
	openAIWSActiveReadPongTimeout = 40 * time.Millisecond
	t.Cleanup(func() {
		openAIWSActiveReadQuietInterval = origQuiet
		openAIWSActiveReadPongTimeout = origPong
	})

	t.Run("alive_thinking_conn_answers_ping_then_delivers_frame", func(t *testing.T) {
		var pings atomic.Int32
		frameCh := make(chan []byte, 1)
		ws := &activePingTestWSConn{
			pingFunc: func(ctx context.Context) error {
				if pings.Add(1) == 2 {
					frameCh <- []byte(`{"type":"response.output_text.delta","delta":"ok"}`)
				}
				return nil
			},
		}
		conn := &openAIWSConn{
			id:                "test-alive",
			ws:                ws,
			closedCh:          make(chan struct{}),
			readerLoopResults: frameCh,
		}
		msg, err := conn.readMessageWithContextTimeout(context.Background(), 2*time.Second)
		require.NoError(t, err)
		require.Contains(t, string(msg), `"delta":"ok"`)
		require.GreaterOrEqual(t, pings.Load(), int32(2))
	})

	t.Run("dead_conn_fails_active_ping_and_aborts_promptly", func(t *testing.T) {
		ws := &activePingTestWSConn{
			pingFunc: func(ctx context.Context) error {
				return errors.New("pong timeout")
			},
		}
		connCtx, connCancel := context.WithCancel(context.Background())
		defer connCancel()
		conn := &openAIWSConn{
			id:                "test-dead",
			ws:                ws,
			closedCh:          make(chan struct{}),
			connCtx:           connCtx,
			connCancel:        connCancel,
			readerLoopResults: make(chan []byte),
		}
		_, err := conn.readMessageWithContextTimeout(context.Background(), 5*time.Second)
		require.Error(t, err)
		require.Contains(t, err.Error(), "active keepalive ping failed")
		require.True(t, ws.closed.Load(), "dead connection must be aborted immediately")
	})

	t.Run("frame_arriving_mid_ping_never_cancels_ping_ctx_or_aborts_conn", func(t *testing.T) {
		pingStarted := make(chan struct{})
		releasePing := make(chan struct{})
		pingCtxErr := make(chan error, 1)
		frameCh := make(chan []byte, 1)
		ws := &activePingTestWSConn{
			pingFunc: func(ctx context.Context) error {
				close(pingStarted)
				<-releasePing
				pingCtxErr <- ctx.Err()
				return nil
			},
		}
		connCtx, connCancel := context.WithCancel(context.Background())
		defer connCancel()
		conn := &openAIWSConn{
			id:                "test-concurrent-frame",
			ws:                ws,
			closedCh:          make(chan struct{}),
			connCtx:           connCtx,
			connCancel:        connCancel,
			readerLoopResults: frameCh,
		}
		go func() {
			<-pingStarted
			conn.framesReceived.Add(1)
			frameCh <- []byte(`{"type":"response.output_text.delta","delta":"arrived-mid-ping"}`)
		}()
		msg, err := conn.readMessageWithContextTimeout(context.Background(), 2*time.Second)
		require.NoError(t, err)
		require.Contains(t, string(msg), "arrived-mid-ping")
		close(releasePing)
		require.NoError(t, <-pingCtxErr, "receiving a data frame must not cancel in-flight Ping context")
		require.False(t, ws.closed.Load(), "healthy connection must remain open after concurrent frame+ping")
	})
}

func TestParseOpenAICodexUsageSnapshotFromRateLimitsEvent(t *testing.T) {
	codexEvent := []byte(`{"type":"codex.rate_limits","plan_type":"pro","rate_limits":{"primary":{"used_percent":37.5,"window_minutes":300,"reset_after_seconds":1200},"secondary":{"used_percent":14.0,"window_minutes":10080,"reset_after_seconds":86400}}}`)
	snap := parseOpenAICodexUsageSnapshotFromRateLimitsEvent(codexEvent)
	require.NotNil(t, snap)
	norm := snap.Normalize()
	require.NotNil(t, norm)
	require.NotNil(t, norm.Used5hPercent)
	require.InDelta(t, 37.5, *norm.Used5hPercent, 0.001)
	require.NotNil(t, norm.Used7dPercent)
	require.InDelta(t, 14.0, *norm.Used7dPercent, 0.001)

	// Non-codex metered buckets (e.g. spark/pro) must be ignored.
	otherEvent := []byte(`{"type":"codex.rate_limits","metered_limit_name":"codex_other","rate_limits":{"primary":{"used_percent":99,"window_minutes":300}}}`)
	require.Nil(t, parseOpenAICodexUsageSnapshotFromRateLimitsEvent(otherEvent))
}

func TestOpenAIWSIngress_OAuthInvalidEncryptedContentAutoStripsAndRetries(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.MinIdlePerAccount = 0
	cfg.Gateway.OpenAIWS.MaxConnsPerAccount = 2

	conn1 := &openAIWSCaptureConn{
		events: [][]byte{
			[]byte(`{"type":"error","error":{"type":"invalid_request_error","code":"invalid_encrypted_content","message":"The encrypted content could not be verified."}}`),
		},
	}
	conn2 := &openAIWSCaptureConn{
		events: [][]byte{
			[]byte(`{"type":"response.created","response":{"id":"resp_recovered","status":"in_progress"}}`),
			[]byte(`{"type":"response.output_text.delta","delta":"recovered without error"}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_recovered","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":3}}}`),
		},
	}
	pool := newOpenAIWSConnPool(cfg)
	pool.setClientDialerForTest(&openAIWSQueueDialer{conns: []openAIWSClientConn{conn1, conn2}})
	defer pool.Close()

	account := &Account{
		ID:          6401,
		Name:        "oauth-ingress-invalid-enc",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		httpUpstream:     &httpUpstreamRecorder{},
		cache:            &stubGatewayCache{},
		cfg:              cfg,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		openaiWSPool:     pool,
	}

	serverErrCh := make(chan error, 1)
	wsServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := coderws.Accept(w, r, nil)
		if err != nil {
			serverErrCh <- err
			return
		}
		defer func() { _ = conn.CloseNow() }()

		rec := httptest.NewRecorder()
		ginCtx, _ := gin.CreateTestContext(rec)
		ginCtx.Request = r.Clone(r.Context())
		_, firstMsg, readErr := conn.Read(r.Context())
		if readErr != nil {
			serverErrCh <- readErr
			return
		}
		serverErrCh <- svc.ProxyResponsesWebSocketFromClient(r.Context(), ginCtx, conn, account, "tok-oauth", firstMsg, nil)
	}))
	defer wsServer.Close()

	clientConn, _, err := coderws.Dial(context.Background(), "ws"+strings.TrimPrefix(wsServer.URL, "http"), nil)
	require.NoError(t, err)
	defer func() { _ = clientConn.CloseNow() }()

	turnPayload := `{"type":"response.create","model":"gpt-5.4","store":false,"instructions":"help","input":[{"type":"reasoning","id":"rs_foreign","encrypted_content":"unknown-foreign-seal-after-restart","summary":[]},{"type":"message","role":"user","content":"continue"}]}`
	require.NoError(t, clientConn.Write(context.Background(), coderws.MessageText, []byte(turnPayload)))

	var gotTypes []string
	for {
		_, msg, readErr := clientConn.Read(context.Background())
		require.NoError(t, readErr)
		evType := gjson.GetBytes(msg, "type").String()
		gotTypes = append(gotTypes, evType)
		if evType == "response.completed" {
			break
		}
	}
	require.NotContains(t, gotTypes, "error", "invalid_encrypted_content must be stripped and retried without leaking error to client")
	require.Contains(t, gotTypes, "response.output_text.delta")
	require.Contains(t, gotTypes, "response.completed")

	require.NoError(t, clientConn.Close(coderws.StatusNormalClosure, "done"))
	require.NoError(t, <-serverErrCh)

	// Verify second upstream write stripped the rejected encrypted reasoning item.
	conn2.mu.Lock()
	require.Len(t, conn2.writes, 1)
	retryJSON := requestToJSONString(conn2.writes[0])
	conn2.mu.Unlock()
	require.NotContains(t, retryJSON, "unknown-foreign-seal-after-restart")
	require.Contains(t, retryJSON, `"continue"`)
}

type activePingTestWSConn struct {
	pingFunc func(ctx context.Context) error
	closed   atomic.Bool
}

func (c *activePingTestWSConn) WriteJSON(context.Context, any) error        { return nil }
func (c *activePingTestWSConn) ReadMessage(context.Context) ([]byte, error) { return nil, io.EOF }
func (c *activePingTestWSConn) Ping(ctx context.Context) error              { return c.pingFunc(ctx) }
func (c *activePingTestWSConn) Close() error                                { c.closed.Store(true); return nil }
func (c *activePingTestWSConn) CloseNow() error                             { c.closed.Store(true); return nil }

func TestOpenAICompactGuard_TripsResetsAndExpires(t *testing.T) {
	guard := newOpenAICompactGuard()
	now := time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)
	guard.nowFunc = func() time.Time { return now }

	// Auth errors and cancellations must not count.
	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusUnauthorized, errors.New("401"))
	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusForbidden, errors.New("403"))
	guard.recordFailure(2, "thread-1", "gpt-5.4", 0, context.Canceled)
	held, _ := guard.check(2, "thread-1", "gpt-5.4")
	require.False(t, held)

	// 2 failures do not trip yet; 3rd failure trips.
	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusInternalServerError, errors.New("boom 1"))
	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusServiceUnavailable, errors.New("boom 2"))
	held, _ = guard.check(2, "thread-1", "gpt-5.4")
	require.False(t, held)

	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusBadGateway, errors.New("boom 3"))
	held, reason := guard.check(2, "thread-1", "gpt-5.4")
	require.True(t, held)
	require.Equal(t, "boom 3", reason)

	// Different conversation or model is unaffected.
	heldOther, _ := guard.check(2, "thread-2", "gpt-5.4")
	require.False(t, heldOther)

	// Hold expires cleanly after 5 minutes.
	now = now.Add(openAICompactGuardHoldFor)
	held, _ = guard.check(2, "thread-1", "gpt-5.4")
	require.False(t, held)

	// Success clears counter immediately.
	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusInternalServerError, errors.New("e1"))
	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusInternalServerError, errors.New("e2"))
	guard.recordSuccess(2, "thread-1", "gpt-5.4")
	guard.recordFailure(2, "thread-1", "gpt-5.4", http.StatusInternalServerError, errors.New("e3"))
	held, _ = guard.check(2, "thread-1", "gpt-5.4")
	require.False(t, held)
}

func TestCodexWSTransport_ActiveWithNonNilIdlePluginManager(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	wsConn := &openAIWSCaptureConn{
		events: [][]byte{
			[]byte(`{"type":"response.created","response":{"id":"resp_pm_idle","status":"in_progress","previous_response_id":null}}`),
			[]byte(`{"type":"response.output_text.delta","delta":"via ws with idle plugin manager"}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_pm_idle","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":4}}}`),
		},
	}
	var dialCount atomic.Int32
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSTooBigDialer{
		dialFunc: func() openAIWSClientConn {
			dialCount.Add(1)
			return wsConn
		},
	}
	defer wsTransport.Close()

	httpCalls := 0
	httpUpstream := &customHTTPUpstreamStub{
		doFunc: func(req *http.Request) (*http.Response, error) {
			httpCalls++
			return nil, errors.New("unexpected plain HTTP fallback when WS upgrade is eligible")
		},
	}
	account := &Account{
		ID:          6204,
		Name:        "oauth-idle-pm",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	pm := &PluginManager{}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		httpUpstream:     httpUpstream,
		cache:            &stubGatewayCache{},
		cfg:              cfg,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}
	svc.SetPluginManager(pm)

	reqBody := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"test","input":[{"type":"message","role":"user","content":"hello"}]}`)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(reqBody))
	c.Request.Header.Set("Content-Type", "application/json")
	c.Request.Header.Set("User-Agent", "codex_cli_rs/0.173.0")

	result, err := svc.Forward(context.Background(), c, account, reqBody)
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, int32(1), dialCount.Load(), "non-nil idle PluginManager must still allow HTTP-to-WS upgrade")
	require.Equal(t, 0, httpCalls)
	require.Contains(t, rec.Body.String(), "via ws with idle plugin manager")

	// When an OpenAI OAuth plugin route IS active for this account, plugin routing takes precedence over WS upgrade.
	pm.route.Store(&pluginRoute{rolloutPercent: 100, unavailable: "simulated-plugin-route"})
	req, reqErr := http.NewRequestWithContext(context.Background(), http.MethodPost, chatgptCodexURL, bytes.NewReader(reqBody))
	require.NoError(t, reqErr)
	_, err = svc.doOpenAIUpstream(req, "", account)
	require.ErrorContains(t, err, "simulated-plugin-route")
	require.Equal(t, int32(1), dialCount.Load(), "active OpenAI OAuth plugin route must bypass WS auto-upgrade")
}

func TestCodexWSTransport_ReusedDeltaOverloadFailsOverWithoutFreshDial(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	wsConn1 := &openAIWSCaptureConn{
		events: [][]byte{
			// Turn 1 succeeds and parks socket.
			[]byte(`{"type":"response.created","response":{"id":"resp_reuse_1","status":"in_progress","previous_response_id":null}}`),
			[]byte(`{"type":"response.output_item.done","item":{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a1","annotations":[]}]}}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_reuse_1","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a1","annotations":[]}]}],"usage":{"input_tokens":5,"output_tokens":2}}}`),
			// Turn 2 delta receives server_is_overloaded -> must fail over immediately without fresh dial.
			[]byte(`{"type":"error","error":{"code":"server_is_overloaded","message":"Our servers are currently overloaded."}}`),
		},
	}
	var dialCount atomic.Int32
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSTooBigDialer{
		dialFunc: func() openAIWSClientConn {
			if dialCount.Add(1) == 1 {
				return wsConn1
			}
			return &openAIWSCaptureConn{}
		},
	}
	defer wsTransport.Close()

	httpCalls := 0
	httpUpstream := &customHTTPUpstreamStub{
		doFunc: func(req *http.Request) (*http.Response, error) {
			httpCalls++
			return nil, errors.New("unexpected HTTP call")
		},
	}
	account := &Account{
		ID:          6205,
		Name:        "oauth-reuse-overload",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		httpUpstream:     httpUpstream,
		cache:            &stubGatewayCache{},
		cfg:              cfg,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}
	svc.SetPluginManager(&PluginManager{})

	call := func(body string) error {
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader([]byte(body)))
		c.Request.Header.Set("Content-Type", "application/json")
		c.Request.Header.Set("User-Agent", "codex_cli_rs/0.173.0")
		c.Request.Header.Set("session_id", "reuse-overload-sess")
		_, err := svc.Forward(context.Background(), c, account, []byte(body))
		return err
	}

	require.NoError(t, call(`{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-reuse-1","input":[{"type":"message","role":"user","content":"q1"}]}`))
	err := call(`{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-reuse-1","input":[{"type":"message","role":"user","content":"q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a1"}]},{"type":"message","role":"user","content":"q2"}]}`)
	var failoverErr *UpstreamFailoverError
	require.ErrorAs(t, err, &failoverErr)
	require.Equal(t, http.StatusServiceUnavailable, failoverErr.StatusCode)
	require.Equal(t, int32(1), dialCount.Load(), "overloaded reused delta socket must fail over to another account instead of redialing the same account")
	require.Equal(t, 0, httpCalls)
}

type openAIWSReaderLoopCaptureConn struct {
	mu      sync.Mutex
	writes  [][]byte
	onWrite func(turnIdx int)
	readCh  chan []byte
	closeCh chan struct{}
	once    sync.Once
}

func newOpenAIWSReaderLoopCaptureConn() *openAIWSReaderLoopCaptureConn {
	return &openAIWSReaderLoopCaptureConn{
		readCh:  make(chan []byte, 32),
		closeCh: make(chan struct{}),
	}
}

func (c *openAIWSReaderLoopCaptureConn) RequiresReaderLoop() bool { return true }

func (c *openAIWSReaderLoopCaptureConn) WriteJSON(_ context.Context, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	c.mu.Lock()
	c.writes = append(c.writes, b)
	turnIdx := len(c.writes)
	cb := c.onWrite
	c.mu.Unlock()
	if cb != nil {
		cb(turnIdx)
	}
	return nil
}

func (c *openAIWSReaderLoopCaptureConn) ReadMessage(ctx context.Context) ([]byte, error) {
	select {
	case msg, ok := <-c.readCh:
		if !ok {
			return nil, io.EOF
		}
		return msg, nil
	case <-c.closeCh:
		return nil, io.EOF
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (c *openAIWSReaderLoopCaptureConn) Ping(context.Context) error { return nil }

func (c *openAIWSReaderLoopCaptureConn) Close() error {
	c.once.Do(func() { close(c.closeCh) })
	return nil
}

func (c *openAIWSReaderLoopCaptureConn) CloseNow() error { return c.Close() }

func TestCodexWSTransport_RealWorldToolCallsNullPrevIDTrailingTimingAndFullReuse(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	wsConn := newOpenAIWSReaderLoopCaptureConn()
	var dialCount atomic.Int32
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSTooBigDialer{
		dialFunc: func() openAIWSClientConn {
			dialCount.Add(1)
			return wsConn
		},
	}
	defer wsTransport.Close()

	account := &Account{
		ID:          6206,
		Name:        "oauth-real-tool-delta",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		httpUpstream:     &httpUpstreamRecorder{},
		cache:            &stubGatewayCache{},
		cfg:              cfg,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}
	svc.SetPluginManager(&PluginManager{})

	enqueue := func(frames ...string) {
		for _, f := range frames {
			wsConn.readCh <- []byte(f)
		}
	}

	call := func(body string) string {
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader([]byte(body)))
		c.Request.Header.Set("Content-Type", "application/json")
		c.Request.Header.Set("User-Agent", "codex_cli_rs/0.173.0")
		res, err := svc.Forward(context.Background(), c, account, []byte(body))
		require.NoError(t, err)
		require.NotNil(t, res)
		return rec.Body.String()
	}

	// Respond to each turn only after WriteJSON delivers the request, matching a real WS server.
	wsConn.onWrite = func(turnIdx int) {
		switch turnIdx {
		case 1:
			// Turn 1: returns reasoning (with content), function_call (call_*), custom_tool_call (call_*),
			// response.completed, PLUS a trailing responsesapi.websocket_timing frame arriving while parked.
			enqueue(
				`{"type":"response.created","response":{"id":"resp_real_1","status":"in_progress","previous_response_id":null}}`,
				`{"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning","status":"completed","metadata":{"turn_id":"t1"},"summary":[{"type":"summary_text","text":"thinking"}],"content":[{"type":"reasoning_text","text":"internal"}],"encrypted_content":"enc_own_1"}}`,
				`{"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call","status":"completed","metadata":{"turn_id":"t1"},"call_id":"call_exec_1","name":"exec_command","arguments":"{\"cmd\":\"ls\"}"}}`,
				`{"type":"response.output_item.done","item":{"id":"ctc_1","type":"custom_tool_call","status":"completed","metadata":{"turn_id":"t1"},"call_id":"call_patch_1","name":"apply_patch","input":"*** Begin Patch"}}`,
				`{"type":"response.completed","response":{"id":"resp_real_1","status":"completed","output":[],"usage":{"input_tokens":10,"output_tokens":8}}}`,
				`{"type":"responsesapi.websocket_timing","timing":{"ms":12}}`,
			)
		case 2:
			// Real ChatGPT (store=false) responds with previous_response_id:null in response.created.
			enqueue(
				`{"type":"response.created","response":{"id":"resp_real_2","status":"in_progress","previous_response_id":null}}`,
				`{"type":"response.output_item.done","item":{"id":"msg_2","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"all green","annotations":[]}]}}`,
				`{"type":"response.completed","response":{"id":"resp_real_2","status":"completed","output":[],"usage":{"input_tokens":4,"output_tokens":3}}}`,
			)
		case 3:
			enqueue(
				`{"type":"response.created","response":{"id":"resp_real_3","status":"in_progress","previous_response_id":null}}`,
				`{"type":"response.output_text.delta","delta":"model switched on kept socket"}`,
				`{"type":"response.completed","response":{"id":"resp_real_3","status":"completed","output":[],"usage":{"input_tokens":12,"output_tokens":5}}}`,
			)
		}
	}

	turn1Body := `{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-real-tools-1","input":[{"type":"message","role":"user","content":"run tests"}]}`
	sse1 := call(turn1Body)
	require.Contains(t, sse1, "resp_real_1")

	// Wait for readerLoop to buffer the trailing timing frame into readerLoopResults while parked.
	wsTransport.mu.Lock()
	require.Len(t, wsTransport.kept, 1)
	var parkedConn *openAIWSConn
	for _, k := range wsTransport.kept {
		parkedConn = k.conn
	}
	wsTransport.mu.Unlock()
	require.Eventually(t, parkedConn.readerLoopPending, time.Second, 5*time.Millisecond)

	// Turn 2: replays reasoning + function_call + custom_tool_call + new tool outputs.
	turn2Body := `{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-real-tools-1","input":[` +
		`{"type":"message","role":"user","content":"run tests"},` +
		`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"thinking"}],"content":[{"type":"reasoning_text","text":"internal"}],"encrypted_content":"enc_own_1"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_exec_1","name":"exec_command","arguments":"{\"cmd\":\"ls\"}"},` +
		`{"type":"custom_tool_call","id":"ctc_1","call_id":"call_patch_1","name":"apply_patch","input":"*** Begin Patch"},` +
		`{"type":"function_call_output","call_id":"call_exec_1","output":"ok"},` +
		`{"type":"custom_tool_call_output","call_id":"call_patch_1","output":"patched"}` +
		`]}`
	sse2 := call(turn2Body)
	require.Contains(t, sse2, "all green")

	// Turn 3: changes model -> fieldsHash misses delta, but MUST reuse the parked socket to send full.
	turn3Body := `{"model":"gpt-5.5","stream":true,"instructions":"be brief","prompt_cache_key":"pck-real-tools-1","input":[{"type":"message","role":"user","content":"new model"}]}`
	sse3 := call(turn3Body)
	require.Contains(t, sse3, "model switched on kept socket")

	require.Equal(t, int32(1), dialCount.Load(), "all 3 turns (initial, tool delta, and delta-miss full) must share 1 WS socket")

	wsConn.mu.Lock()
	require.Len(t, wsConn.writes, 3)
	turn2Wire := string(wsConn.writes[1])
	turn3Wire := string(wsConn.writes[2])
	wsConn.mu.Unlock()

	require.Equal(t, "resp_real_1", gjson.Get(turn2Wire, "previous_response_id").String(), "Turn 2 must send previous_response_id delta despite trailing timing and null previous_response_id echo")
	turn2Input := gjson.Get(turn2Wire, "input").Array()
	require.Len(t, turn2Input, 2, "Turn 2 delta must contain only the 2 new tool outputs")
	require.Equal(t, "call_exec_1", turn2Input[0].Get("call_id").String(), "function_call_output call_id must stay unmodified")
	require.Equal(t, "call_patch_1", turn2Input[1].Get("call_id").String(), "custom_tool_call_output call_id must stay unmodified")

	require.False(t, gjson.Get(turn3Wire, "previous_response_id").Exists(), "Turn 3 after model switch must send full payload without previous_response_id")
	require.Len(t, gjson.Get(turn3Wire, "input").Array(), 1)
}

func TestCodexWSTransport_KeptPerAccountCapPeerCloseAndDirtyFrame(t *testing.T) {
	tr := newOpenAICodexWSTransport(time.Second, time.Second, time.Second)
	defer tr.Close()

	now := time.Date(2026, 12, 7, 15, 0, 0, 0, time.UTC)
	tr.nowFunc = func() time.Time { return now }

	// Park openAICodexWSMaxKeptPerAccount + 2 sockets for account 7 -> oldest 2 must be evicted.
	for i := range openAICodexWSMaxKeptPerAccount + 2 {
		now = now.Add(time.Second)
		raw := newOpenAIWSReaderLoopCaptureConn()
		conn := newOpenAIWSConn(fmt.Sprintf("cap-%d", i), 7, raw, nil)
		tr.putKept(&keptCodexWSSocket{
			key:       fmt.Sprintf("7\x00sess-%d", i),
			accountID: 7,
			conn:      conn,
			openedAt:  now,
		})
	}
	tr.mu.Lock()
	require.Len(t, tr.kept, openAICodexWSMaxKeptPerAccount)
	_, hasOldest := tr.kept["7\x00sess-0"]
	_, hasNewest := tr.kept[fmt.Sprintf("7\x00sess-%d", openAICodexWSMaxKeptPerAccount+1)]
	tr.mu.Unlock()
	require.False(t, hasOldest, "oldest per-account socket must be evicted")
	require.True(t, hasNewest)

	// Peer closing a parked socket must evict it immediately via onPeerClosed.
	peerRaw := newOpenAIWSReaderLoopCaptureConn()
	peerConn := newOpenAIWSConn("peer-close", 8, peerRaw, nil)
	tr.putKept(&keptCodexWSSocket{
		key:       "8\x00peer-close",
		accountID: 8,
		conn:      peerConn,
		openedAt:  now,
	})
	close(peerRaw.readCh)
	require.Eventually(t, func() bool {
		tr.mu.Lock()
		defer tr.mu.Unlock()
		_, ok := tr.kept["8\x00peer-close"]
		return !ok
	}, time.Second, 5*time.Millisecond, "peer-closed parked socket must be evicted immediately")

	// Unexpected non-telemetry frame while parked must be rejected as dirty.
	dirtyRaw := newOpenAIWSReaderLoopCaptureConn()
	dirtyConn := newOpenAIWSConn("dirty", 9, dirtyRaw, nil)
	tr.putKept(&keptCodexWSSocket{
		key:       "9\x00dirty",
		accountID: 9,
		conn:      dirtyConn,
		openedAt:  now,
	})
	dirtyRaw.readCh <- []byte(`{"type":"response.output_text.delta","delta":"unexpected"}`)
	require.Eventually(t, dirtyConn.readerLoopPending, time.Second, 5*time.Millisecond)
	got, miss := tr.takeKept("9\x00dirty")
	require.Nil(t, got)
	require.Equal(t, "dirty", miss)
}

func TestCodexWSTransport_PrefixMismatchStructuralDetail(t *testing.T) {
	turn1Body := []byte(`{"model":"gpt-6.1-sol","stream":true,"store":false,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"SUPER_SECRET_USER_PROMPT"}]}]}`)
	shape1, ok := computeCodexWSTurnShape(turn1Body)
	require.True(t, ok)

	rsDigest, rsSig, ok := canonicalCodexWSItemHashFromRaw([]byte(`{"id":"rs_1","type":"reasoning","summary":[{"type":"summary_text","text":"SECRET_THOUGHT"}],"encrypted_content":"enc_secret_blob"}`))
	require.True(t, ok)
	msgDigest, msgSig, ok := canonicalCodexWSItemHashFromRaw([]byte(`{"id":"msg_1","type":"message","status":"completed","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"SECRET_ASSISTANT_REPLY"}]}`))
	require.True(t, ok)

	kept := &keptCodexWSSocket{
		lastResponseID: "resp_1",
		fieldsHash:     shape1.fieldsHash,
		inputHashes:    shape1.itemHashes,
		inputSigs:      shape1.itemSigs,
		outputHashes:   []codexWSItemDigest{rsDigest, msgDigest},
		outputSigs:     []string{rsSig, msgSig},
		outputSealed:   []bool{true, false},
	}

	// Case 1: assistant message echoed without "phase" -> reports key signature diff with zero plaintext.
	turn2MissingPhase := []byte(`{"model":"gpt-6.1-sol","stream":true,"store":false,"input":[
		{"type":"message","role":"user","content":[{"type":"input_text","text":"SUPER_SECRET_USER_PROMPT"}]},
		{"type":"reasoning","summary":[{"type":"summary_text","text":"SECRET_THOUGHT"}],"encrypted_content":"enc_secret_blob"},
		{"type":"message","role":"assistant","content":[{"type":"output_text","text":"SECRET_ASSISTANT_REPLY"}]},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"FOLLOWUP_SECRET"}]}
	]}`)
	shape2, ok := computeCodexWSTurnShape(turn2MissingPhase)
	require.True(t, ok)
	_, miss, detail := buildCodexWSDeltaMessage(kept, shape2)
	require.Equal(t, "prefix", miss)
	require.Equal(t, "out:1/2:message[content,phase,role]->message[content,role]", detail)
	require.NotContains(t, detail, "SECRET")

	// Case 2: reasoning echoed with empty summary (stripped) -> advances past sealed reasoning and hits delta.
	turn2ChangedReasoning := []byte(`{"model":"gpt-6.1-sol","stream":true,"store":false,"input":[
		{"type":"message","role":"user","content":[{"type":"input_text","text":"SUPER_SECRET_USER_PROMPT"}]},
		{"type":"reasoning","summary":[],"encrypted_content":"enc_secret_blob"},
		{"type":"message","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"SECRET_ASSISTANT_REPLY"}]},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"FOLLOWUP_SECRET"}]}
	]}`)
	shape3, ok := computeCodexWSTurnShape(turn2ChangedReasoning)
	require.True(t, ok)
	delta3, miss, detail := buildCodexWSDeltaMessage(kept, shape3)
	require.Empty(t, miss, "stripped reasoning summary must still hit delta (detail=%s)", detail)
	require.Equal(t, "resp_1", gjson.GetBytes(delta3, "previous_response_id").String())
	require.Equal(t, int64(1), gjson.GetBytes(delta3, "input.#").Int())

	// Case 2b: non-reasoning output item replaced by wrong item type -> reports structural diff with zero plaintext.
	turn2WrongType := []byte(`{"model":"gpt-6.1-sol","stream":true,"store":false,"input":[
		{"type":"message","role":"user","content":[{"type":"input_text","text":"SUPER_SECRET_USER_PROMPT"}]},
		{"type":"function_call","call_id":"call_secret","name":"shell","arguments":"SECRET"},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"FOLLOWUP_SECRET"}]}
	]}`)
	shape3b, ok := computeCodexWSTurnShape(turn2WrongType)
	require.True(t, ok)
	_, miss, detail = buildCodexWSDeltaMessage(kept, shape3b)
	require.Equal(t, "prefix", miss)
	require.Equal(t, "out:1/2:message[content,phase,role]->function_call[arguments,call_id,name]", detail)
	require.NotContains(t, detail, "SECRET")

	// Case 3: earlier input item modified -> reports in:0/1 signature with zero plaintext.
	turn2MutatedInput := []byte(`{"model":"gpt-6.1-sol","stream":true,"store":false,"input":[
		{"type":"message","role":"user","content":[{"type":"input_text","text":"MUTATED_SECRET"}]},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"FOLLOWUP_SECRET"}]}
	]}`)
	shape4, ok := computeCodexWSTurnShape(turn2MutatedInput)
	require.True(t, ok)
	_, miss, detail = buildCodexWSDeltaMessage(kept, shape4)
	require.Equal(t, "prefix", miss)
	require.Equal(t, "in:0/1:message[content,role]->message[content,role]", detail)
	require.NotContains(t, detail, "SECRET")
}

func TestCodexWSTransport_RespectsUpstreamAdaptiveMaxMessageBytesHeader(t *testing.T) {
	accountID := int64(6299)
	t.Cleanup(func() { recordOpenAIWSUpstreamMessageLimit(accountID, nil) })

	wsTransport := newOpenAICodexWSTransport(time.Second, time.Second, time.Second)
	defer wsTransport.Close()

	require.False(t, wsTransport.isTooBigShunned(accountID, 256*1024))

	// Upstream announces 200 KiB limit -> threshold = 200 KiB - 64 KiB = 136 KiB
	recordOpenAIWSUpstreamMessageLimit(accountID, http.Header{
		http.CanonicalHeaderKey(openAIWSMaxMessageBytesHeader): []string{"204800"},
	})
	require.False(t, wsTransport.isTooBigShunned(accountID, 100*1024))
	require.True(t, wsTransport.isTooBigShunned(accountID, 150*1024), "payload exceeding observed upstream WS limit minus safety margin must immediately bypass WS to HTTP+zstd")
}

func TestCodexWSTransport_AttachClientMetadataPreservesBytesAndNoHTMLEscape(t *testing.T) {
	// Keep non-alphabetical key order and literal '<', '>', '&' characters.
	raw := []byte(`{"z_instructions":"<system>a & b</system>","a_model":"gpt-5.4","input":[{"type":"message","role":"user","content":"<tag>hi</tag>"}]}`)
	hdr := http.Header{}
	hdr.Set(openAIWSTurnStateHeader, "turn-state-blob-1")
	hdr.Set(responsesLiteHeader, "true")

	out := attachCodexWSHeaderClientMetadata(raw, hdr)
	// Prefix before closing brace must remain byte-for-byte identical (no key sorting, no \u003c escaping).
	require.True(t, bytes.HasPrefix(out, raw[:len(raw)-1]), "prompt prefix bytes must remain byte-for-byte identical")
	require.Contains(t, string(out), `<system>a & b</system>`)
	require.NotContains(t, string(out), `\u003c`)
	require.Equal(t, "turn-state-blob-1", gjson.GetBytes(out, "client_metadata.x-codex-turn-state").String())
	require.Equal(t, "true", gjson.GetBytes(out, "client_metadata."+responsesLiteWSMetadataKey).String())
}

func TestCodexWSTransport_PrematureNormalCloseReturnsUnexpectedEOF(t *testing.T) {
	rawConn := &codexWSPrematureCloseConn{
		frames: [][]byte{
			[]byte(`{"type":"response.created","response":{"id":"resp_cut"}}`),
		},
		closeErr: coderws.CloseError{Code: coderws.StatusNormalClosure, Reason: "server restart"},
	}
	conn := newOpenAIWSConn("codex_cut_1", 1, rawConn, nil)
	body := &codexWSSSEBody{
		ctx:         context.Background(),
		kept:        &keptCodexWSSocket{conn: conn},
		readTimeout: time.Second,
	}

	buf := make([]byte, 4096)
	n, err := body.Read(buf)
	require.NoError(t, err)
	require.Contains(t, string(buf[:n]), "response.created")

	// Next read sees StatusNormalClosure before response.completed -> must return io.ErrUnexpectedEOF.
	_, err = body.Read(buf)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
}

type codexWSPrematureCloseConn struct {
	frames   [][]byte
	closeErr error
	idx      int
}

func (c *codexWSPrematureCloseConn) WriteJSON(context.Context, any) error { return nil }
func (c *codexWSPrematureCloseConn) Ping(context.Context) error           { return nil }
func (c *codexWSPrematureCloseConn) Close() error                         { return nil }
func (c *codexWSPrematureCloseConn) ReadMessage(context.Context) ([]byte, error) {
	if c.idx < len(c.frames) {
		f := c.frames[c.idx]
		c.idx++
		return f, nil
	}
	return nil, c.closeErr
}

func TestCodexWSTransport_SkipContextBypassesDialEvenAfterDetach(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	var dialCount atomic.Int32
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSTooBigDialer{
		dialFunc: func() openAIWSClientConn {
			dialCount.Add(1)
			return &openAIWSTooBigReadConn{}
		},
	}
	defer wsTransport.Close()

	var httpCalls atomic.Int32
	httpUpstream := &customHTTPUpstreamStub{
		doFunc: func(req *http.Request) (*http.Response, error) {
			httpCalls.Add(1)
			require.True(t, IsOpenAISkipCodexWSTransport(req.Context()))
			sse := strings.Join([]string{
				"event: response.created",
				`data: {"type":"response.created","response":{"id":"resp_skip_ws","status":"in_progress"}}`,
				"",
				"event: response.completed",
				`data: {"type":"response.completed","response":{"id":"resp_skip_ws","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":3}}}`,
				"",
				"",
			}, "\n")
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader(sse)),
			}, nil
		},
	}

	account := &Account{
		ID:          6209,
		Name:        "oauth-skip-ws-on-failover",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	svc := &OpenAIGatewayService{
		cfg:              cfg,
		httpUpstream:     httpUpstream,
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}

	body := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"test","input":[{"type":"message","role":"user","content":"retry"}]}`)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(body))
	c.Request.Header.Set("Content-Type", "application/json")
	c.Request.Header.Set("User-Agent", "codex_cli_rs/0.114.0")

	forwardCtx := WithOpenAISkipCodexWSTransport(c.Request.Context())
	result, err := svc.Forward(forwardCtx, c, account, body)
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, int32(0), dialCount.Load(), "failover retry with skip-WS context must never dial a cold WS")
	require.Equal(t, int32(1), httpCalls.Load(), "failover retry must go directly to HTTP upstream")
}

func TestCodexWSTransport_SkipColdDialReusesWarmSocketAndSkipsNoKept(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	wsConn1 := &openAIWSCaptureConn{
		events: [][]byte{
			// Turn 1 (warm-up dial with switchCount==0)
			[]byte(`{"type":"response.created","response":{"id":"resp_warm_1","status":"in_progress","previous_response_id":null}}`),
			[]byte(`{"type":"response.output_item.done","item":{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"warm answer 1","annotations":[]}]}}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_warm_1","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"warm answer 1","annotations":[]}]}],"usage":{"input_tokens":5,"output_tokens":3}}}`),
			// Turn 2 (reused warm socket under WithOpenAICodexWSSkipColdDial -> mode=delta)
			[]byte(`{"type":"response.created","response":{"id":"resp_warm_2","status":"in_progress","previous_response_id":"resp_warm_1"}}`),
			[]byte(`{"type":"response.output_item.done","item":{"id":"msg_2","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"warm answer 2","annotations":[]}]}}`),
			[]byte(`{"type":"response.completed","response":{"id":"resp_warm_2","status":"completed","output":[{"id":"msg_2","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"warm answer 2","annotations":[]}]}],"usage":{"input_tokens":2,"output_tokens":3}}}`),
			// Turn 3 (parked socket triggers errCodexWSRetryFresh -> must fall back to HTTP without cold dial)
			[]byte(`{"type":"error","error":{"code":"previous_response_not_found","message":"expired"}}`),
		},
	}

	var dialCount atomic.Int32
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSTooBigDialer{
		dialFunc: func() openAIWSClientConn {
			dialCount.Add(1)
			return wsConn1
		},
	}
	defer wsTransport.Close()

	var httpCalls atomic.Int32
	httpUpstream := &customHTTPUpstreamStub{
		doFunc: func(req *http.Request) (*http.Response, error) {
			httpCalls.Add(1)
			sse := strings.Join([]string{
				"event: response.created",
				`data: {"type":"response.created","response":{"id":"resp_http_fallback","status":"in_progress"}}`,
				"",
				"event: response.output_text.delta",
				`data: {"type":"response.output_text.delta","delta":"via http fallback"}`,
				"",
				"event: response.completed",
				`data: {"type":"response.completed","response":{"id":"resp_http_fallback","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":3}}}`,
				"",
				"",
			}, "\n")
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader(sse)),
			}, nil
		},
	}

	account := &Account{
		ID:          6210,
		Name:        "oauth-skip-cold-dial",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-uuid"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		cfg:              cfg,
		httpUpstream:     httpUpstream,
		cache:            &stubGatewayCache{},
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}

	run := func(skipColdDial bool, sessionHeader, body string) string {
		t.Helper()
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader([]byte(body)))
		c.Request.Header.Set("Content-Type", "application/json")
		c.Request.Header.Set("User-Agent", "codex_cli_rs/0.167.0")
		c.Request.Header.Set("session-id", sessionHeader)
		ctx := c.Request.Context()
		if skipColdDial {
			ctx = WithOpenAICodexWSSkipColdDial(ctx)
		}
		res, err := svc.Forward(ctx, c, account, []byte(body))
		require.NoError(t, err)
		require.NotNil(t, res)
		return rec.Body.String()
	}

	// 1. With no kept socket, skipColdDial must bypass WS dial and go straight to HTTP.
	out0 := run(true, "sess-cold-miss", `{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-warm-1","input":[{"type":"message","role":"user","content":"q0"}]}`)
	require.Contains(t, out0, "via http fallback")
	require.Equal(t, int32(0), dialCount.Load(), "no_kept with skipColdDial must not dial WS")
	require.Equal(t, int32(1), httpCalls.Load())

	// 2. Normal attempt (switchCount==0) dials once and parks the warm WS socket.
	out1 := run(false, "sess-warm-1", `{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-warm-1","input":[{"type":"message","role":"user","content":"q1"}]}`)
	require.Contains(t, out1, "warm answer 1")
	require.Equal(t, int32(1), dialCount.Load())
	require.Equal(t, int32(1), httpCalls.Load())

	// 3. Failover retry (skipColdDial=true) hitting the same warm (account, session) reuses the kept socket for delta!
	out2 := run(true, "sess-warm-1", `{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-warm-1","input":[{"type":"message","role":"user","content":"q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"warm answer 1"}]},{"type":"message","role":"user","content":"q2"}]}`)
	require.Contains(t, out2, "warm answer 2")
	require.Equal(t, int32(1), dialCount.Load(), "warm kept socket must be reused without dialing")
	require.Equal(t, int32(1), httpCalls.Load(), "warm kept socket reuse must not fall back to HTTP")

	wsConn1.mu.Lock()
	require.Len(t, wsConn1.writes, 2)
	turn2Wire := requestToJSONString(wsConn1.writes[1])
	wsConn1.mu.Unlock()
	require.Equal(t, "resp_warm_1", gjson.Get(turn2Wire, "previous_response_id").String(), "warm WS reuse on failover must send delta")

	// 4. When the kept socket fails with errCodexWSRetryFresh under skipColdDial, fall back to HTTP without a cold dial.
	out3 := run(true, "sess-warm-1", `{"model":"gpt-5.4","stream":true,"instructions":"be brief","prompt_cache_key":"pck-warm-1","input":[{"type":"message","role":"user","content":"q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"warm answer 1"}]},{"type":"message","role":"user","content":"q2"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"warm answer 2"}]},{"type":"message","role":"user","content":"q3"}]}`)
	require.Contains(t, out3, "via http fallback")
	require.Equal(t, int32(1), dialCount.Load(), "retry_fresh under skipColdDial must never dial a fresh WS")
	require.Equal(t, int32(2), httpCalls.Load())
}

func TestCodexWSTransport_SessionKeyIsolatesSubagentsAndThreads(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newOpenAIWSV2TestConfig()
	cfg.Security.URLAllowlist.Enabled = false
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

	var (
		mu    sync.Mutex
		conns []*openAIWSReaderLoopCaptureConn
	)
	wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
	wsTransport.dialer = &openAIWSTooBigDialer{
		dialFunc: func() openAIWSClientConn {
			conn := newOpenAIWSReaderLoopCaptureConn()
			mu.Lock()
			connIdx := len(conns) + 1
			conns = append(conns, conn)
			mu.Unlock()
			conn.onWrite = func(turnIdx int) {
				respID := fmt.Sprintf("resp_c%d_t%d", connIdx, turnIdx)
				text := fmt.Sprintf("c%d-t%d", connIdx, turnIdx)
				conn.readCh <- []byte(fmt.Sprintf(`{"type":"response.created","response":{"id":%q,"status":"in_progress"}}`, respID))
				conn.readCh <- []byte(fmt.Sprintf(`{"type":"response.output_item.done","item":{"id":"msg_%d_%d","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":%q,"annotations":[]}]}}`, connIdx, turnIdx, text))
				conn.readCh <- []byte(fmt.Sprintf(`{"type":"response.completed","response":{"id":%q,"status":"completed","output":[{"id":"msg_%d_%d","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":%q,"annotations":[]}]}],"usage":{"input_tokens":5,"output_tokens":3}}}`, respID, connIdx, turnIdx, text))
			}
			return conn
		},
	}
	defer wsTransport.Close()

	account := &Account{
		ID:          6211,
		Name:        "oauth-thread-isolation",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 4,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-iso"},
		Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
	}
	repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
	svc := &OpenAIGatewayService{
		accountRepo:      repo,
		rateLimitService: &RateLimitService{accountRepo: repo},
		cfg:              cfg,
		httpUpstream:     &customHTTPUpstreamStub{},
		cache:            &stubGatewayCache{},
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		codexWSTransport: wsTransport,
	}

	send := func(headers map[string]string, body string) string {
		t.Helper()
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader([]byte(body)))
		c.Request.Header.Set("Content-Type", "application/json")
		c.Request.Header.Set("User-Agent", "codex_cli_rs/0.167.0")
		c.Request.Header.Set("session-id", "shared-sess-1")
		for k, v := range headers {
			c.Request.Header.Set(k, v)
		}
		res, err := svc.Forward(c.Request.Context(), c, account, []byte(body))
		require.NoError(t, err)
		require.NotNil(t, res)
		return rec.Body.String()
	}

	// 1. Main thread Turn 1 opens conn #1 and parks it under thread-main.
	send(map[string]string{"thread-id": "thread-main"},
		`{"model":"gpt-5.4","stream":true,"instructions":"main sys","prompt_cache_key":"shared-pck","input":[{"type":"message","role":"user","content":"main q1"}]}`)

	// 2. Interleaved guardian subagent with the SAME session-id & prompt_cache_key must NOT evict main's kept socket.
	send(map[string]string{"x-openai-subagent": "guardian"},
		`{"model":"gpt-5.4","stream":true,"instructions":"guardian sys","prompt_cache_key":"shared-pck","input":[{"type":"message","role":"user","content":"review tool call"}]}`)

	// 3. Interleaved child thread with different thread-id and memory request_kind must NOT evict main's kept socket.
	send(map[string]string{"thread-id": "thread-sub-2", "x-codex-turn-metadata": `{"thread_id":"thread-sub-2","request_kind":"memory"}`},
		`{"model":"gpt-5.4","stream":true,"instructions":"memory sys","prompt_cache_key":"shared-pck","input":[{"type":"message","role":"user","content":"summarize memory"}]}`)

	// 4. Main thread Turn 2 must still reuse conn #1 and send mode=delta (previous_response_id=resp_c1_t1).
	send(map[string]string{"thread-id": "thread-main"},
		`{"model":"gpt-5.4","stream":true,"instructions":"main sys","prompt_cache_key":"shared-pck","input":[{"type":"message","role":"user","content":"main q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"c1-t1"}]},{"type":"message","role":"user","content":"main q2"}]}`)

	mu.Lock()
	require.Len(t, conns, 3, "main, guardian, and memory sub-thread must each own separate sockets")
	mainConn := conns[0]
	mu.Unlock()

	mainConn.mu.Lock()
	require.Len(t, mainConn.writes, 2, "main thread Turn 2 must reuse conn #1")
	turn2Wire := string(mainConn.writes[1])
	mainConn.mu.Unlock()
	require.Equal(t, "resp_c1_t1", gjson.Get(turn2Wire, "previous_response_id").String(), "interleaved guardian/sub-thread must not break main thread mode=delta")
	require.Equal(t, int64(1), gjson.Get(turn2Wire, "input.#").Int())
}

func TestCodexWSTransport_TransientOverloadPreservesWarmSocket(t *testing.T) {
	gin.SetMode(gin.TestMode)

	runScenario := func(t *testing.T, name string, turn2Events [][]byte, expectReusedOnTurn3 bool) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			cfg := newOpenAIWSV2TestConfig()
			cfg.Security.URLAllowlist.Enabled = false
			cfg.Security.URLAllowlist.AllowInsecureHTTP = true
			cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true

			var (
				mu    sync.Mutex
				conns []*openAIWSReaderLoopCaptureConn
			)
			wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
			wsTransport.bareErrorDrainTimeout = 10 * time.Millisecond
			wsTransport.dialer = &openAIWSTooBigDialer{
				dialFunc: func() openAIWSClientConn {
					conn := newOpenAIWSReaderLoopCaptureConn()
					mu.Lock()
					connIdx := len(conns) + 1
					conns = append(conns, conn)
					mu.Unlock()
					conn.onWrite = func(turnIdx int) {
						if connIdx == 1 && turnIdx == 1 {
							conn.readCh <- []byte(`{"type":"response.created","response":{"id":"resp_anchor_1","status":"in_progress"}}`)
							conn.readCh <- []byte(`{"type":"response.output_item.done","item":{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"anchor answer","annotations":[]}]}}`)
							conn.readCh <- []byte(`{"type":"response.completed","response":{"id":"resp_anchor_1","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"anchor answer","annotations":[]}]}],"usage":{"input_tokens":5,"output_tokens":3}}}`)
							return
						}
						if connIdx == 1 && turnIdx == 2 {
							for _, ev := range turn2Events {
								conn.readCh <- ev
							}
							return
						}
						respID := fmt.Sprintf("resp_ok_c%d_t%d", connIdx, turnIdx)
						conn.readCh <- []byte(fmt.Sprintf(`{"type":"response.created","response":{"id":%q,"status":"in_progress"}}`, respID))
						conn.readCh <- []byte(`{"type":"response.output_item.done","item":{"id":"msg_ok","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"recovered answer","annotations":[]}]}}`)
						conn.readCh <- []byte(fmt.Sprintf(`{"type":"response.completed","response":{"id":%q,"status":"completed","output":[{"id":"msg_ok","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"recovered answer","annotations":[]}]}],"usage":{"input_tokens":2,"output_tokens":3}}}`, respID))
					}
					return conn
				},
			}
			defer wsTransport.Close()

			account := &Account{
				ID:          6212,
				Name:        "oauth-overload-keepalive",
				Platform:    PlatformOpenAI,
				Type:        AccountTypeOAuth,
				Status:      StatusActive,
				Schedulable: true,
				Concurrency: 4,
				Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-keep"},
				Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
			}
			repo := &openAIWSIngressCapacityShedRepo{stubOpenAIAccountRepo: stubOpenAIAccountRepo{accounts: []Account{*account}}}
			svc := &OpenAIGatewayService{
				accountRepo:      repo,
				rateLimitService: &RateLimitService{accountRepo: repo},
				cfg:              cfg,
				httpUpstream:     &customHTTPUpstreamStub{},
				cache:            &stubGatewayCache{},
				openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
				toolCorrector:    NewCodexToolCorrector(),
				codexWSTransport: wsTransport,
			}

			doReq := func(body string) (*OpenAIForwardResult, error) {
				rec := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(rec)
				SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
				c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader([]byte(body)))
				c.Request.Header.Set("Content-Type", "application/json")
				c.Request.Header.Set("User-Agent", "codex_cli_rs/0.167.0")
				c.Request.Header.Set("thread-id", "thread-keep-1")
				return svc.Forward(c.Request.Context(), c, account, []byte(body))
			}

			turn1Body := `{"model":"gpt-5.4","stream":true,"instructions":"sys","prompt_cache_key":"pck-keep","input":[{"type":"message","role":"user","content":"q1"}]}`
			turn2Body := `{"model":"gpt-5.4","stream":true,"instructions":"sys","prompt_cache_key":"pck-keep","input":[{"type":"message","role":"user","content":"q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"anchor answer"}]},{"type":"message","role":"user","content":"q2"}]}`

			// Turn 1 establishes lastResponseID = resp_anchor_1.
			res1, err1 := doReq(turn1Body)
			require.NoError(t, err1)
			require.NotNil(t, res1)

			// Turn 2 hits transient overload (503).
			_, err2 := doReq(turn2Body)
			require.Error(t, err2)

			// Turn 3 retries Turn 2 on the same account.
			res3, err3 := doReq(turn2Body)
			require.NoError(t, err3)
			require.NotNil(t, res3)

			mu.Lock()
			dialed := len(conns)
			conn1 := conns[0]
			mu.Unlock()

			if expectReusedOnTurn3 {
				require.Equal(t, 1, dialed, "warm socket must stay parked across transient overload")
				conn1.mu.Lock()
				require.Len(t, conn1.writes, 3)
				turn3Wire := string(conn1.writes[2])
				conn1.mu.Unlock()
				require.Equal(t, "resp_anchor_1", gjson.Get(turn3Wire, "previous_response_id").String(), "retry after transient overload must still send mode=delta")
				require.Equal(t, int64(1), gjson.Get(turn3Wire, "input.#").Int())
			} else {
				require.Equal(t, 2, dialed, "dirty/untrusted trailing frame must close socket and dial fresh")
			}
		})
	}

	// Case 1: response.failed(server_is_overloaded) preserves anchor & parks socket.
	runScenario(t, "response_failed_overloaded_parks_socket", [][]byte{
		[]byte(`{"type":"response.failed","response":{"id":"resp_fail","status":"failed","error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded."}}}`),
	}, true)

	// Case 2: bare error(server_is_overloaded) + trailing response.failed drains cleanly & parks socket.
	runScenario(t, "bare_error_with_trailing_response_failed_drains_and_parks", [][]byte{
		[]byte(`{"type":"error","status":503,"error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded."}}`),
		[]byte(`{"type":"response.failed","response":{"id":"resp_fail","status":"failed","error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded."}}}`),
	}, true)

	// Case 3: bare error(server_is_overloaded) followed by unexpected dirty frame closes socket safely.
	runScenario(t, "bare_error_with_dirty_trailing_frame_closes_socket", [][]byte{
		[]byte(`{"type":"error","status":503,"error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded."}}`),
		[]byte(`{"type":"response.output_text.delta","delta":"unexpected stray frame"}`),
	}, false)
}

func TestCodexWSTransport_DeltaPrefixMatchesReplayedReasoningWithAlteredSummary(t *testing.T) {
	turn1Body := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"sys","input":[{"type":"message","role":"user","content":"run tool"}]}`)
	shape1, ok := computeCodexWSTurnShape(turn1Body)
	require.True(t, ok)

	reasoningOut := []byte(`{"id":"rs_1","type":"reasoning","status":"completed","summary":[{"type":"summary_text","text":"initial summary"}],"encrypted_content":"enc_abc"}`)
	funcCallOut := []byte(`{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"shell","arguments":"{\"cmd\":\"ls\"}"}`)
	rsDigest, rsSig, okRS := canonicalCodexWSItemHashFromRaw(reasoningOut)
	require.True(t, okRS)
	fcDigest, fcSig, okFC := canonicalCodexWSItemHashFromRaw(funcCallOut)
	require.True(t, okFC)

	kept := &keptCodexWSSocket{
		lastResponseID: "resp_reason_1",
		fieldsHash:     shape1.fieldsHash,
		inputHashes:    shape1.itemHashes,
		inputSigs:      shape1.itemSigs,
		outputHashes:   []codexWSItemDigest{rsDigest, fcDigest},
		outputSigs:     []string{rsSig, fcSig},
		outputSealed:   []bool{true, false},
	}

	// Subcase A: Client replays reasoning with altered summary text before function_call + function_call_output.
	turn2Altered := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"sys","input":[{"type":"message","role":"user","content":"run tool"},{"type":"reasoning","summary":[{"type":"summary_text","text":"mutated summary"}],"encrypted_content":"enc_abc"},{"type":"function_call","call_id":"call_1","name":"shell","arguments":"{\"cmd\":\"ls\"}"},{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`)
	shape2Altered, ok := computeCodexWSTurnShape(turn2Altered)
	require.True(t, ok)
	deltaMsg, miss, detail := buildCodexWSDeltaMessage(kept, shape2Altered)
	require.Empty(t, miss, "replayed reasoning with altered summary must advance pos and hit delta (detail=%s)", detail)
	require.Equal(t, "resp_reason_1", gjson.GetBytes(deltaMsg, "previous_response_id").String())
	require.Equal(t, int64(1), gjson.GetBytes(deltaMsg, "input.#").Int())
	require.Equal(t, "function_call_output", gjson.GetBytes(deltaMsg, "input.0.type").String())

	// Subcase B: Client omits reasoning item entirely -> must still match function_call and send only function_call_output.
	turn2Omitted := []byte(`{"model":"gpt-5.4","stream":true,"instructions":"sys","input":[{"type":"message","role":"user","content":"run tool"},{"type":"function_call","call_id":"call_1","name":"shell","arguments":"{\"cmd\":\"ls\"}"},{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`)
	shape2Omitted, ok := computeCodexWSTurnShape(turn2Omitted)
	require.True(t, ok)
	deltaMsg2, miss2, detail2 := buildCodexWSDeltaMessage(kept, shape2Omitted)
	require.Empty(t, miss2, "omitted reasoning must still hit delta (detail=%s)", detail2)
	require.Equal(t, "resp_reason_1", gjson.GetBytes(deltaMsg2, "previous_response_id").String())
	require.Equal(t, int64(1), gjson.GetBytes(deltaMsg2, "input.#").Int())
}

type custom7HeaderCapturingWSDialer struct {
	mu          sync.Mutex
	dialHeaders []http.Header
	nextHeaders func(call int) http.Header
	nextConn    func(call int) openAIWSClientConn
	callCount   int
}

func (d *custom7HeaderCapturingWSDialer) Dial(_ context.Context, _ string, headers http.Header, _ string) (openAIWSClientConn, int, http.Header, error) {
	d.mu.Lock()
	d.callCount++
	call := d.callCount
	d.dialHeaders = append(d.dialHeaders, cloneHeader(headers))
	hsFn := d.nextHeaders
	connFn := d.nextConn
	d.mu.Unlock()
	var hs http.Header
	if hsFn != nil {
		hs = hsFn(call)
	}
	var conn openAIWSClientConn
	if connFn != nil {
		conn = connFn(call)
	}
	return conn, http.StatusSwitchingProtocols, hs, nil
}

func TestCodexWSTransport_ReusedSocketDoesNotReplayStaleSetCookie(t *testing.T) {
	gin.SetMode(gin.TestMode)

	targetURL, err := url.Parse("https://chatgpt.com/backend-api/codex/responses")
	require.NoError(t, err)

	runBranch := func(t *testing.T, name string, turn2Events [][]byte, expectErrStatus int) {
		t.Run(name, func(t *testing.T) {
			accountID := int64(7401)
			if expectErrStatus > 0 {
				accountID = 7402
			}
			account := &Account{
				ID:          accountID,
				Name:        "oauth-cookie-noreplay",
				Platform:    PlatformOpenAI,
				Type:        AccountTypeOAuth,
				Status:      StatusActive,
				Schedulable: true,
				Concurrency: 4,
				Credentials: map[string]any{"access_token": "tok-cookie", "chatgpt_account_id": "acct-cookie"},
				Extra:       map[string]any{"openai_oauth_responses_websockets_v2_enabled": true},
			}
			t.Cleanup(func() {
				defaultCodexCookieStore.mu.Lock()
				delete(defaultCodexCookieStore.byAcct, accountID)
				defaultCodexCookieStore.mu.Unlock()
			})

			var mu sync.Mutex
			var conns []*openAIWSReaderLoopCaptureConn
			dialer := &custom7HeaderCapturingWSDialer{
				nextHeaders: func(call int) http.Header {
					h := http.Header{}
					if call == 1 {
						h.Add("Set-Cookie", "__oailb=lb-1; Path=/; Max-Age=60")
						h.Set(openAICodexTurnStateHeader, "ts-sock-1")
					}
					return h
				},
				nextConn: func(call int) openAIWSClientConn {
					conn := newOpenAIWSReaderLoopCaptureConn()
					mu.Lock()
					conns = append(conns, conn)
					mu.Unlock()
					conn.onWrite = func(turnIdx int) {
						if call == 1 && turnIdx == 1 {
							conn.readCh <- []byte(`{"type":"response.created","response":{"id":"resp_ck_1","status":"in_progress"}}`)
							conn.readCh <- []byte(`{"type":"response.output_item.done","item":{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a1","annotations":[]}]}}`)
							conn.readCh <- []byte(`{"type":"response.completed","response":{"id":"resp_ck_1","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a1","annotations":[]}]}],"usage":{"input_tokens":5,"output_tokens":3}}}`)
							return
						}
						if call == 1 && turnIdx == 2 {
							for _, ev := range turn2Events {
								conn.readCh <- ev
							}
							return
						}
						conn.readCh <- []byte(`{"type":"response.created","response":{"id":"resp_ck_3","status":"in_progress"}}`)
						conn.readCh <- []byte(`{"type":"response.completed","response":{"id":"resp_ck_3","status":"completed","output":[],"usage":{"input_tokens":2,"output_tokens":1}}}`)
					}
					return conn
				},
			}

			wsTransport := newOpenAICodexWSTransport(2*time.Second, 2*time.Second, 2*time.Second)
			wsTransport.dialer = dialer
			defer wsTransport.Close()

			cfg := newOpenAIWSV2TestConfig()
			cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled = true
			svc := &OpenAIGatewayService{
				cfg:              cfg,
				httpUpstream:     &httpUpstreamRecorder{},
				cache:            &stubGatewayCache{},
				openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
				toolCorrector:    NewCodexToolCorrector(),
				codexWSTransport: wsTransport,
			}

			makeReq := func(sessionID, body string) *http.Request {
				req, reqErr := http.NewRequestWithContext(context.Background(), http.MethodPost, targetURL.String(), strings.NewReader(body))
				require.NoError(t, reqErr)
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("User-Agent", "codex_cli_rs/0.167.0")
				req.Header.Set("session_id", sessionID)
				return req
			}

			// Turn 1: dials sock-1, records __oailb=lb-1 from handshake, preserves X-Codex-Turn-State.
			turn1Body := `{"model":"gpt-5.4","stream":true,"instructions":"sys","prompt_cache_key":"pck-ck","input":[{"type":"message","role":"user","content":"q1"}]}`
			resp1, err := svc.doOpenAIUpstream(makeReq("sess-ck-1", turn1Body), "", account)
			require.NoError(t, err)
			require.NotNil(t, resp1)
			_, _ = io.ReadAll(resp1.Body)
			_ = resp1.Body.Close()
			require.Empty(t, resp1.Header.Values("Set-Cookie"), "filtered handshake headers must not retain Set-Cookie")
			require.Equal(t, "ts-sock-1", resp1.Header.Get(openAICodexTurnStateHeader), "X-Codex-Turn-State must stay preserved")

			// Concurrent HTTP request updates account cookie to newer __oailb=lb-2.
			concurrentReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, targetURL.String(), nil)
			require.NoError(t, err)
			recordCodexCookiesFromResponse(account, concurrentReq, &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Set-Cookie": []string{"__oailb=lb-2; Path=/; Max-Age=60"}},
			})

			// Turn 2: reuses sock-1 (either normal SSE stream or synthetic error response).
			turn2Body := `{"model":"gpt-5.4","stream":true,"instructions":"sys","prompt_cache_key":"pck-ck","input":[{"type":"message","role":"user","content":"q1"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a1"}]},{"type":"message","role":"user","content":"q2"}]}`
			resp2, err := svc.doOpenAIUpstream(makeReq("sess-ck-1", turn2Body), "", account)
			require.NoError(t, err)
			require.NotNil(t, resp2)
			_, _ = io.ReadAll(resp2.Body)
			_ = resp2.Body.Close()
			if expectErrStatus > 0 {
				require.Equal(t, expectErrStatus, resp2.StatusCode)
			} else {
				require.Equal(t, http.StatusOK, resp2.StatusCode)
			}
			require.Empty(t, resp2.Header.Values("Set-Cookie"), "reused WS turn must never replay stale Set-Cookie")

			// New connection (different session) must send the newer __oailb=lb-2, never overwritten by stale lb-1.
			resp3, err := svc.doOpenAIUpstream(makeReq("sess-ck-2", turn1Body), "", account)
			require.NoError(t, err)
			require.NotNil(t, resp3)
			_, _ = io.ReadAll(resp3.Body)
			_ = resp3.Body.Close()

			dialer.mu.Lock()
			require.Len(t, dialer.dialHeaders, 2)
			secondDialCookie := dialer.dialHeaders[1].Get("Cookie")
			dialer.mu.Unlock()
			mu.Lock()
			require.Len(t, conns, 2)
			conn1 := conns[0]
			mu.Unlock()
			conn1.mu.Lock()
			require.Len(t, conn1.writes, 2, "Turn 2 must have reused sock-1")
			conn1.mu.Unlock()
			require.Contains(t, secondDialCookie, "__oailb=lb-2")
			require.NotContains(t, secondDialCookie, "__oailb=lb-1")
		})
	}

	runBranch(t, "reused_normal_sse_stream", [][]byte{
		[]byte(`{"type":"response.created","response":{"id":"resp_ck_2","status":"in_progress"}}`),
		[]byte(`{"type":"response.completed","response":{"id":"resp_ck_2","status":"completed","output":[],"usage":{"input_tokens":2,"output_tokens":1}}}`),
	}, 0)

	runBranch(t, "reused_synthetic_error_response", [][]byte{
		[]byte(`{"type":"error","status":503,"error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded."}}`),
	}, http.StatusServiceUnavailable)
}

func TestOpenAIWSV2Passthrough_AppliesAndRecordsCodexCookies(t *testing.T) {
	gin.SetMode(gin.TestMode)

	const accountID int64 = 7411
	account := &Account{
		ID:          accountID,
		Name:        "oauth-ws-passthrough-cookie",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-pt-cookie", "chatgpt_account_id": "acct-pt-cookie"},
		Extra: map[string]any{
			"openai_oauth_responses_websockets_v2_enabled": true,
			"openai_oauth_responses_websockets_v2_mode":    OpenAIWSIngressModePassthrough,
		},
	}
	t.Cleanup(func() {
		defaultCodexCookieStore.mu.Lock()
		delete(defaultCodexCookieStore.byAcct, accountID)
		defaultCodexCookieStore.mu.Unlock()
	})

	// Seed an initial account cookie before passthrough dials upstream.
	seedReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, "https://chatgpt.com/backend-api/codex/responses", nil)
	require.NoError(t, err)
	recordCodexCookiesFromResponse(account, seedReq, &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Set-Cookie": []string{"__oailb=seed-pt-1; Path=/; Max-Age=60"}},
	})

	upstream := newStagedPassthroughConn()
	dialer := &custom7HeaderCapturingWSDialer{
		nextHeaders: func(_ int) http.Header {
			return http.Header{
				"Set-Cookie": []string{"__oailb=fresh-pt-2; Path=/; Max-Age=60"},
			}
		},
		nextConn: func(_ int) openAIWSClientConn {
			return upstream
		},
	}

	cfg := passthroughLifecycleConfig()
	cfg.Gateway.OpenAIWS.OAuthEnabled = true
	svc := newPassthroughLifecycleService(cfg, upstream)
	svc.openaiWSPassthroughDialer = dialer

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	server, serverErr := startPassthroughLifecycleServer(t, ctx, svc, account)
	defer server.Close()

	client, _, err := coderws.Dial(ctx, "ws"+strings.TrimPrefix(server.URL, "http"), &coderws.DialOptions{
		HTTPHeader: http.Header{"User-Agent": []string{"codex_cli_rs/0.167.0"}},
	})
	require.NoError(t, err)
	defer func() { _ = client.CloseNow() }()

	require.NoError(t, client.Write(ctx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"hi"}]}`)))
	<-upstream.writes
	upstream.Send(`{"type":"response.completed","response":{"id":"resp_pt_ck_1","model":"gpt-5.4","output":[],"usage":{"input_tokens":3,"output_tokens":1}}}`)
	_, ev, err := client.Read(ctx)
	require.NoError(t, err)
	require.Equal(t, "response.completed", gjson.GetBytes(ev, "type").String())
	_ = client.Close(coderws.StatusNormalClosure, "done")
	select {
	case <-serverErr:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for passthrough handler exit")
	}

	dialer.mu.Lock()
	require.Len(t, dialer.dialHeaders, 1)
	outboundCookie := dialer.dialHeaders[0].Get("Cookie")
	dialer.mu.Unlock()
	require.Contains(t, outboundCookie, "__oailb=seed-pt-1", "passthrough WS dial must carry account cookies")

	// Verify handshake Set-Cookie updated defaultCodexCookieStore for the account.
	probeHeaders := make(http.Header)
	applyCodexCookiesToWSHeaders(account, "wss://chatgpt.com/backend-api/codex/responses", probeHeaders)
	require.Contains(t, probeHeaders.Get("Cookie"), "__oailb=fresh-pt-2")
	require.NotContains(t, probeHeaders.Get("Cookie"), "__oailb=seed-pt-1")
}

func TestNormalizeOpenAIOAuthCodexReasoningReplay_MatchesCodexTransformAndSkipsCompact(t *testing.T) {
	oauthAcct := &Account{ID: 7420, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	body := []byte(`{"type":"response.create","model":"gpt-5.4","store":false,"input":[` +
		`{"type":"message","role":"user","content":"hello"},` +
		`{"type":"reasoning","id":"rs_with_enc","call_id":"call_r1","encrypted_content":"enc_blob_1"},` +
		`{"type":"reasoning","id":"rs_no_enc","summary":null},` +
		`{"type":"item_reference","id":" rs_ref_drop "},` +
		`{"type":"item_reference","id":"ctco_keep"}` +
		`]}`)

	// Non-compact OAuth WS & OAuth HTTP passthrough path.
	normalized, changed, err := normalizeOpenAIResponsesCompatibilityBodyWithOptions(body, oauthAcct, openAIResponsesCompatibilityOptions{})
	require.NoError(t, err)
	require.True(t, changed)
	items := gjson.GetBytes(normalized, "input").Array()
	require.Len(t, items, 4, "item_reference(rs_*) must be removed while both reasoning items and non-rs_ reference stay")

	// Item 1: reasoning with encrypted_content keeps item + encrypted_content, strips id/call_id, backfills summary: [].
	require.Equal(t, "reasoning", items[1].Get("type").String())
	require.False(t, items[1].Get("id").Exists())
	require.False(t, items[1].Get("call_id").Exists())
	require.Equal(t, "enc_blob_1", items[1].Get("encrypted_content").String())
	require.True(t, items[1].Get("summary").IsArray())
	require.Empty(t, items[1].Get("summary").Array())

	// Item 2: reasoning without encrypted_content is KEPT (never dropped like API-key path), strips id, backfills summary: [].
	require.Equal(t, "reasoning", items[2].Get("type").String())
	require.False(t, items[2].Get("id").Exists())
	require.True(t, items[2].Get("summary").IsArray())
	require.Empty(t, items[2].Get("summary").Array())

	// Item 3: non-rs_ item_reference preserved.
	require.Equal(t, "item_reference", items[3].Get("type").String())
	require.Equal(t, "ctco_keep", items[3].Get("id").String())

	// Compare reasoning item output against openai_codex_transform.go (filterCodexInputWithOptions).
	var transformInput []any
	require.NoError(t, json.Unmarshal([]byte(gjson.GetBytes(body, "input").Raw), &transformInput))
	transformed := filterCodexInputWithOptions(transformInput, codexInputFilterOptions{PreserveReferences: true})
	var expectedReasoning []map[string]any
	for _, it := range transformed {
		if m, ok := it.(map[string]any); ok && m["type"] == "reasoning" {
			expectedReasoning = append(expectedReasoning, m)
		}
	}
	require.Len(t, expectedReasoning, 2)
	for i, want := range expectedReasoning {
		var got map[string]any
		require.NoError(t, json.Unmarshal([]byte(items[i+1].Raw), &got))
		require.Equal(t, want, got, "reasoning item %d must match openai_codex_transform.go contract", i)
	}

	// Idempotent on second pass.
	again, changedAgain, err := normalizeOpenAIResponsesCompatibilityBodyWithOptions(normalized, oauthAcct, openAIResponsesCompatibilityOptions{})
	require.NoError(t, err)
	require.False(t, changedAgain)
	require.Equal(t, string(normalized), string(again))

	// Decoded fallback (duplicate JSON object key) follows the same shared item rule.
	dupKeyBody := []byte(`{"type":"response.create","model":"gpt-5.4","store":false,"input":[{"type":"reasoning","id":"rs_dup","id":"rs_dup2","call_id":"call_dup","encrypted_content":"enc_dup"},{"type":"item_reference","id":"rs_dup_ref"}]}`)
	dupOut, dupChanged, err := normalizeOpenAIOAuthCodexReasoningReplay(dupKeyBody)
	require.NoError(t, err)
	require.True(t, dupChanged)
	dupItems := gjson.GetBytes(dupOut, "input").Array()
	require.Len(t, dupItems, 1)
	require.False(t, dupItems[0].Get("id").Exists())
	require.False(t, dupItems[0].Get("call_id").Exists())
	require.Equal(t, "enc_dup", dupItems[0].Get("encrypted_content").String())
	require.True(t, dupItems[0].Get("summary").IsArray())

	// Compact: true must skip OAuth reasoning strip.
	compactOut, _, err := normalizeOpenAIResponsesCompatibilityBodyWithOptions(body, oauthAcct, openAIResponsesCompatibilityOptions{Compact: true})
	require.NoError(t, err)
	require.Equal(t, "rs_with_enc", gjson.GetBytes(compactOut, "input.1.id").String())
	require.Equal(t, " rs_ref_drop ", gjson.GetBytes(compactOut, "input.3.id").String())
}

func TestOpenAIWSIngress_CrossAccountLineageStripRemovesResidualReasoningID(t *testing.T) {
	oauthAcctB := &Account{ID: 7432, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	encA := "enc_owned_by_account_7431_for_custom7"
	digestA := openAIEncryptedContentDigest(encA)
	defaultOpenAIEncryptedContentOwners.record(digestA, 7431, time.Hour)

	rawClientPayload := []byte(fmt.Sprintf(
		`{"type":"response.create","model":"gpt-5.4","store":false,"input":[`+
			`{"type":"message","role":"user","content":"turn1"},`+
			`{"type":"reasoning","id":"rs_1","call_id":"call_r","encrypted_content":%q},`+
			`{"type":"message","role":"user","content":"turn2"}`+
			`]}`,
		encA,
	))

	// Path 1: OAuth ingress normalization strips rs_* at entry, so subsequent
	// cross-account encrypted_content stripping leaves zero rs_* IDs naturally
	// without any second defensive pass.
	normalizedPayload, normChanged, err := normalizeOpenAIResponsesCompatibilityBodyWithOptions(rawClientPayload, oauthAcctB, openAIResponsesCompatibilityOptions{})
	require.NoError(t, err)
	require.True(t, normChanged)

	foreignSet := collectKnownForeignEncryptedContentDigests(normalizedPayload, oauthAcctB.ID)
	require.Contains(t, foreignSet, digestA)

	stripped, strippedCount, err := stripOpenAIInvalidEncryptedContentRaw(normalizedPayload, foreignSet)
	require.NoError(t, err)
	require.Equal(t, 1, strippedCount)
	require.NotContains(t, string(stripped), "rs_1")
	require.NotContains(t, string(stripped), "encrypted_content")
	require.Equal(t, "reasoning", gjson.GetBytes(stripped, "input.1.type").String())
	require.False(t, gjson.GetBytes(stripped, "input.1.id").Exists())
	require.False(t, gjson.GetBytes(stripped, "input.1.call_id").Exists())
	require.True(t, gjson.GetBytes(stripped, "input.1.summary").IsArray())

	// Path 2: replayCollector output normalized at source for OAuth Codex leaves
	// zero rs_* IDs after subsequent cross-account lineage stripping too.
	collector := &openAIWSToolCallReplayCollector{}
	collector.AddEvent("response.completed", []byte(fmt.Sprintf(
		`{"type":"response.completed","response":{"id":"resp_a","output":[`+
			`{"type":"reasoning","id":"rs_1","call_id":"call_r","encrypted_content":%q},`+
			`{"type":"message","id":"msg_a","role":"assistant","content":[{"type":"output_text","text":"ok"}]}`+
			`]}}`,
		encA,
	)))
	sourceItems, sourceChanged := normalizeOpenAIOAuthCodexReasoningReplayItems(collector.AllItems())
	require.True(t, sourceChanged)
	require.Len(t, sourceItems, 2)

	strippedItems, n := stripOpenAIInvalidEncryptedContentFromReplayItems(sourceItems, foreignSet)
	require.Equal(t, 1, n)
	require.Len(t, strippedItems, 2)
	require.NotContains(t, string(strippedItems[0]), "rs_1")
	require.NotContains(t, string(strippedItems[0]), "encrypted_content")
	require.False(t, gjson.GetBytes(strippedItems[0], "id").Exists())
	require.False(t, gjson.GetBytes(strippedItems[0], "call_id").Exists())
	require.True(t, gjson.GetBytes(strippedItems[0], "summary").IsArray())
}

func TestOpenAIWSIngress_BareErrorFrameTerminatesTurnImmediatelyAndMarksBroken(t *testing.T) {
	gin.SetMode(gin.TestMode)

	cfg := newWSFailLoudTestConfig()
	cfg.Gateway.OpenAIWS.OAuthEnabled = true
	// Long read timeout to prove the turn exits immediately on bare error instead of waiting for read timeout.
	cfg.Gateway.OpenAIWS.ReadTimeoutSeconds = 30

	conn1 := newOpenAIWSReaderLoopCaptureConn()
	conn1.onWrite = func(_ int) {
		// Upstream sends ONLY a bare error event and keeps socket open without response.failed.
		conn1.readCh <- []byte(`{"type":"error","error":{"type":"invalid_request_error","code":"invalid_request","message":"bad input item"}}`)
	}
	conn2 := newOpenAIWSReaderLoopCaptureConn()
	conn2.onWrite = func(_ int) {
		conn2.readCh <- []byte(`{"type":"response.completed","response":{"id":"resp_after_bare_err","model":"gpt-5.4","usage":{"input_tokens":5,"output_tokens":2}}}`)
	}

	dialer := &openAIWSQueueDialer{conns: []openAIWSClientConn{conn1, conn2}}
	pool := newOpenAIWSConnPool(cfg)
	pool.setClientDialerForTest(dialer)

	svc := &OpenAIGatewayService{
		cfg:              cfg,
		httpUpstream:     &httpUpstreamRecorder{},
		cache:            &stubGatewayCache{},
		openaiWSResolver: NewOpenAIWSProtocolResolver(cfg),
		toolCorrector:    NewCodexToolCorrector(),
		openaiWSPool:     pool,
	}
	account := &Account{
		ID:          7440,
		Name:        "oauth-bare-error-exit",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-bare-err", "chatgpt_account_id": "acct-bare-err"},
		Extra: map[string]any{
			"openai_oauth_responses_websockets_v2_enabled": true,
			"openai_oauth_responses_websockets_v2_mode":    OpenAIWSIngressModeCtxPool,
		},
	}

	afterTurnCh := make(chan int, 4)
	hooks := &OpenAIWSIngressHooks{
		AfterTurn: func(turn int, _ *OpenAIForwardResult, _ error) {
			afterTurnCh <- turn
		},
	}

	serverErrCh := make(chan error, 1)
	wsServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, acceptErr := coderws.Accept(w, r, nil)
		if acceptErr != nil {
			serverErrCh <- acceptErr
			return
		}
		defer func() { _ = conn.CloseNow() }()
		_, firstMsg, readErr := ReadOpenAIWSClientMessage(r.Context(), conn, 3*time.Second, coderws.StatusPolicyViolation, "missing first")
		if readErr != nil {
			serverErrCh <- readErr
			return
		}
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = r
		serverErrCh <- svc.ProxyResponsesWebSocketFromClient(r.Context(), c, conn, account, "tok-bare-err", firstMsg, hooks)
	}))
	defer wsServer.Close()

	dialCtx, cancelDial := context.WithTimeout(context.Background(), 3*time.Second)
	clientConn, _, err := coderws.Dial(dialCtx, "ws"+strings.TrimPrefix(wsServer.URL, "http"), &coderws.DialOptions{
		HTTPHeader: http.Header{"User-Agent": []string{"codex_cli_rs/0.167.0"}},
	})
	cancelDial()
	require.NoError(t, err)
	defer func() { _ = clientConn.CloseNow() }()

	// Turn 1: triggers bare error frame without response.failed.
	writeCtx1, cancelWrite1 := context.WithTimeout(context.Background(), 3*time.Second)
	require.NoError(t, clientConn.Write(writeCtx1, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"bad"}]}`)))
	cancelWrite1()

	readCtx1, cancelRead1 := context.WithTimeout(context.Background(), 3*time.Second)
	_, errFrame, err := clientConn.Read(readCtx1)
	cancelRead1()
	require.NoError(t, err)
	require.Equal(t, "error", gjson.GetBytes(errFrame, "type").String())
	require.Equal(t, "invalid_request_error", gjson.GetBytes(errFrame, "error.type").String())

	// Turn 1 must finish and fire AfterTurn immediately (well under 30s read timeout) and close conn1.
	select {
	case finishedTurn := <-afterTurnCh:
		require.Equal(t, 1, finishedTurn)
	case <-time.After(2 * time.Second):
		t.Fatal("bare error frame hung turn instead of releasing slots immediately")
	}
	select {
	case <-conn1.closeCh:
	case <-time.After(2 * time.Second):
		t.Fatal("non-previous_response_not_found bare error must MarkBroken and close upstream socket")
	}

	// Turn 2 on the same client WS must dial a fresh healthy socket conn2 and complete cleanly.
	writeCtx2, cancelWrite2 := context.WithTimeout(context.Background(), 3*time.Second)
	require.NoError(t, clientConn.Write(writeCtx2, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":"good"}]}`)))
	cancelWrite2()

	readCtx2, cancelRead2 := context.WithTimeout(context.Background(), 3*time.Second)
	_, okFrame, err := clientConn.Read(readCtx2)
	cancelRead2()
	require.NoError(t, err)
	require.Equal(t, "response.completed", gjson.GetBytes(okFrame, "type").String())
	require.Equal(t, "resp_after_bare_err", gjson.GetBytes(okFrame, "response.id").String())
	require.Equal(t, 2, dialer.DialCount(), "Turn 2 after broken bare-error socket must dial fresh upstream socket")

	_ = clientConn.Close(coderws.StatusNormalClosure, "done")
	select {
	case <-serverErrCh:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for ingress handler exit")
	}
}
