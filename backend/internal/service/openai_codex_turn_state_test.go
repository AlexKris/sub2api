package service

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/util/responseheaders"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func newTurnStateTestContext(t *testing.T, apiKeyID int64, sessionID string) (*gin.Context, *httptest.ResponseRecorder) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	if sessionID != "" {
		c.Request.Header.Set("session_id", sessionID)
	}
	if apiKeyID > 0 {
		c.Set("api_key", &APIKey{ID: apiKeyID})
	}
	return c, rec
}

func TestOpenAICodexTurnStateSeed(t *testing.T) {
	c, _ := newTurnStateTestContext(t, 7, "sess-1")
	require.Equal(t, "7\x00sess-1", openAICodexTurnStateSeed(c))

	// 连字符形式优先（Codex CLI 标准头）
	c.Request.Header.Set("session-id", "sess-hyphen")
	require.Equal(t, "7\x00sess-hyphen", openAICodexTurnStateSeed(c))

	// 无会话标识 → 不跟踪
	cNoSession, _ := newTurnStateTestContext(t, 7, "")
	require.Empty(t, openAICodexTurnStateSeed(cNoSession))

	require.Empty(t, openAICodexTurnStateSeed(nil))
}

func TestRelayOpenAICodexTurnState_SetsHeaderAndRecordsProvenance(t *testing.T) {
	svc := &OpenAIGatewayService{}
	account := &Account{ID: 42}
	c, _ := newTurnStateTestContext(t, 7, "sess-relay")

	upstream := http.Header{}
	upstream.Set("x-codex-turn-state", "blob-A")
	svc.relayOpenAICodexTurnState(c, account, upstream)

	require.Equal(t, "blob-A", c.Writer.Header().Get("X-Codex-Turn-State"))

	raw, ok := svc.openaiCodexTurnStateOrigins.Load("7\x00sess-relay")
	require.True(t, ok)
	origin, ok := raw.(openAICodexTurnStateOrigin)
	require.True(t, ok)
	require.Equal(t, int64(42), origin.accountID)
	require.True(t, origin.expiresAt.After(time.Now()))
}

func TestRelayOpenAICodexTurnState_ClearsStaleValueWhenUpstreamAbsent(t *testing.T) {
	svc := &OpenAIGatewayService{}
	c, _ := newTurnStateTestContext(t, 7, "sess-stale")
	// 模拟上一 failover attempt 残留的值
	c.Writer.Header().Set("X-Codex-Turn-State", "blob-old")

	svc.relayOpenAICodexTurnState(c, &Account{ID: 43}, http.Header{})

	require.Empty(t, c.Writer.Header().Get("X-Codex-Turn-State"))
	_, ok := svc.openaiCodexTurnStateOrigins.Load("7\x00sess-stale")
	require.False(t, ok)
}

func TestStageOpenAICodexTurnState_StagedHeaders(t *testing.T) {
	svc := &OpenAIGatewayService{}
	c, _ := newTurnStateTestContext(t, 9, "sess-staged")

	// nil 集合 + 上游有值 → 创建集合并写入，但此刻还不记录溯源
	var staged http.Header
	upstream := http.Header{}
	upstream.Set("x-codex-turn-state", "blob-B")
	stageOpenAICodexTurnState(&staged, upstream)
	require.NotNil(t, staged)
	require.Equal(t, "blob-B", staged.Get("X-Codex-Turn-State"))
	_, noted := svc.openaiCodexTurnStateOrigins.Load("9\x00sess-staged")
	require.False(t, noted, "暂存阶段不得记录溯源：该 attempt 仍可能 failover 丢弃")

	// 真正提交时才记录
	svc.noteStagedOpenAICodexTurnStateCommitted(c, &Account{ID: 44}, staged)
	raw, ok := svc.openaiCodexTurnStateOrigins.Load("9\x00sess-staged")
	require.True(t, ok)
	origin, ok := raw.(openAICodexTurnStateOrigin)
	require.True(t, ok)
	require.Equal(t, int64(44), origin.accountID)

	// 上游无值 → 清除已暂存的值；nil 集合保持 nil
	stageOpenAICodexTurnState(&staged, http.Header{})
	require.Empty(t, staged.Get("X-Codex-Turn-State"))
	var nilStaged http.Header
	stageOpenAICodexTurnState(&nilStaged, http.Header{})
	require.Nil(t, nilStaged)
}

// 首输出超时导致 attempt 被丢弃时，溯源不得被该 attempt 污染——否则后续
// 请求会把客户端持有的合法 blob 误判成跨账号回带而剥离。
func TestStagedTurnState_AbandonedAttemptDoesNotPoisonProvenance(t *testing.T) {
	svc := &OpenAIGatewayService{}
	c, _ := newTurnStateTestContext(t, 11, "sess-abandoned")

	// 账号 A 的 attempt 暂存了 blob，但从未提交（首输出超时 → failover）
	var staged http.Header
	upstreamA := http.Header{}
	upstreamA.Set("x-codex-turn-state", "blob-A")
	stageOpenAICodexTurnState(&staged, upstreamA)

	// 账号 B 接手并真正提交
	svc.relayOpenAICodexTurnState(c, &Account{ID: 52}, upstreamA)

	// 客户端回带的 blob 来自 B，出站到 B 时不得被剥离
	h := http.Header{}
	h.Set("x-codex-turn-state", "blob-A")
	svc.guardOpenAICodexTurnStateEcho(c, &Account{ID: 52}, h)
	require.Equal(t, "blob-A", h.Get("x-codex-turn-state"))

	raw, ok := svc.openaiCodexTurnStateOrigins.Load("11\x00sess-abandoned")
	require.True(t, ok)
	origin, ok := raw.(openAICodexTurnStateOrigin)
	require.True(t, ok)
	require.Equal(t, int64(52), origin.accountID)
}

func TestNoteStagedOpenAICodexTurnStateCommitted_NoopWithoutState(t *testing.T) {
	svc := &OpenAIGatewayService{}
	c, _ := newTurnStateTestContext(t, 12, "sess-nostate")

	svc.noteStagedOpenAICodexTurnStateCommitted(c, &Account{ID: 60}, nil)
	svc.noteStagedOpenAICodexTurnStateCommitted(c, &Account{ID: 60}, http.Header{"X-Request-Id": []string{"rid"}})

	_, ok := svc.openaiCodexTurnStateOrigins.Load("12\x00sess-nostate")
	require.False(t, ok)
}

func TestGuardOpenAICodexTurnStateEcho(t *testing.T) {
	newOutbound := func(state string) http.Header {
		h := http.Header{}
		if state != "" {
			h.Set("x-codex-turn-state", state)
		}
		return h
	}

	t.Run("same_account_keeps_echo", func(t *testing.T) {
		svc := &OpenAIGatewayService{}
		c, _ := newTurnStateTestContext(t, 7, "sess-g1")
		upstream := http.Header{}
		upstream.Set("x-codex-turn-state", "blob-A")
		svc.relayOpenAICodexTurnState(c, &Account{ID: 42}, upstream)

		h := newOutbound("blob-A")
		svc.guardOpenAICodexTurnStateEcho(c, &Account{ID: 42}, h)
		require.Equal(t, "blob-A", h.Get("x-codex-turn-state"))
	})

	t.Run("foreign_account_strips_echo", func(t *testing.T) {
		svc := &OpenAIGatewayService{}
		c, _ := newTurnStateTestContext(t, 7, "sess-g2")
		upstream := http.Header{}
		upstream.Set("x-codex-turn-state", "blob-A")
		svc.relayOpenAICodexTurnState(c, &Account{ID: 42}, upstream)

		// failover 换到账号 43：blob 由 42 铸造，必须剥离
		h := newOutbound("blob-A")
		svc.guardOpenAICodexTurnStateEcho(c, &Account{ID: 43}, h)
		require.Empty(t, h.Get("x-codex-turn-state"))
	})

	t.Run("no_provenance_passthrough", func(t *testing.T) {
		svc := &OpenAIGatewayService{}
		c, _ := newTurnStateTestContext(t, 7, "sess-g3")
		h := newOutbound("blob-unknown")
		svc.guardOpenAICodexTurnStateEcho(c, &Account{ID: 43}, h)
		require.Equal(t, "blob-unknown", h.Get("x-codex-turn-state"))
	})

	t.Run("expired_provenance_passthrough_and_pruned", func(t *testing.T) {
		svc := &OpenAIGatewayService{}
		c, _ := newTurnStateTestContext(t, 7, "sess-g4")
		svc.openaiCodexTurnStateOrigins.Store("7\x00sess-g4", openAICodexTurnStateOrigin{
			accountID: 42,
			expiresAt: time.Now().Add(-time.Minute),
		})
		h := newOutbound("blob-A")
		svc.guardOpenAICodexTurnStateEcho(c, &Account{ID: 43}, h)
		require.Equal(t, "blob-A", h.Get("x-codex-turn-state"))
		_, ok := svc.openaiCodexTurnStateOrigins.Load("7\x00sess-g4")
		require.False(t, ok)
	})

	t.Run("no_session_seed_noop", func(t *testing.T) {
		svc := &OpenAIGatewayService{}
		c, _ := newTurnStateTestContext(t, 7, "")
		h := newOutbound("blob-A")
		svc.guardOpenAICodexTurnStateEcho(c, &Account{ID: 43}, h)
		require.Equal(t, "blob-A", h.Get("x-codex-turn-state"))
	})

	t.Run("no_echo_noop", func(t *testing.T) {
		svc := &OpenAIGatewayService{}
		c, _ := newTurnStateTestContext(t, 7, "sess-g5")
		h := newOutbound("")
		svc.guardOpenAICodexTurnStateEcho(c, &Account{ID: 43}, h)
		require.Empty(t, h.Get("x-codex-turn-state"))
	})
}

func TestSweepOpenAICodexTurnStateOrigins_PrunesExpiredEntries(t *testing.T) {
	svc := &OpenAIGatewayService{}
	svc.openaiCodexTurnStateOrigins.Store("expired", openAICodexTurnStateOrigin{
		accountID: 1,
		expiresAt: time.Now().Add(-time.Minute),
	})
	svc.openaiCodexTurnStateOrigins.Store("alive", openAICodexTurnStateOrigin{
		accountID: 2,
		expiresAt: time.Now().Add(time.Hour),
	})

	// 计数器推进到触发清扫的边界
	svc.openaiCodexTurnStateWrites.Store(255)
	svc.sweepOpenAICodexTurnStateOrigins()

	_, expiredOK := svc.openaiCodexTurnStateOrigins.Load("expired")
	require.False(t, expiredOK)
	_, aliveOK := svc.openaiCodexTurnStateOrigins.Load("alive")
	require.True(t, aliveOK)
}

func TestWriteOpenAIPassthroughResponseHeaders_RelaysAndClearsTurnState(t *testing.T) {
	// filter=nil 走 content-type 兜底分支；turn-state 强制放行不依赖 filter。
	dst := http.Header{}
	src := http.Header{}
	src.Set("X-Codex-Turn-State", "blob-P")
	writeOpenAIPassthroughResponseHeaders(dst, src, nil)
	require.Equal(t, "blob-P", dst.Get("X-Codex-Turn-State"))

	// 上游缺失时清除残留（failover 换号防串扰）
	writeOpenAIPassthroughResponseHeaders(dst, http.Header{"Content-Type": []string{"application/json"}}, nil)
	require.Empty(t, dst.Get("X-Codex-Turn-State"))
}

func TestWriteOpenAIPassthroughResponseHeaders_RelaysReasoningIncluded(t *testing.T) {
	dst := http.Header{}
	src := http.Header{}
	src.Set("X-Reasoning-Included", "1")

	writeOpenAIPassthroughResponseHeaders(
		dst,
		src,
		responseheaders.CompileHeaderFilter(config.ResponseHeaderConfig{}),
	)
	require.Equal(t, "1", dst.Get("X-Reasoning-Included"))
}

func TestEnsureOpenAIRemoteCompactionV2BetaFeature(t *testing.T) {
	t.Run("absent_sets_feature", func(t *testing.T) {
		h := http.Header{}
		ensureOpenAIRemoteCompactionV2BetaFeature(h)
		require.Equal(t, "remote_compaction_v2", h.Get("x-codex-beta-features"))
	})

	t.Run("present_unchanged", func(t *testing.T) {
		h := http.Header{}
		h.Set("x-codex-beta-features", "responses_websockets_v2, remote_compaction_v2")
		ensureOpenAIRemoteCompactionV2BetaFeature(h)
		require.Equal(t, "responses_websockets_v2, remote_compaction_v2", h.Get("x-codex-beta-features"))
	})

	t.Run("other_tokens_merged", func(t *testing.T) {
		h := http.Header{}
		h.Set("x-codex-beta-features", "responses_websockets_v2")
		ensureOpenAIRemoteCompactionV2BetaFeature(h)
		require.Equal(t, "responses_websockets_v2,remote_compaction_v2", h.Get("x-codex-beta-features"))
	})

	t.Run("multi_line_values_merged_single_line", func(t *testing.T) {
		h := http.Header{}
		h.Add("x-codex-beta-features", "feature_a")
		h.Add("x-codex-beta-features", "feature_b")
		ensureOpenAIRemoteCompactionV2BetaFeature(h)
		require.Equal(t, []string{"feature_a,feature_b,remote_compaction_v2"}, h.Values("x-codex-beta-features"))
	})
}

// 对齐真实 Codex：该头是会话级常量，挂在 OAuth 的每个请求上，而不是只在
// 压缩回合出现（codex-rs build_model_client_beta_features_header）。
func TestApplyOpenAICodexBetaFeatures(t *testing.T) {
	oauthAccount := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	apiKeyAccount := &Account{ID: 2, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}

	t.Run("oauth_plain_request_gets_default_codex_shape", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-beta")
		h := http.Header{}
		applyOpenAICodexBetaFeatures(c, oauthAccount, h)
		require.Equal(t, "remote_compaction_v2", h.Get("x-codex-beta-features"),
			"OAuth 的普通请求也必须带会话级 beta 头")
	})

	t.Run("client_declared_header_preserved", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-beta")
		h := http.Header{}
		h.Set("x-codex-beta-features", "some_other_feature")
		applyOpenAICodexBetaFeatures(c, oauthAccount, h)
		require.Equal(t, "some_other_feature", h.Get("x-codex-beta-features"),
			"客户端显式声明的能力集不得被网关改写（非空即视为用户已关闭 v2）")
	})

	t.Run("native_v2_forces_feature_even_when_client_trimmed_it", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-beta")
		MarkOpenAINativeCompactionV2(c)
		h := http.Header{}
		h.Set("x-codex-beta-features", "some_other_feature")
		applyOpenAICodexBetaFeatures(c, oauthAccount, h)
		require.Contains(t, h.Get("x-codex-beta-features"), "remote_compaction_v2",
			"body 带 compaction_trigger 是实锤，必须确保 v2 在列")
		require.Contains(t, h.Get("x-codex-beta-features"), "some_other_feature")
	})

	t.Run("native_v2_applies_to_non_oauth_too", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-beta")
		MarkOpenAINativeCompactionV2(c)
		h := http.Header{}
		applyOpenAICodexBetaFeatures(c, apiKeyAccount, h)
		require.Equal(t, "remote_compaction_v2", h.Get("x-codex-beta-features"))
	})

	t.Run("non_oauth_plain_request_untouched", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-beta")
		h := http.Header{}
		applyOpenAICodexBetaFeatures(c, apiKeyAccount, h)
		require.Empty(t, h.Get("x-codex-beta-features"),
			"非 Codex 后端不做会话级注入")
	})

	t.Run("nil_account_plain_request_untouched", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-beta")
		h := http.Header{}
		applyOpenAICodexBetaFeatures(c, nil, h)
		require.Empty(t, h.Get("x-codex-beta-features"))
	})
}

// WS 握手与 HTTP 出站必须给出同一份会话级 beta 头：真实 Codex 的
// build_websocket_headers 复用 build_responses_headers（client.rs），
// 两侧不一致还会让预热连接与实际请求落进不同的连接池兼容分桶。
func TestBuildOpenAIWSHeaders_CarriesSessionBetaFeatures(t *testing.T) {
	gin.SetMode(gin.TestMode)
	svc := &OpenAIGatewayService{}
	decision := OpenAIWSProtocolDecision{Transport: OpenAIUpstreamTransportResponsesWebsocketV2}

	build := func(t *testing.T, account *Account, clientBeta string) http.Header {
		t.Helper()
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = httptest.NewRequest(http.MethodGet, "/v1/responses", nil)
		if clientBeta != "" {
			c.Request.Header.Set("x-codex-beta-features", clientBeta)
		}
		headers, _, err := svc.buildOpenAIWSHeaders(
			context.Background(), c, account, "test-token", decision,
			true, "", "", "", "gpt-5.6-codex", "",
		)
		require.NoError(t, err)
		return headers
	}

	oauthAccount := &Account{
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Credentials: map[string]any{"chatgpt_account_id": "test-account"},
	}

	headers := build(t, oauthAccount, "")
	require.Equal(t, "remote_compaction_v2", headers.Get("x-codex-beta-features"),
		"WS 握手也必须带会话级 beta 头")

	declared := build(t, oauthAccount, "some_other_feature")
	require.Equal(t, []string{"some_other_feature"}, declared.Values("x-codex-beta-features"),
		"客户端已声明时原样保留")

	apiKeyHeaders := build(t, &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey}, "")
	require.Empty(t, apiKeyHeaders.Get("x-codex-beta-features"),
		"非 Codex 后端不注入")
}

func TestCodexTurnStateCache_AutoInjectCrossAccountAndTurnIsolation(t *testing.T) {
	svc := &OpenAIGatewayService{}
	acctA := &Account{ID: 101, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	acctB := &Account{ID: 102, Platform: PlatformOpenAI, Type: AccountTypeOAuth}

	t.Run("missing_client_header_auto_injected_for_same_account_thread_turn", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-1")
		c.Request.Header.Set(openAIWSTurnMetadataHeader, `{"thread_id":"thr-1","turn_id":"turn-1"}`)

		// Capture response turn-state from Account A
		upstreamResp := http.Header{}
		upstreamResp.Set("x-codex-turn-state", "blob-A-t1")
		svc.relayOpenAICodexTurnState(c, acctA, upstreamResp)

		// Next request in same turn omits X-Codex-Turn-State -> auto-injected for HTTP + HTTP->WS metadata
		c2, _ := newTurnStateTestContext(t, 7, "sess-1")
		c2.Request.Header.Set(openAIWSTurnMetadataHeader, `{"thread_id":"thr-1","turn_id":"turn-1"}`)
		outHeader := http.Header{}
		state, source := svc.resolveOpenAICodexTurnStateForAccount(c2, acctA, outHeader, nil)
		require.Equal(t, "blob-A-t1", state)
		require.Equal(t, "cache_injected", source)
		require.Equal(t, "blob-A-t1", outHeader.Get("X-Codex-Turn-State"))

		// Verify HTTP->WS attachCodexWSHeaderClientMetadata carries it into client_metadata
		wsBody := attachCodexWSHeaderClientMetadata([]byte(`{"model":"gpt-5.4","input":[]}`), outHeader)
		require.Equal(t, "blob-A-t1", gjson.GetBytes(wsBody, "client_metadata.x-codex-turn-state").String())
	})

	t.Run("thread_id_falls_back_to_raw_session_id_but_requires_turn_id", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "raw-sess-fallback")
		c.Request.Header.Set(openAIWSTurnMetadataHeader, `{"turn_id":"turn-fallback"}`)

		svc.recordOpenAICodexTurnState(c, acctA, "blob-A-fallback", nil)

		c2, _ := newTurnStateTestContext(t, 7, "raw-sess-fallback")
		c2.Request.Header.Set(openAIWSTurnMetadataHeader, `{"turn_id":"turn-fallback"}`)
		outHeader := http.Header{}
		state, source := svc.resolveOpenAICodexTurnStateForAccount(c2, acctA, outHeader, nil)
		require.Equal(t, "blob-A-fallback", state)
		require.Equal(t, "cache_injected", source)

		// Without turn_id, byTurn must not read or write cached state
		cNoTurn, _ := newTurnStateTestContext(t, 7, "raw-sess-noturn")
		svc.recordOpenAICodexTurnState(cNoTurn, acctA, "blob-no-turn", nil)
		outNoTurn := http.Header{}
		stateNoTurn, sourceNoTurn := svc.resolveOpenAICodexTurnStateForAccount(cNoTurn, acctA, outNoTurn, nil)
		require.Empty(t, stateNoTurn)
		require.Equal(t, "none", sourceNoTurn)
		require.Empty(t, outNoTurn.Get("X-Codex-Turn-State"))
	})

	t.Run("cross_account_failover_strips_A_and_return_to_A_restores_A_cache", func(t *testing.T) {
		cA, _ := newTurnStateTestContext(t, 7, "sess-failover")
		cA.Request.Header.Set(openAIWSTurnMetadataHeader, `{"thread_id":"thr-fo","turn_id":"turn-fo"}`)
		svc.recordOpenAICodexTurnState(cA, acctA, "blob-from-A", nil)

		// Failover to Account B while client echoes A's header -> stripped, never sent to B
		outB := http.Header{}
		outB.Set("X-Codex-Turn-State", "blob-from-A")
		stateB, sourceB := svc.resolveOpenAICodexTurnStateForAccount(cA, acctB, outB, nil)
		require.Empty(t, stateB)
		require.Equal(t, "stripped_foreign", sourceB)
		require.Empty(t, outB.Get("X-Codex-Turn-State"))

		// B mints its own turn-state
		svc.recordOpenAICodexTurnState(cA, acctB, "blob-from-B", nil)

		// Request returns to Account A carrying B's header -> B's header stripped and A's cached state injected
		outReturnA := http.Header{}
		outReturnA.Set("X-Codex-Turn-State", "blob-from-B")
		stateA, sourceA := svc.resolveOpenAICodexTurnStateForAccount(cA, acctA, outReturnA, nil)
		require.Equal(t, "blob-from-A", stateA)
		require.Equal(t, "cache_injected", sourceA)
		require.Equal(t, "blob-from-A", outReturnA.Get("X-Codex-Turn-State"))
	})

	t.Run("different_turn_id_does_not_reuse_previous_turn_state", func(t *testing.T) {
		c1, _ := newTurnStateTestContext(t, 7, "sess-turns")
		c1.Request.Header.Set(openAIWSTurnMetadataHeader, `{"thread_id":"thr-turns","turn_id":"turn-1"}`)
		svc.recordOpenAICodexTurnState(c1, acctA, "blob-turn-1", nil)

		c2, _ := newTurnStateTestContext(t, 7, "sess-turns")
		c2.Request.Header.Set(openAIWSTurnMetadataHeader, `{"thread_id":"thr-turns","turn_id":"turn-2"}`)
		out := http.Header{}
		state, source := svc.resolveOpenAICodexTurnStateForAccount(c2, acctA, out, nil)
		require.Empty(t, state)
		require.Equal(t, "none", source)
		require.Empty(t, out.Get("X-Codex-Turn-State"))
	})

	t.Run("ws_body_client_metadata_overrides_handshake_turn_id", func(t *testing.T) {
		c, _ := newTurnStateTestContext(t, 7, "sess-ws-body")
		c.Request.Header.Set(openAIWSTurnMetadataHeader, `{"thread_id":"thr-ws","turn_id":"turn-1"}`)
		turn2Body := []byte(`{"type":"response.create","client_metadata":{"x-codex-turn-metadata":"{\"thread_id\":\"thr-ws\",\"turn_id\":\"turn-2\"}"}}`)

		svc.recordOpenAICodexTurnState(c, acctA, "blob-ws-turn-2", turn2Body)

		state, source := svc.resolveOpenAICodexTurnStateForAccount(c, acctA, nil, turn2Body)
		require.Equal(t, "blob-ws-turn-2", state)
		require.Equal(t, "cache_injected", source)
	})
}

func TestLookupOwnedSessionTurnState_StrictOwnershipIsolation(t *testing.T) {
	store := NewOpenAIWSStateStore(nil)
	svc := &OpenAIGatewayService{openaiWSStateStore: store}
	acctA := &Account{ID: 201, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	acctB := &Account{ID: 202, Platform: PlatformOpenAI, Type: AccountTypeOAuth}

	// Residue in stateStore without positive byState ownership (e.g. after process restart or shared Redis)
	store.BindSessionTurnState(1, "sess-orphan", "orphan-state-blob", time.Hour)
	got, ok := svc.lookupOwnedSessionTurnState(1, "sess-orphan", acctA)
	require.False(t, ok, "unknown owner stateStore entry must never be injected")
	require.Empty(t, got)

	// Owned by Account A -> allowed for Account A, strictly denied for Account B
	c, _ := newTurnStateTestContext(t, 7, "sess-owned")
	svc.recordOpenAICodexTurnState(c, acctA, "owned-by-A-blob", nil)
	store.BindSessionTurnState(1, "sess-owned", "owned-by-A-blob", time.Hour)

	gotA, okA := svc.lookupOwnedSessionTurnState(1, "sess-owned", acctA)
	require.True(t, okA)
	require.Equal(t, "owned-by-A-blob", gotA)

	gotB, okB := svc.lookupOwnedSessionTurnState(1, "sess-owned", acctB)
	require.False(t, okB, "Account A's stateStore entry must never be injected for Account B")
	require.Empty(t, gotB)
}

func TestExtractOpenAICodexTurnStateFromMetadataEvent(t *testing.T) {
	require.Equal(t, "meta-blob-1", extractOpenAICodexTurnStateFromMetadataEvent(
		[]byte(`{"type":"codex.response.metadata","headers":{"x-codex-turn-state":"meta-blob-1"}}`),
	))
	require.Equal(t, "meta-blob-2", extractOpenAICodexTurnStateFromMetadataEvent(
		[]byte(`{"type":"codex.response.metadata","headers":{"X-Codex-Turn-State":["meta-blob-2"]}}`),
	))
	require.Empty(t, extractOpenAICodexTurnStateFromMetadataEvent(
		[]byte(`{"type":"response.created","headers":{"x-codex-turn-state":"ignored"}}`),
	))
}

func TestCodexTurnStateCache_TTLAndConcurrentRaceSafety(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	var mu sync.Mutex
	cache := newOpenAICodexTurnStateCache()
	cache.nowFunc = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}

	cache.record(1, "thr", "t1", "state-1")
	got, ok := cache.lookupTurn(1, "thr", "t1")
	require.True(t, ok)
	require.Equal(t, "state-1", got)

	mu.Lock()
	now = now.Add(codexTurnStateCacheTTL + time.Minute)
	mu.Unlock()

	_, ok = cache.lookupTurn(1, "thr", "t1")
	require.False(t, ok, "expired turn-state must not be returned")
	_, ok = cache.ownerOf("state-1")
	require.False(t, ok, "expired owner entry must not be returned")

	// Concurrent stress for -race detector
	liveCache := newOpenAICodexTurnStateCache()
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 64 {
				acctID := int64(id%3 + 1)
				turnID := fmt.Sprintf("turn-%d-%d", id, i)
				blob := fmt.Sprintf("blob-%d-%d", id, i)
				liveCache.record(acctID, "thr-race", turnID, blob)
				_, _ = liveCache.ownerOf(blob)
				_, _ = liveCache.lookupTurn(acctID, "thr-race", turnID)
			}
		}(g)
	}
	wg.Wait()
}

func TestSyncOpenAICodexTurnStateClientMetadata(t *testing.T) {
	svc := &OpenAIGatewayService{}
	acctA := &Account{ID: 101, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	acctB := &Account{ID: 202, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	acctAPIKey := &Account{ID: 303, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}

	c, _ := newTurnStateTestContext(t, 11, "sess-ws-cm")
	c.Request.Header.Set("X-Codex-Turn-Metadata", `{"thread_id":"thr-cm","turn_id":"turn-cm-1"}`)

	// Record A's turn-state for (acctA, thr-cm, turn-cm-1).
	svc.recordOpenAICodexTurnState(c, acctA, "blob-cm-A", nil)

	// 1. WS frame carrying A's blob in client_metadata moving to B -> must strip foreign blob.
	payloadWithA := []byte(`{"type":"response.create","model":"gpt-5.4","client_metadata":{"x-codex-turn-state":"blob-cm-A","x-codex-turn-metadata":"{\"thread_id\":\"thr-cm\",\"turn_id\":\"turn-cm-1\"}"}}`)
	outB, stateB, srcB := svc.syncOpenAICodexTurnStateClientMetadata(c, acctB, payloadWithA, true)
	require.Equal(t, "stripped_foreign", srcB)
	require.Empty(t, stateB)
	require.False(t, gjson.GetBytes(outB, "client_metadata.x-codex-turn-state").Exists())
	require.NotEmpty(t, gjson.GetBytes(outB, "client_metadata.x-codex-turn-metadata").String())

	// 2. WS frame on same turn omitting x-codex-turn-state on A -> auto-injects A's cached blob.
	payloadNoState := []byte(`{"type":"response.create","model":"gpt-5.4","client_metadata":{"x-codex-turn-metadata":"{\"thread_id\":\"thr-cm\",\"turn_id\":\"turn-cm-1\"}"}}`)
	outA, stateA, srcA := svc.syncOpenAICodexTurnStateClientMetadata(c, acctA, payloadNoState, true)
	require.Equal(t, "cache_injected", srcA)
	require.Equal(t, "blob-cm-A", stateA)
	require.Equal(t, "blob-cm-A", gjson.GetBytes(outA, "client_metadata.x-codex-turn-state").String())

	// 3. Returning to A carrying B's blob in client_metadata -> replaces with A's cached blob.
	svc.recordOpenAICodexTurnState(c, acctB, "blob-cm-B", nil)
	payloadWithB := []byte(`{"type":"response.create","model":"gpt-5.4","client_metadata":{"x-codex-turn-state":"blob-cm-B","x-codex-turn-metadata":"{\"thread_id\":\"thr-cm\",\"turn_id\":\"turn-cm-1\"}"}}`)
	outReturnA, stateReturnA, srcReturnA := svc.syncOpenAICodexTurnStateClientMetadata(c, acctA, payloadWithB, true)
	require.Equal(t, "cache_injected", srcReturnA)
	require.Equal(t, "blob-cm-A", stateReturnA)
	require.Equal(t, "blob-cm-A", gjson.GetBytes(outReturnA, "client_metadata.x-codex-turn-state").String())

	// 4. HTTP mode (injectIfMissing=false) never injects when absent, but still strips foreign blobs.
	outHTTPNoInject, _, srcHTTPNoInject := svc.syncOpenAICodexTurnStateClientMetadata(c, acctA, payloadNoState, false)
	require.Equal(t, "none", srcHTTPNoInject)
	require.Equal(t, payloadNoState, outHTTPNoInject)
	outHTTPStrip, _, srcHTTPStrip := svc.syncOpenAICodexTurnStateClientMetadata(c, acctB, payloadWithA, false)
	require.Equal(t, "cache_injected", srcHTTPStrip)
	require.Equal(t, "blob-cm-B", gjson.GetBytes(outHTTPStrip, "client_metadata.x-codex-turn-state").String())

	// 5. Unknown-owner client blob on a fresh session is preserved untouched; non-Codex account untouched.
	cFresh, _ := newTurnStateTestContext(t, 12, "sess-unknown")
	payloadUnknown := []byte(`{"type":"response.create","client_metadata":{"x-codex-turn-state":"blob-unknown"}}`)
	outUnk, stateUnk, srcUnk := svc.syncOpenAICodexTurnStateClientMetadata(cFresh, acctA, payloadUnknown, true)
	require.Equal(t, "client", srcUnk)
	require.Equal(t, "blob-unknown", stateUnk)
	require.Equal(t, payloadUnknown, outUnk)

	outKey, _, srcKey := svc.syncOpenAICodexTurnStateClientMetadata(c, acctAPIKey, payloadWithA, true)
	require.Equal(t, "none", srcKey)
	require.Equal(t, payloadWithA, outKey)

	// 6. attachCodexWSHeaderClientMetadata overwrites stale client_metadata.x-codex-turn-state.
	hdr := http.Header{}
	hdr.Set(openAIWSTurnStateHeader, "blob-fresh-header")
	rebuilt := attachCodexWSHeaderClientMetadata(payloadWithA, hdr)
	require.Equal(t, "blob-fresh-header", gjson.GetBytes(rebuilt, "client_metadata.x-codex-turn-state").String())
}
