package service

import (
	"bytes"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// openAICodexTurnStateHeader 是 Codex 的回合状态头。上游在响应头中铸造该
// 不透明 blob，客户端在同一回合的后续请求中原样回带（codex-rs 侧从
// /responses SSE、/responses/compact JSON 与 WS 握手三种响应中捕获，见
// codex-api/src/sse/responses.rs 与 endpoint/compact.rs）。
const openAICodexTurnStateHeader = "x-codex-turn-state"

const (
	// codexTurnStateCacheTTL bounds how long server-cached turn-state mappings
	// remain reusable for the same (account_id, thread_id, turn_id) or for
	// ownership checks.
	codexTurnStateCacheTTL = 2 * time.Hour
	// codexTurnStateCacheMaxEntries bounds memory usage for both byState and byTurn maps.
	codexTurnStateCacheMaxEntries = 4096
	// openAICodexTurnCoordsContextKey stashes the resolved (thread_id, turn_id)
	// on gin.Context during outbound prep so response capture hooks have exact
	// turn coordinates even when the request body is not passed to them.
	openAICodexTurnCoordsContextKey = "openai_codex_turn_coords"
)

var (
	codexClientMetadataNeedle   = []byte("client_metadata")
	codexResponseMetadataNeedle = []byte(codexResponseMetadataEventType)
)

// turn-state blob 是上游在"出站身份"（含 #5553 指纹收敛改写后的
// installation/session/thread 标识）下铸造的，同账号回放自洽；跨账号回放
// （failover 换号后客户端仍回带旧账号的 blob）是代理链独有、真实 Codex
// 永远不会产生的矛盾信号。溯源表记录每个下游会话最近一次铸造该 blob 的
// 账号，出站守卫据此剥离已知异账号的回带值。
type openAICodexTurnStateOrigin struct {
	accountID int64
	expiresAt time.Time
}

type codexTurnCoords struct {
	threadID string
	turnID   string
}

type codexTurnStateKey struct {
	accountID int64
	threadID  string
	turnID    string
}

type codexTurnStateOwnerEntry struct {
	accountID int64
	usedAt    time.Time
}

type codexTurnStateValueEntry struct {
	state  string
	usedAt time.Time
}

// openAICodexTurnStateCache tracks two bounded, TTL-scoped maps:
//   - byState: opaque turn-state blob -> minting account ID (for strict cross-account isolation)
//   - byTurn:  (account_id, thread_id, turn_id) -> turn-state blob (for same-turn auto-injection
//     when a client omits the header or returns to the original account after failover)
type openAICodexTurnStateCache struct {
	mu      sync.Mutex
	byState map[string]codexTurnStateOwnerEntry
	byTurn  map[codexTurnStateKey]codexTurnStateValueEntry
	nowFunc func() time.Time
}

func newOpenAICodexTurnStateCache() *openAICodexTurnStateCache {
	return &openAICodexTurnStateCache{
		byState: make(map[string]codexTurnStateOwnerEntry),
		byTurn:  make(map[codexTurnStateKey]codexTurnStateValueEntry),
		nowFunc: time.Now,
	}
}

func (s *OpenAIGatewayService) getCodexTurnStateCache() *openAICodexTurnStateCache {
	if s == nil {
		return nil
	}
	s.openaiCodexTurnStateCacheOnce.Do(func() {
		if s.openaiCodexTurnStateCache == nil {
			s.openaiCodexTurnStateCache = newOpenAICodexTurnStateCache()
		}
	})
	return s.openaiCodexTurnStateCache
}

func (c *openAICodexTurnStateCache) record(accountID int64, threadID, turnID, state string) {
	if c == nil || accountID <= 0 {
		return
	}
	state = strings.TrimSpace(state)
	if state == "" {
		return
	}
	threadID = strings.TrimSpace(threadID)
	turnID = strings.TrimSpace(turnID)
	now := c.nowFunc()

	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.byState) >= codexTurnStateCacheMaxEntries {
		c.pruneStateLocked(now)
	}
	c.byState[state] = codexTurnStateOwnerEntry{
		accountID: accountID,
		usedAt:    now,
	}
	if threadID != "" && turnID != "" {
		if len(c.byTurn) >= codexTurnStateCacheMaxEntries {
			c.pruneTurnLocked(now)
		}
		c.byTurn[codexTurnStateKey{
			accountID: accountID,
			threadID:  threadID,
			turnID:    turnID,
		}] = codexTurnStateValueEntry{
			state:  state,
			usedAt: now,
		}
	}
}

func (c *openAICodexTurnStateCache) ownerOf(state string) (int64, bool) {
	if c == nil {
		return 0, false
	}
	state = strings.TrimSpace(state)
	if state == "" {
		return 0, false
	}
	now := c.nowFunc()
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, ok := c.byState[state]
	if !ok {
		return 0, false
	}
	if now.Sub(entry.usedAt) > codexTurnStateCacheTTL {
		delete(c.byState, state)
		return 0, false
	}
	entry.usedAt = now
	c.byState[state] = entry
	return entry.accountID, true
}

func (c *openAICodexTurnStateCache) lookupTurn(accountID int64, threadID, turnID string) (string, bool) {
	if c == nil || accountID <= 0 {
		return "", false
	}
	threadID = strings.TrimSpace(threadID)
	turnID = strings.TrimSpace(turnID)
	if threadID == "" || turnID == "" {
		return "", false
	}
	now := c.nowFunc()
	key := codexTurnStateKey{
		accountID: accountID,
		threadID:  threadID,
		turnID:    turnID,
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, ok := c.byTurn[key]
	if !ok {
		return "", false
	}
	if now.Sub(entry.usedAt) > codexTurnStateCacheTTL {
		delete(c.byTurn, key)
		return "", false
	}
	entry.usedAt = now
	c.byTurn[key] = entry
	return entry.state, true
}

func (c *openAICodexTurnStateCache) pruneStateLocked(now time.Time) {
	for k, v := range c.byState {
		if now.Sub(v.usedAt) > codexTurnStateCacheTTL {
			delete(c.byState, k)
		}
	}
	for len(c.byState) >= codexTurnStateCacheMaxEntries {
		var oldestKey string
		var oldestTime time.Time
		first := true
		for k, v := range c.byState {
			if first || v.usedAt.Before(oldestTime) {
				oldestKey = k
				oldestTime = v.usedAt
				first = false
			}
		}
		if first {
			break
		}
		delete(c.byState, oldestKey)
	}
}

func (c *openAICodexTurnStateCache) pruneTurnLocked(now time.Time) {
	for k, v := range c.byTurn {
		if now.Sub(v.usedAt) > codexTurnStateCacheTTL {
			delete(c.byTurn, k)
		}
	}
	for len(c.byTurn) >= codexTurnStateCacheMaxEntries {
		var oldestKey codexTurnStateKey
		var oldestTime time.Time
		first := true
		for k, v := range c.byTurn {
			if first || v.usedAt.Before(oldestTime) {
				oldestKey = k
				oldestTime = v.usedAt
				first = false
			}
		}
		if first {
			break
		}
		delete(c.byTurn, oldestKey)
	}
}

func parseCodexTurnMetadataCoords(raw string) codexTurnCoords {
	raw = strings.TrimSpace(raw)
	if raw == "" || !strings.HasPrefix(raw, "{") || !gjson.Valid(raw) {
		return codexTurnCoords{}
	}
	parsed := gjson.Parse(raw)
	threadID := strings.TrimSpace(parsed.Get("thread_id").String())
	if threadID == "" {
		threadID = strings.TrimSpace(parsed.Get("session_id").String())
	}
	turnID := strings.TrimSpace(parsed.Get("turn_id").String())
	return codexTurnCoords{threadID: threadID, turnID: turnID}
}

// extractOpenAICodexTurnCoords extracts (thread_id, turn_id) from raw request
// client_metadata and X-Codex-Turn-Metadata header. If thread_id is absent in
// turn metadata, it falls back to the client's raw session_id header; turn_id
// has no fallback because byTurn caching is strictly per-turn.
func extractOpenAICodexTurnCoords(c *gin.Context, reqBody []byte) codexTurnCoords {
	var coords codexTurnCoords

	// Check per-turn WS/HTTP client_metadata first (a multi-turn WS frame carries
	// the latest turn's metadata while c.Request.Header holds the handshake header).
	if len(reqBody) > 0 && bytes.Contains(reqBody, codexClientMetadataNeedle) {
		view := openAIWSPayloadStringView(reqBody)
		for _, metaPath := range []string{
			"client_metadata.x-codex-turn-metadata",
			"response.client_metadata.x-codex-turn-metadata",
		} {
			if metaRaw := strings.TrimSpace(gjson.Get(view, metaPath).String()); metaRaw != "" {
				parsed := parseCodexTurnMetadataCoords(metaRaw)
				if coords.threadID == "" {
					coords.threadID = parsed.threadID
				}
				if coords.turnID == "" {
					coords.turnID = parsed.turnID
				}
			}
		}
		if coords.threadID == "" {
			coords.threadID = strings.TrimSpace(gjson.Get(view, "client_metadata.thread_id").String())
		}
		if coords.turnID == "" {
			coords.turnID = strings.TrimSpace(gjson.Get(view, "client_metadata.turn_id").String())
		}
	}

	if c != nil && c.Request != nil {
		if coords.threadID == "" || coords.turnID == "" {
			if headerMeta := strings.TrimSpace(c.Request.Header.Get(openAIWSTurnMetadataHeader)); headerMeta != "" {
				parsed := parseCodexTurnMetadataCoords(headerMeta)
				if coords.threadID == "" {
					coords.threadID = parsed.threadID
				}
				if coords.turnID == "" {
					coords.turnID = parsed.turnID
				}
			}
		}
		if coords.threadID == "" {
			coords.threadID = extractClientSessionID(c.Request.Header)
		}
	}
	return coords
}

func stashOpenAICodexTurnCoords(c *gin.Context, reqBody []byte) codexTurnCoords {
	coords := extractOpenAICodexTurnCoords(c, reqBody)
	if c != nil && (coords.threadID != "" || coords.turnID != "") {
		c.Set(openAICodexTurnCoordsContextKey, coords)
	}
	return coords
}

func resolveOpenAICodexTurnCoordsForCapture(c *gin.Context, reqBody []byte) codexTurnCoords {
	if len(reqBody) > 0 {
		return extractOpenAICodexTurnCoords(c, reqBody)
	}
	if c != nil {
		if raw, ok := c.Get(openAICodexTurnCoordsContextKey); ok {
			if coords, ok := raw.(codexTurnCoords); ok && (coords.threadID != "" || coords.turnID != "") {
				return coords
			}
		}
	}
	return extractOpenAICodexTurnCoords(c, nil)
}

// extractOpenAICodexTurnStateFromMetadataEvent reads x-codex-turn-state from a
// WebSocket codex.response.metadata frame's headers map (case-insensitive).
func extractOpenAICodexTurnStateFromMetadataEvent(message []byte) string {
	if len(message) == 0 || !bytes.Contains(message, codexResponseMetadataNeedle) {
		return ""
	}
	view := openAIWSPayloadStringView(message)
	if strings.TrimSpace(gjson.Get(view, "type").String()) != codexResponseMetadataEventType {
		return ""
	}
	headers := gjson.Get(view, "headers")
	if !headers.IsObject() {
		return ""
	}
	found := ""
	headers.ForEach(func(k, v gjson.Result) bool {
		if !strings.EqualFold(strings.TrimSpace(k.String()), openAICodexTurnStateHeader) {
			return true
		}
		if v.Type == gjson.String {
			found = strings.TrimSpace(v.String())
			return false
		}
		if v.IsArray() {
			for _, elem := range v.Array() {
				if elem.Type == gjson.String && strings.TrimSpace(elem.String()) != "" {
					found = strings.TrimSpace(elem.String())
					return false
				}
			}
		}
		return true
	})
	return found
}

// openAICodexTurnStateSeed 返回溯源表键：API Key + 客户端原始会话标识。
// 客户端会话标识取自请求头（与指纹收敛的 thread 派生同源，见
// extractClientSessionID），确保同一下游会话的记录/守卫两侧使用同一键。
// 无会话标识时返回空串，表示不做跟踪（保持透传现状）。
func openAICodexTurnStateSeed(c *gin.Context) string {
	if c == nil || c.Request == nil {
		return ""
	}
	sessionID := extractClientSessionID(c.Request.Header)
	if sessionID == "" {
		return ""
	}
	return strconv.FormatInt(getAPIKeyIDFromContext(c), 10) + "\x00" + sessionID
}

// recordOpenAICodexTurnState records ownership (byState) and per-turn lookup
// (byTurn when both thread_id and turn_id are available), plus updates the
// session-level provenance table.
func (s *OpenAIGatewayService) recordOpenAICodexTurnState(c *gin.Context, account *Account, state string, reqBody []byte) {
	if s == nil || account == nil || account.ID <= 0 {
		return
	}
	state = strings.TrimSpace(state)
	if state == "" {
		return
	}
	coords := resolveOpenAICodexTurnCoordsForCapture(c, reqBody)
	s.getCodexTurnStateCache().record(account.ID, coords.threadID, coords.turnID, state)
	s.noteOpenAICodexTurnStateProvenance(c, account)
}

// relayOpenAICodexTurnState 将上游响应中的 turn-state 显式写入下游响应头，
// 并记录铸造账号。必须在响应头提交点调用（WriteHeader 之前、且确认本次
// 上游响应就是将要写回客户端的响应之后）。上游无该头时主动清除 writer 上
// 可能残留的上一 failover attempt 的值——否则换号后旧账号的 blob 会粘到
// 新账号的响应上，这正是本文件要防止的跨账号矛盾。
func (s *OpenAIGatewayService) relayOpenAICodexTurnState(c *gin.Context, account *Account, upstream http.Header) {
	if c == nil || c.Writer == nil {
		return
	}
	canonical := http.CanonicalHeaderKey(openAICodexTurnStateHeader)
	state := extractOpenAICodexTurnState(upstream)
	if state == "" {
		c.Writer.Header().Del(canonical)
		return
	}
	c.Writer.Header().Set(canonical, state)
	s.recordOpenAICodexTurnState(c, account, state, nil)
}

// stageOpenAICodexTurnState 将上游 turn-state 暂存到延迟提交的响应头集合
// （首输出守卫路径先缓存头、见到首个输出事件才提交）。此处**不**记录铸造
// 账号：该 attempt 仍可能在首输出超时后 failover，暂存头会被整体丢弃，
// 客户端从未收到该 blob。溯源必须在真正提交时记录，见
// noteStagedOpenAICodexTurnStateCommitted。
func stageOpenAICodexTurnState(dst *http.Header, upstream http.Header) {
	if dst == nil {
		return
	}
	canonical := http.CanonicalHeaderKey(openAICodexTurnStateHeader)
	state := extractOpenAICodexTurnState(upstream)
	if state == "" {
		if *dst != nil {
			dst.Del(canonical)
		}
		return
	}
	if *dst == nil {
		*dst = http.Header{}
	}
	dst.Set(canonical, state)
}

// noteStagedOpenAICodexTurnStateCommitted 在暂存响应头真正写入下游时记录
// 铸造账号与回合缓存——只有此刻客户端才确定收到了该 blob，溯源表才与客户端
// 持有的值一致（否则被 failover 丢弃的 attempt 会污染溯源，导致后续误剥离）。
func (s *OpenAIGatewayService) noteStagedOpenAICodexTurnStateCommitted(c *gin.Context, account *Account, staged http.Header) {
	if staged == nil {
		return
	}
	state := strings.TrimSpace(staged.Get(openAICodexTurnStateHeader))
	if state == "" {
		return
	}
	s.recordOpenAICodexTurnState(c, account, state, nil)
}

func extractOpenAICodexTurnState(upstream http.Header) string {
	if upstream == nil {
		return ""
	}
	return strings.TrimSpace(upstream.Get(openAICodexTurnStateHeader))
}

// noteOpenAICodexTurnStateProvenance 记录（下游会话 → 铸造账号）。
func (s *OpenAIGatewayService) noteOpenAICodexTurnStateProvenance(c *gin.Context, account *Account) {
	if s == nil || account == nil || account.ID <= 0 {
		return
	}
	seed := openAICodexTurnStateSeed(c)
	if seed == "" {
		return
	}
	s.openaiCodexTurnStateOrigins.Store(seed, openAICodexTurnStateOrigin{
		accountID: account.ID,
		expiresAt: time.Now().Add(s.openAIWSSessionStickyTTL()),
	})
	s.sweepOpenAICodexTurnStateOrigins()
}

func (s *OpenAIGatewayService) isSessionTurnStateForeign(c *gin.Context, account *Account) bool {
	if s == nil || account == nil {
		return false
	}
	seed := openAICodexTurnStateSeed(c)
	if seed == "" {
		return false
	}
	raw, ok := s.openaiCodexTurnStateOrigins.Load(seed)
	if !ok {
		return false
	}
	origin, ok := raw.(openAICodexTurnStateOrigin)
	if !ok {
		s.openaiCodexTurnStateOrigins.Delete(seed)
		return false
	}
	if !origin.expiresAt.IsZero() && time.Now().After(origin.expiresAt) {
		s.openaiCodexTurnStateOrigins.Delete(seed)
		return false
	}
	return origin.accountID != account.ID
}

// resolveOpenAICodexTurnStateForAccount validates any client-supplied
// X-Codex-Turn-State against account ownership (stripping known-foreign blobs)
// and auto-injects the server-cached turn-state for (account.ID, thread_id, turn_id)
// when absent or after stripping a foreign blob. If h is non-nil, it mutates h
// in place. Returns (resolvedState, source) where source is one of:
// "client", "cache_injected", "stripped_foreign", "none".
func (s *OpenAIGatewayService) resolveOpenAICodexTurnStateForAccount(
	c *gin.Context,
	account *Account,
	h http.Header,
	reqBody []byte,
) (string, string) {
	if s == nil || account == nil {
		return "", "none"
	}
	coords := stashOpenAICodexTurnCoords(c, reqBody)
	cache := s.getCodexTurnStateCache()

	clientState := ""
	if h != nil {
		clientState = strings.TrimSpace(h.Get(openAICodexTurnStateHeader))
	} else if c != nil && c.Request != nil {
		clientState = strings.TrimSpace(c.GetHeader(openAICodexTurnStateHeader))
	}

	if clientState != "" {
		foreign := false
		if ownerID, known := cache.ownerOf(clientState); known {
			foreign = ownerID != account.ID
		} else if s.isSessionTurnStateForeign(c, account) {
			foreign = true
		}
		if !foreign {
			return clientState, "client"
		}
		if h != nil {
			h.Del(openAICodexTurnStateHeader)
		}
		if cached, hit := cache.lookupTurn(account.ID, coords.threadID, coords.turnID); hit {
			if h != nil {
				h.Set(http.CanonicalHeaderKey(openAICodexTurnStateHeader), cached)
			}
			logOpenAIWSModeInfo("codex_turn_state account_id=%d source=cache_injected state_len=%d", account.ID, len(cached))
			return cached, "cache_injected"
		}
		logOpenAIWSModeInfo("codex_turn_state account_id=%d source=stripped_foreign state_len=0", account.ID)
		return "", "stripped_foreign"
	}

	if cached, hit := cache.lookupTurn(account.ID, coords.threadID, coords.turnID); hit {
		if h != nil {
			h.Set(http.CanonicalHeaderKey(openAICodexTurnStateHeader), cached)
		}
		logOpenAIWSModeInfo("codex_turn_state account_id=%d source=cache_injected state_len=%d", account.ID, len(cached))
		return cached, "cache_injected"
	}
	return "", "none"
}

// lookupOwnedSessionTurnState reads a server-cached session turn-state from
// OpenAIWSStateStore only when byState positively confirms ownership by
// account.ID. Unknown or foreign entries (e.g. after process restart or shared
// Redis residue across accounts) are never injected.
func (s *OpenAIGatewayService) lookupOwnedSessionTurnState(groupID int64, sessionHash string, account *Account) (string, bool) {
	if s == nil || account == nil || account.ID <= 0 || strings.TrimSpace(sessionHash) == "" {
		return "", false
	}
	stateStore := s.getOpenAIWSStateStore()
	if stateStore == nil {
		return "", false
	}
	saved, ok := stateStore.GetSessionTurnState(groupID, sessionHash)
	saved = strings.TrimSpace(saved)
	if !ok || saved == "" {
		return "", false
	}
	ownerID, known := s.getCodexTurnStateCache().ownerOf(saved)
	if !known || ownerID != account.ID {
		return "", false
	}
	return saved, true
}

// guardOpenAICodexTurnStateEcho 出站守卫：客户端回带的 turn-state 若已知由
// 其他账号铸造则剥离，同账号或无溯源记录时保持原样；若客户端未携带或异号
// 被剥离且服务端缓存命中当前账号同回合，则自动补注。
func (s *OpenAIGatewayService) guardOpenAICodexTurnStateEcho(c *gin.Context, account *Account, h http.Header) {
	s.resolveOpenAICodexTurnStateForAccount(c, account, h, nil)
}

// syncOpenAICodexTurnStateClientMetadata enforces cross-account isolation on
// body-embedded client_metadata.x-codex-turn-state (used by Codex WS frames).
// Known-foreign blobs are stripped (and replaced with the server-cached blob if
// byTurn hits); when injectIfMissing is true (native WS frames), an absent
// client_metadata.x-codex-turn-state is auto-injected on a byTurn cache hit.
func (s *OpenAIGatewayService) syncOpenAICodexTurnStateClientMetadata(
	c *gin.Context,
	account *Account,
	payload []byte,
	injectIfMissing bool,
) ([]byte, string, string) {
	if s == nil || account == nil || !account.UsesOpenAICodexProtocol() || len(payload) == 0 {
		return payload, "", "none"
	}
	coords := stashOpenAICodexTurnCoords(c, payload)
	cache := s.getCodexTurnStateCache()

	bodyState := ""
	if bytes.Contains(payload, codexClientMetadataNeedle) {
		bodyState = strings.TrimSpace(gjson.GetBytes(payload, "client_metadata."+openAICodexTurnStateHeader).String())
	}

	if bodyState != "" {
		foreign := false
		if ownerID, known := cache.ownerOf(bodyState); known {
			foreign = ownerID != account.ID
		} else if s.isSessionTurnStateForeign(c, account) {
			foreign = true
		}
		if !foreign {
			return payload, bodyState, "client"
		}
		if cached, hit := cache.lookupTurn(account.ID, coords.threadID, coords.turnID); hit {
			if updated, err := sjson.SetBytes(payload, "client_metadata."+openAICodexTurnStateHeader, cached); err == nil {
				logOpenAIWSModeInfo("codex_turn_state account_id=%d source=cache_injected state_len=%d", account.ID, len(cached))
				return updated, cached, "cache_injected"
			}
		}
		if updated, err := sjson.DeleteBytes(payload, "client_metadata."+openAICodexTurnStateHeader); err == nil {
			logOpenAIWSModeInfo("codex_turn_state account_id=%d source=stripped_foreign state_len=0", account.ID)
			return updated, "", "stripped_foreign"
		}
		return payload, "", "stripped_foreign"
	}

	if injectIfMissing {
		if cached, hit := cache.lookupTurn(account.ID, coords.threadID, coords.turnID); hit {
			if updated, err := sjson.SetBytes(payload, "client_metadata."+openAICodexTurnStateHeader, cached); err == nil {
				logOpenAIWSModeInfo("codex_turn_state account_id=%d source=cache_injected state_len=%d", account.ID, len(cached))
				return updated, cached, "cache_injected"
			}
		}
	}
	return payload, "", "none"
}

// sweepOpenAICodexTurnStateOrigins 机会式清扫过期溯源记录：每 256 次写入
// 全量遍历一轮，防止仅靠读侧惰性删除导致的慢泄漏（会话键无上界）。
func (s *OpenAIGatewayService) sweepOpenAICodexTurnStateOrigins() {
	if s.openaiCodexTurnStateWrites.Add(1)%256 != 0 {
		return
	}
	now := time.Now()
	s.openaiCodexTurnStateOrigins.Range(func(key, value any) bool {
		origin, ok := value.(openAICodexTurnStateOrigin)
		if !ok || (!origin.expiresAt.IsZero() && now.After(origin.expiresAt)) {
			s.openaiCodexTurnStateOrigins.Delete(key)
		}
		return true
	})
}
