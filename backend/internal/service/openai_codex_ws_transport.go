package service

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	coderws "github.com/coder/websocket"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

const (
	openAICodexWSBetaHeader            = "responses_websockets=2026-02-06"
	openAICodexWSMaxBodyBytes          = 16 << 20 // 16 MiB safety cap; larger bodies go straight to HTTP
	openAICodexWSPreludeLimit          = 8
	openAICodexWSIdleTTL               = 10 * time.Minute
	openAICodexWSMaxKeptSockets        = 256
	openAICodexWSMaxKeptPerAccount     = 16
	openAICodexWSTooBigShunTTL         = 10 * time.Minute
	openAICodexWSDialShunTTL           = 30 * time.Second
	openAICodexWSBareErrorDrainTimeout = 50 * time.Millisecond
)

type openAISkipCodexWSTransportCtxKey struct{}
type openAICodexWSSkipColdDialCtxKey struct{}
type openAICodexWSSubagentCtxKey struct{}

func withOpenAICodexWSSubagent(ctx context.Context, subagent string) context.Context {
	subagent = strings.ToLower(strings.TrimSpace(subagent))
	if subagent == "" {
		return ctx
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, openAICodexWSSubagentCtxKey{}, subagent)
}

func openAICodexWSSubagentFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	v, _ := ctx.Value(openAICodexWSSubagentCtxKey{}).(string)
	return v
}

// WithOpenAISkipCodexWSTransport bypasses transparent HTTP->WS auto-upgrade
// completely (used by HTTP-bridge paths that must stay on HTTP).
func WithOpenAISkipCodexWSTransport(ctx context.Context) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, openAISkipCodexWSTransportCtxKey{}, true)
}

// IsOpenAISkipCodexWSTransport reports whether ctx bypasses transparent
// HTTP->WS auto-upgrade completely.
func IsOpenAISkipCodexWSTransport(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	v, _ := ctx.Value(openAISkipCodexWSTransportCtxKey{}).(bool)
	return v
}

// WithOpenAICodexWSSkipColdDial allows reusing an already-kept warm WebSocket
// for the target (account, session), while skipping cold WebSocket dials so
// failover retries fall straight through to warm HTTP/2 + zstd on cache miss.
func WithOpenAICodexWSSkipColdDial(ctx context.Context) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, openAICodexWSSkipColdDialCtxKey{}, true)
}

// IsOpenAICodexWSSkipColdDial reports whether ctx skips cold WebSocket dials
// while still allowing reuse of an already-kept warm WebSocket.
func IsOpenAICodexWSSkipColdDial(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	v, _ := ctx.Value(openAICodexWSSkipColdDialCtxKey{}).(bool)
	return v
}

var (
	errCodexWSFallBackHTTP = errors.New("codex ws transport: fall back to http")
	errCodexWSRetryFresh   = errors.New("codex ws transport: retry full on fresh socket")
)

type codexWSItemDigest = [32]byte

type codexWSTurnShape struct {
	fieldsHash [32]byte
	payloadMap map[string]any
	items      []any
	itemHashes []codexWSItemDigest
	itemSigs   []string // non-sensitive "type[k1,k2,...]" for miss=prefix logs
}

type keptCodexWSSocket struct {
	key              string
	accountID        int64
	conn             *openAIWSConn
	handshakeHeaders http.Header
	openedAt         time.Time
	lastUsedAt       time.Time
	idleTimer        *time.Timer

	lastResponseID string
	fieldsHash     [32]byte
	inputHashes    []codexWSItemDigest
	inputSigs      []string
	outputHashes   []codexWSItemDigest
	outputSigs     []string
	outputSealed   []bool
}

func (k *keptCodexWSSocket) closeNormally() {
	if k != nil && k.conn != nil {
		k.conn.close()
	}
}

func (k *keptCodexWSSocket) abort() {
	if k != nil && k.conn != nil {
		k.conn.abort()
	}
}

type codexWSShunEntry struct {
	tooBigBytes int
	tooBigUntil time.Time
	dialUntil   time.Time
}

// openAICodexWSTransport transparently upgrades streaming HTTP POST requests to
// ChatGPT's /backend-api/codex/responses onto a per-(account, session) kept
// WebSocket with automatic previous_response_id delta folding, converting WS
// frames back into a standard *http.Response SSE stream with x-codex-* rate
// limit headers. Any pre-output transport failure (1009 message too big,
// handshake refusal, connection limit, disconnect) falls back to HTTP with zero
// extra retries and zero coupling to upper gateway logic.
type openAICodexWSTransport struct {
	dialer                openAIWSClientDialer
	dialTimeout           time.Duration
	writeTimeout          time.Duration
	readTimeout           time.Duration
	bareErrorDrainTimeout time.Duration
	nowFunc               func() time.Time

	mu     sync.Mutex
	kept   map[string]*keptCodexWSSocket
	shuns  map[int64]*codexWSShunEntry
	seqGen atomic.Int64
}

func newOpenAICodexWSTransport(cfgDialTimeout, cfgWriteTimeout, cfgReadTimeout time.Duration) *openAICodexWSTransport {
	if cfgDialTimeout <= 0 {
		cfgDialTimeout = 15 * time.Second
	}
	if cfgWriteTimeout <= 0 {
		cfgWriteTimeout = 30 * time.Second
	}
	if cfgReadTimeout <= 0 {
		cfgReadTimeout = 300 * time.Second
	}
	return &openAICodexWSTransport{
		dialer:       newDefaultOpenAIWSClientDialer(),
		dialTimeout:  cfgDialTimeout,
		writeTimeout: cfgWriteTimeout,
		readTimeout:  cfgReadTimeout,
		nowFunc:      time.Now,
		kept:         make(map[string]*keptCodexWSSocket),
		shuns:        make(map[int64]*codexWSShunEntry),
	}
}

func (t *openAICodexWSTransport) Close() {
	if t == nil {
		return
	}
	t.mu.Lock()
	sockets := make([]*keptCodexWSSocket, 0, len(t.kept))
	for k, s := range t.kept {
		if s != nil && s.idleTimer != nil {
			s.idleTimer.Stop()
			s.idleTimer = nil
		}
		delete(t.kept, k)
		sockets = append(sockets, s)
	}
	t.mu.Unlock()
	for _, s := range sockets {
		if s != nil && s.conn != nil {
			s.conn.onPeerClosed.Store(nil)
		}
		s.abort()
	}
}

func (s *OpenAIGatewayService) openAIWSHTTPAutoUpgradeEnabled() bool {
	if s == nil || s.cfg == nil {
		return false
	}
	return s.cfg.Gateway.OpenAIWS.Enabled &&
		!s.cfg.Gateway.OpenAIWS.ForceHTTP &&
		s.cfg.Gateway.OpenAIWS.HTTPAutoUpgradeEnabled
}

func (s *OpenAIGatewayService) getOpenAICodexWSTransport() *openAICodexWSTransport {
	if s == nil {
		return nil
	}
	s.codexWSTransportOnce.Do(func() {
		if s.codexWSTransport == nil {
			dialTO := 15 * time.Second
			if s.cfg != nil && s.cfg.Gateway.OpenAIWS.DialTimeoutSeconds > 0 {
				dialTO = time.Duration(s.cfg.Gateway.OpenAIWS.DialTimeoutSeconds) * time.Second
			}
			s.codexWSTransport = newOpenAICodexWSTransport(dialTO, s.openAIWSWriteTimeout(), s.openAIWSReadTimeout())
		}
	})
	return s.codexWSTransport
}

// tryOpenAICodexWSTransport attempts to serve an eligible streaming ChatGPT
// Codex HTTP request over WebSocket. When handled is false, request.Body is
// preserved intact so the caller seamlessly continues over HTTP.
func (s *OpenAIGatewayService) tryOpenAICodexWSTransport(
	req *http.Request,
	proxyURL string,
	account *Account,
) (*http.Response, bool, error) {
	if s == nil || account == nil || req == nil || req.URL == nil {
		return nil, false, nil
	}
	if !s.openAIWSHTTPAutoUpgradeEnabled() || !account.UsesOpenAICodexProtocol() {
		return nil, false, nil
	}
	if req.Method != http.MethodPost || req.Body == nil || IsOpenAISkipCodexWSTransport(req.Context()) {
		return nil, false, nil
	}
	if s.getOpenAIWSProtocolResolver().Resolve(account).Transport != OpenAIUpstreamTransportResponsesWebsocketV2 {
		return nil, false, nil
	}
	if !isCodexWSUpgradeTargetURL(req.URL) {
		return nil, false, nil
	}

	transport := s.getOpenAICodexWSTransport()
	if transport == nil {
		return nil, false, nil
	}
	return transport.roundTrip(req, proxyURL, account)
}

func isCodexWSUpgradeTargetURL(u *url.URL) bool {
	if u == nil {
		return false
	}
	base, err := url.Parse(chatgptCodexURL)
	if err != nil || base.Host == "" || !strings.EqualFold(u.Host, base.Host) {
		return false
	}
	path := strings.TrimRight(u.Path, "/")
	return strings.HasSuffix(path, "/responses")
}

func (t *openAICodexWSTransport) isDialShunned(accountID int64) bool {
	if t == nil || accountID <= 0 {
		return false
	}
	now := t.nowFunc()
	t.mu.Lock()
	defer t.mu.Unlock()
	shun, ok := t.shuns[accountID]
	if !ok || shun == nil {
		return false
	}
	if !shun.dialUntil.IsZero() && now.Before(shun.dialUntil) {
		return true
	}
	return false
}

func (t *openAICodexWSTransport) isTooBigShunned(accountID int64, size int) bool {
	if t == nil || accountID <= 0 || size <= 0 {
		return false
	}
	now := t.nowFunc()
	if limit, ok := openAIWSUpstreamMessageLimits.lookup(accountID, now); ok && limit > 0 {
		threshold := limit - 64*1024
		if threshold <= 0 {
			threshold = limit
		}
		if int64(size) >= threshold {
			return true
		}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	shun, ok := t.shuns[accountID]
	if !ok || shun == nil {
		return false
	}
	if shun.tooBigBytes > 0 && !shun.tooBigUntil.IsZero() && now.Before(shun.tooBigUntil) {
		return size >= shun.tooBigBytes
	}
	if (shun.dialUntil.IsZero() || !now.Before(shun.dialUntil)) &&
		(shun.tooBigUntil.IsZero() || !now.Before(shun.tooBigUntil)) {
		delete(t.shuns, accountID)
	}
	return false
}

func (t *openAICodexWSTransport) noteTooBig(accountID int64, size int) {
	if t == nil || accountID <= 0 || size <= 0 {
		return
	}
	now := t.nowFunc()
	t.mu.Lock()
	defer t.mu.Unlock()
	shun := t.shuns[accountID]
	if shun == nil {
		shun = &codexWSShunEntry{}
		t.shuns[accountID] = shun
	}
	if shun.tooBigBytes == 0 || !now.Before(shun.tooBigUntil) || size < shun.tooBigBytes {
		shun.tooBigBytes = size
	}
	shun.tooBigUntil = now.Add(openAICodexWSTooBigShunTTL)
}

func (t *openAICodexWSTransport) noteDialRefused(accountID int64) {
	if t == nil || accountID <= 0 {
		return
	}
	now := t.nowFunc()
	t.mu.Lock()
	defer t.mu.Unlock()
	shun := t.shuns[accountID]
	if shun == nil {
		shun = &codexWSShunEntry{}
		t.shuns[accountID] = shun
	}
	shun.dialUntil = now.Add(openAICodexWSDialShunTTL)
}

func (t *openAICodexWSTransport) dropKept(k *keptCodexWSSocket) {
	if t == nil || k == nil || k.key == "" {
		return
	}
	removed := false
	t.mu.Lock()
	if t.kept[k.key] == k {
		delete(t.kept, k.key)
		if k.idleTimer != nil {
			k.idleTimer.Stop()
			k.idleTimer = nil
		}
		removed = true
	}
	t.mu.Unlock()
	if removed {
		if k.conn != nil {
			k.conn.onPeerClosed.Store(nil)
		}
		k.closeNormally()
	}
}

// drainIdleCodexWSTelemetry drains any harmless trailing telemetry frames
// buffered by openAIWSConn's background reader loop while the socket was parked.
// Returns (true, "") if clean and ready for reuse, or (false, reason) if closed or dirty.
func drainIdleCodexWSTelemetry(conn *openAIWSConn) (bool, string) {
	if conn == nil || conn.isClosed() || conn.isUnusable() {
		return false, "closed"
	}
	if !conn.hasReaderLoop() {
		return true, ""
	}
	for range 8 {
		select {
		case payload, ok := <-conn.readerLoopResults:
			if !ok {
				return false, "closed"
			}
			trimmed := bytes.TrimSpace(payload)
			if len(trimmed) == 0 {
				continue
			}
			kind := strings.TrimSpace(gjson.GetBytes(trimmed, "type").String())
			switch kind {
			case "responsesapi.websocket_timing", "codex.rate_limits", "codex.response.metadata":
				continue
			default:
				return false, "dirty"
			}
		default:
			return true, ""
		}
	}
	if conn.readerLoopPending() {
		return false, "dirty"
	}
	return true, ""
}

func (t *openAICodexWSTransport) takeKept(key string) (*keptCodexWSSocket, string) {
	if t == nil || key == "" {
		return nil, "no_key"
	}
	now := t.nowFunc()
	t.mu.Lock()
	k := t.kept[key]
	if k != nil {
		delete(t.kept, key)
		if k.idleTimer != nil {
			k.idleTimer.Stop()
			k.idleTimer = nil
		}
	}
	t.mu.Unlock()
	if k == nil {
		return nil, "no_kept"
	}
	if k.conn != nil {
		k.conn.onPeerClosed.Store(nil)
	}
	if now.Sub(k.lastUsedAt) > openAICodexWSIdleTTL || now.Sub(k.openedAt) >= openAIWSConnMaxAge {
		k.closeNormally()
		return nil, "expired"
	}
	if clean, reason := drainIdleCodexWSTelemetry(k.conn); !clean {
		k.closeNormally()
		return nil, reason
	}
	return k, ""
}

func (t *openAICodexWSTransport) putKept(k *keptCodexWSSocket) {
	if t == nil || k == nil || k.key == "" || k.conn == nil || k.conn.isClosed() {
		if k != nil {
			k.closeNormally()
		}
		return
	}
	now := t.nowFunc()
	if now.Sub(k.openedAt) >= openAIWSConnMaxAge {
		k.closeNormally()
		return
	}
	k.lastUsedAt = now

	var evicted []*keptCodexWSSocket
	evictEntry := func(key string, entry *keptCodexWSSocket) {
		delete(t.kept, key)
		if entry != nil {
			if entry.idleTimer != nil {
				entry.idleTimer.Stop()
				entry.idleTimer = nil
			}
			evicted = append(evicted, entry)
		}
	}

	t.mu.Lock()
	if old := t.kept[k.key]; old != nil && old != k {
		evictEntry(k.key, old)
	}
	// Sweep expired/closed sockets first and count remaining sockets for this account.
	accountCount := 0
	var oldestAcctKey string
	var oldestAcctTime time.Time
	for key, entry := range t.kept {
		if entry == nil || entry.conn == nil || entry.conn.isClosed() ||
			now.Sub(entry.lastUsedAt) > openAICodexWSIdleTTL || now.Sub(entry.openedAt) >= openAIWSConnMaxAge {
			evictEntry(key, entry)
			continue
		}
		if entry.accountID == k.accountID {
			accountCount++
			if oldestAcctKey == "" || entry.lastUsedAt.Before(oldestAcctTime) {
				oldestAcctKey = key
				oldestAcctTime = entry.lastUsedAt
			}
		}
	}
	if accountCount >= openAICodexWSMaxKeptPerAccount && oldestAcctKey != "" {
		evictEntry(oldestAcctKey, t.kept[oldestAcctKey])
	}
	if len(t.kept) >= openAICodexWSMaxKeptSockets {
		var oldestKey string
		var oldestTime time.Time
		for key, entry := range t.kept {
			if oldestKey == "" || entry.lastUsedAt.Before(oldestTime) {
				oldestKey = key
				oldestTime = entry.lastUsedAt
			}
		}
		if oldestKey != "" {
			evictEntry(oldestKey, t.kept[oldestKey])
		}
	}
	if k.idleTimer != nil {
		k.idleTimer.Stop()
	}
	k.idleTimer = time.AfterFunc(openAICodexWSIdleTTL, func() { t.dropKept(k) })
	t.kept[k.key] = k
	t.mu.Unlock()

	drop := func() { t.dropKept(k) }
	k.conn.onPeerClosed.Store(&drop)
	if k.conn.isClosed() {
		t.dropKept(k)
	}

	for _, e := range evicted {
		if e != nil && e.conn != nil {
			e.conn.onPeerClosed.Store(nil)
		}
		e.closeNormally()
	}
}

func (t *openAICodexWSTransport) hasKeptForAccount(accountID int64) bool {
	if t == nil || accountID <= 0 {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, entry := range t.kept {
		if entry != nil && entry.accountID == accountID && entry.conn != nil && !entry.conn.isClosed() {
			return true
		}
	}
	return false
}

func (t *openAICodexWSTransport) hasKept(key string) bool {
	if t == nil || key == "" {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	entry := t.kept[key]
	return entry != nil && entry.conn != nil && !entry.conn.isClosed()
}

func (t *openAICodexWSTransport) roundTrip(
	req *http.Request,
	proxyURL string,
	account *Account,
) (*http.Response, bool, error) {
	skipColdDial := IsOpenAICodexWSSkipColdDial(req.Context())
	if skipColdDial && !t.hasKeptForAccount(account.ID) {
		return nil, false, nil
	}
	if t.isDialShunned(account.ID) {
		return nil, false, nil
	}
	rawBody, ok := readReplayableCodexRequestBody(req)
	if !ok {
		return nil, false, nil
	}
	rawBody = bytes.TrimSpace(rawBody)
	if len(rawBody) < 2 || rawBody[0] != '{' || !gjson.ValidBytes(rawBody) {
		return nil, false, nil
	}
	if !gjson.GetBytes(rawBody, "stream").Bool() ||
		gjson.GetBytes(rawBody, "type").Exists() ||
		strings.TrimSpace(gjson.GetBytes(rawBody, "previous_response_id").String()) != "" ||
		HasCompactionTriggerInInput(rawBody) {
		return nil, false, nil
	}

	sessionKey := resolveCodexWSTransportSessionKey(account.ID, req.Header, rawBody, openAICodexWSSubagentFromContext(req.Context()))
	if skipColdDial && (sessionKey == "" || !t.hasKept(sessionKey)) {
		return nil, false, nil
	}

	payloadBody := attachCodexWSHeaderClientMetadata(rawBody, req.Header)
	fullMsg := wrapCodexWSCreateMessage(payloadBody)
	var shape *codexWSTurnShape
	missReason := "none"
	missDetail := ""
	if sessionKey == "" {
		missReason = "no_key"
	} else {
		if computed, shapeOK := computeCodexWSTurnShape(payloadBody); shapeOK {
			shape = computed
		} else {
			sessionKey = ""
			missReason = "no_shape"
		}
	}

	// Fast path: reuse this session's parked socket. Send an incremental delta
	// carrying previous_response_id when the prefix matches, or send the full
	// turn on the kept socket (saving a TLS+WS handshake) when it does not.
	if sessionKey != "" && shape != nil {
		kept, takeMiss := t.takeKept(sessionKey)
		if kept == nil {
			missReason = takeMiss
		} else {
			sendMsg := fullMsg
			isDelta := false
			if deltaMsg, deltaMiss, deltaDetail := buildCodexWSDeltaMessage(kept, shape); deltaMiss == "" {
				sendMsg = deltaMsg
				isDelta = true
				missReason = "none"
				missDetail = ""
			} else {
				missReason = deltaMiss
				missDetail = deltaDetail
			}
			if t.isTooBigShunned(account.ID, len(sendMsg)) {
				kept.closeNormally()
				if !isDelta {
					return nil, false, nil
				}
			} else {
				resp, err := t.runTurn(req, account, kept, len(rawBody), sendMsg, shape, true, isDelta, missReason, missDetail)
				if err == nil {
					return resp, true, nil
				}
				if !errors.Is(err, errCodexWSRetryFresh) {
					if errors.Is(err, errCodexWSFallBackHTTP) {
						return nil, false, nil
					}
					return nil, true, err
				}
				missReason = "retry_fresh"
				missDetail = ""
			}
		}
	}

	if skipColdDial || t.isTooBigShunned(account.ID, len(fullMsg)) {
		return nil, false, nil
	}

	kept, dialErr := t.dialKeptSocket(req, proxyURL, account, sessionKey)
	if dialErr != nil {
		if errors.Is(dialErr, errCodexWSFallBackHTTP) {
			return nil, false, nil
		}
		return nil, true, dialErr
	}

	resp, err := t.runTurn(req, account, kept, len(rawBody), fullMsg, shape, false, false, missReason, missDetail)
	if err != nil {
		if errors.Is(err, errCodexWSFallBackHTTP) || errors.Is(err, errCodexWSRetryFresh) {
			return nil, false, nil
		}
		return nil, true, err
	}
	return resp, true, nil
}

func (t *openAICodexWSTransport) dialKeptSocket(
	req *http.Request,
	proxyURL string,
	account *Account,
	sessionKey string,
) (*keptCodexWSSocket, error) {
	wsURL := buildCodexWSTransportURL(req.URL)
	wsHeaders := buildCodexWSTransportHeaders(req)

	dialCtx, cancel := context.WithTimeout(req.Context(), t.dialTimeout)
	defer cancel()

	wsConn, status, handshakeHeaders, err := t.dialer.Dial(dialCtx, wsURL, wsHeaders, proxyURL)
	recordCodexCookiesFromWSHeaders(account, wsURL, handshakeHeaders)
	if err != nil {
		if req.Context().Err() != nil {
			return nil, req.Context().Err()
		}
		// Auth/rate-limit/5xx statuses are account or transient upstream states;
		// non-WS refusals (400/404/405/network) shun WS briefly for this account.
		if status != http.StatusUnauthorized && status != http.StatusForbidden && status != http.StatusTooManyRequests && status < 500 {
			t.noteDialRefused(account.ID)
		}
		logOpenAIWSModeInfo("codex_ws_transport_dial_fallback account_id=%d status=%d cause=%s", account.ID, status, truncateOpenAIWSLogValue(err.Error(), openAIWSLogValueMaxLen))
		return nil, errCodexWSFallBackHTTP
	}

	recordOpenAIWSUpstreamMessageLimit(account.ID, handshakeHeaders)
	connID := fmt.Sprintf("codex_http_ws_%d_%d", account.ID, t.seqGen.Add(1))
	wrapped := newOpenAIWSConn(connID, account.ID, wsConn, handshakeHeaders)
	return &keptCodexWSSocket{
		key:              sessionKey,
		accountID:        account.ID,
		conn:             wrapped,
		handshakeHeaders: filterCodexWSHandshakeResponseHeaders(handshakeHeaders),
		openedAt:         t.nowFunc(),
		lastUsedAt:       t.nowFunc(),
	}, nil
}

func (t *openAICodexWSTransport) runTurn(
	req *http.Request,
	account *Account,
	kept *keptCodexWSSocket,
	reqBytes int,
	msg []byte,
	shape *codexWSTurnShape,
	reused bool,
	isDelta bool,
	missReason string,
	missDetail string,
) (*http.Response, error) {
	failBeforeOutput := func(err error) error {
		kept.abort()
		if req.Context().Err() != nil {
			return req.Context().Err()
		}
		if isOpenAIWSMessageTooBigError(err) {
			t.noteTooBig(account.ID, len(msg))
			logOpenAIWSModeInfo("codex_ws_transport_1009_fallback account_id=%d bytes=%d reused=%v", account.ID, len(msg), reused)
		}
		if reused {
			return errCodexWSRetryFresh
		}
		return errCodexWSFallBackHTTP
	}

	if err := kept.conn.writeJSONWithTimeout(req.Context(), json.RawMessage(msg), t.writeTimeout); err != nil {
		return nil, failBeforeOutput(err)
	}

	respHeader := kept.handshakeHeaders.Clone()
	if respHeader == nil {
		respHeader = make(http.Header)
	}
	respHeader.Set("Content-Type", "text/event-stream")
	respHeader.Set("Cache-Control", "no-cache")

	body := &codexWSSSEBody{
		ctx:         req.Context(),
		transport:   t,
		kept:        kept,
		shape:       shape,
		readTimeout: t.readTimeout,
	}

	for i := 0; i < openAICodexWSPreludeLimit; i++ {
		frame, readErr := kept.conn.readMessageWithContextTimeout(req.Context(), t.readTimeout)
		if readErr != nil {
			return nil, failBeforeOutput(readErr)
		}
		frame = bytes.TrimSpace(frame)
		if len(frame) == 0 || !json.Valid(frame) {
			continue
		}
		kind := strings.TrimSpace(gjson.GetBytes(frame, "type").String())
		if kind == "" || kind == "responsesapi.websocket_timing" {
			continue
		}

		switch kind {
		case "codex.rate_limits":
			applyCodexRateLimitEventHeaders(respHeader, frame)
		case "codex.response.metadata":
			gjson.GetBytes(frame, "headers").ForEach(func(k, v gjson.Result) bool {
				key := strings.TrimSpace(k.String())
				if key == "" {
					return true
				}
				val := strings.TrimSpace(v.String())
				if val == "" {
					return true
				}
				if strings.EqualFold(key, openAICodexTurnStateHeader) || respHeader.Get(key) == "" {
					respHeader.Set(key, val)
				}
				return true
			})
		case "error":
			if kept != nil && kept.key != "" && kept.lastResponseID != "" &&
				req.Context().Err() == nil && isOpenAIUpstreamCapacityShedEvent(frame) &&
				tryDrainAfterBareOverloadError(req.Context(), kept.conn, t.bareErrorDrainTimeout) {
				t.putKept(kept)
			} else {
				kept.closeNormally()
			}
			if synthResp, fallback := synthesizeCodexWSErrorHTTPResponse(req, respHeader, frame); !fallback && synthResp != nil {
				if !reused || isCodexWSAccountFailoverError(frame) {
					logOpenAIWSModeInfo(
						"codex_ws_transport_error account_id=%d reused=%v status=%d code=%s",
						account.ID,
						reused,
						synthResp.StatusCode,
						normalizeOpenAIWSLogValue(gjson.GetBytes(frame, "error.code").String()),
					)
					return synthResp, nil
				}
			}
			if reused {
				return nil, errCodexWSRetryFresh
			}
			return nil, errCodexWSFallBackHTTP
		}

		body.observeFrame(kind, frame)
		body.pending = append(body.pending, formatCodexWSSSEEvent(kind, frame)...)
		if kind != "codex.rate_limits" && kind != "codex.response.metadata" {
			break
		}
	}

	mode := "full"
	if isDelta {
		mode = "delta"
	}
	if missReason == "" {
		missReason = "none"
	}
	if missDetail != "" {
		logOpenAIWSModeInfo("codex_ws_transport_turn account_id=%d mode=%s reused_conn=%v miss=%s detail=%s req_bytes=%d ws_bytes=%d", account.ID, mode, reused, missReason, missDetail, reqBytes, len(msg))
	} else {
		logOpenAIWSModeInfo("codex_ws_transport_turn account_id=%d mode=%s reused_conn=%v miss=%s req_bytes=%d ws_bytes=%d", account.ID, mode, reused, missReason, reqBytes, len(msg))
	}

	return &http.Response{
		Status:        "200 OK",
		StatusCode:    http.StatusOK,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        respHeader,
		Body:          body,
		ContentLength: -1,
		Request:       req,
	}, nil
}

type codexWSSSEBody struct {
	ctx         context.Context
	transport   *openAICodexWSTransport
	kept        *keptCodexWSSocket
	shape       *codexWSTurnShape
	readTimeout time.Duration

	pending    []byte
	output     []codexWSItemDigest
	outputSigs []string
	sealed     []bool
	done       bool
	parked     bool
	closed     atomic.Bool
}

func (b *codexWSSSEBody) Read(p []byte) (int, error) {
	for len(b.pending) == 0 {
		if b.done {
			return 0, io.EOF
		}
		frame, err := b.kept.conn.readMessageWithContextTimeout(b.ctx, b.readTimeout)
		if err != nil {
			b.done = true
			b.kept.abort()
			if b.closed.Load() {
				return 0, io.ErrClosedPipe
			}
			if coderws.CloseStatus(err) == coderws.StatusNormalClosure {
				// Peer closed normally before emitting a terminal response event
				// (response.completed/failed/incomplete/done); report truncation
				// instead of clean EOF so callers do not accept a cut stream.
				return 0, io.ErrUnexpectedEOF
			}
			return 0, fmt.Errorf("codex websocket stream read: %w", err)
		}
		frame = bytes.TrimSpace(frame)
		if len(frame) == 0 || !json.Valid(frame) {
			continue
		}
		kind := strings.TrimSpace(gjson.GetBytes(frame, "type").String())
		if kind == "" || kind == "responsesapi.websocket_timing" {
			continue
		}
		b.observeFrame(kind, frame)
		b.pending = append(b.pending, formatCodexWSSSEEvent(kind, frame)...)
	}
	n := copy(p, b.pending)
	b.pending = b.pending[n:]
	return n, nil
}

func (b *codexWSSSEBody) observeFrame(kind string, frame []byte) {
	switch kind {
	case "response.output_item.done":
		if b.shape != nil {
			item := gjson.GetBytes(frame, "item")
			if item.IsObject() {
				if digest, sig, ok := canonicalCodexWSItemHashFromRaw([]byte(item.Raw)); ok {
					b.output = append(b.output, digest)
					b.outputSigs = append(b.outputSigs, sig)
					b.sealed = append(b.sealed, strings.TrimSpace(item.Get("type").String()) == "reasoning")
				} else {
					b.shape = nil
				}
			}
		}
	case "response.completed":
		b.done = true
		respID := strings.TrimSpace(gjson.GetBytes(frame, "response.id").String())
		if b.shape != nil && len(b.output) == 0 {
			outArr := gjson.GetBytes(frame, "response.output")
			if outArr.IsArray() {
				outArr.ForEach(func(_, item gjson.Result) bool {
					if !item.IsObject() {
						b.shape = nil
						return false
					}
					digest, sig, ok := canonicalCodexWSItemHashFromRaw([]byte(item.Raw))
					if !ok {
						b.shape = nil
						return false
					}
					b.output = append(b.output, digest)
					b.outputSigs = append(b.outputSigs, sig)
					b.sealed = append(b.sealed, strings.TrimSpace(item.Get("type").String()) == "reasoning")
					return true
				})
			}
		}
		if b.kept != nil && b.kept.key != "" && respID != "" && b.shape != nil && b.ctx.Err() == nil {
			b.kept.lastResponseID = respID
			b.kept.fieldsHash = b.shape.fieldsHash
			b.kept.inputHashes = b.shape.itemHashes
			b.kept.inputSigs = b.shape.itemSigs
			b.kept.outputHashes = b.output
			b.kept.outputSigs = b.outputSigs
			b.kept.outputSealed = b.sealed
			b.parked = true
			b.transport.putKept(b.kept)
		} else if b.kept != nil {
			b.kept.closeNormally()
		}
	case "response.failed":
		b.done = true
		if b.kept != nil {
			if b.kept.key != "" && b.kept.lastResponseID != "" && b.ctx.Err() == nil &&
				isOpenAIUpstreamCapacityShedEvent(frame) &&
				b.kept.conn != nil && !b.kept.conn.isClosed() && !b.kept.conn.isUnusable() {
				b.parked = true
				b.transport.putKept(b.kept)
			} else {
				b.kept.closeNormally()
			}
		}
	case "response.incomplete", "response.done", "error":
		b.done = true
		if b.kept != nil {
			b.kept.closeNormally()
		}
	}
}

func (b *codexWSSSEBody) Close() error {
	b.closed.Store(true)
	if !b.done && !b.parked && b.kept != nil {
		b.kept.abort()
	}
	return nil
}

func readReplayableCodexRequestBody(req *http.Request) ([]byte, bool) {
	if req == nil {
		return nil, false
	}
	if req.GetBody != nil {
		rc, err := req.GetBody()
		if err != nil {
			return nil, false
		}
		defer func() { _ = rc.Close() }()
		body, err := io.ReadAll(io.LimitReader(rc, openAICodexWSMaxBodyBytes+1))
		if err != nil || len(body) == 0 || len(body) > openAICodexWSMaxBodyBytes {
			return nil, false
		}
		return body, true
	}
	if req.Body == nil || req.Body == http.NoBody {
		return nil, false
	}
	body, err := io.ReadAll(io.LimitReader(req.Body, openAICodexWSMaxBodyBytes+1))
	_ = req.Body.Close()
	if err != nil {
		return nil, false
	}
	// Restore request body unconditionally so HTTP fallback receives intact bytes.
	req.Body = io.NopCloser(bytes.NewReader(body))
	req.ContentLength = int64(len(body))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(body)), nil
	}
	if len(body) == 0 || len(body) > openAICodexWSMaxBodyBytes {
		return nil, false
	}
	return body, true
}

func buildCodexWSTransportURL(u *url.URL) string {
	cloned := *u
	switch strings.ToLower(cloned.Scheme) {
	case "https":
		cloned.Scheme = "wss"
	case "http":
		cloned.Scheme = "ws"
	}
	return cloned.String()
}

func buildCodexWSTransportHeaders(req *http.Request) http.Header {
	h := make(http.Header, len(req.Header)+1)
	for k, vs := range req.Header {
		canon := http.CanonicalHeaderKey(k)
		switch canon {
		case "Content-Type", "Content-Length", "Content-Encoding",
			"Accept", "Accept-Encoding",
			"X-Idempotency-Key", "Idempotency-Key",
			"X-Codex-Turn-State", "X-Openai-Internal-Codex-Responses-Lite",
			"Host", "Openai-Beta",
			"Connection", "Upgrade", "Keep-Alive", "Proxy-Connection", "Transfer-Encoding", "Te", "Trailer":
			continue
		}
		if strings.HasPrefix(canon, "Sec-Websocket-") {
			continue
		}
		copied := make([]string, len(vs))
		copy(copied, vs)
		h[k] = copied
	}
	h.Set("OpenAI-Beta", openAICodexWSBetaHeader)
	return h
}

func filterCodexWSHandshakeResponseHeaders(hs http.Header) http.Header {
	out := make(http.Header, len(hs))
	for k, vs := range hs {
		canon := http.CanonicalHeaderKey(k)
		switch canon {
		case "Connection", "Upgrade", "Content-Length", "Content-Type", "Set-Cookie":
			continue
		}
		if strings.HasPrefix(canon, "Sec-Websocket-") {
			continue
		}
		copied := make([]string, len(vs))
		copy(copied, vs)
		out[k] = copied
	}
	return out
}

// attachCodexWSHeaderClientMetadata splices Codex WS client_metadata fields in
// place so every other byte of body (instructions, tools, input, key order, and
// literal '<', '>', '&') stays byte-for-byte identical for prompt caching.
func attachCodexWSHeaderClientMetadata(body []byte, headers http.Header) []byte {
	turnState := strings.TrimSpace(headers.Get(openAIWSTurnStateHeader))
	lite := strings.EqualFold(strings.TrimSpace(headers.Get(responsesLiteHeader)), "true")
	if turnState == "" && !lite {
		return body
	}
	out := body
	if turnState != "" {
		if updated, err := sjson.SetBytes(out, "client_metadata."+openAICodexTurnStateHeader, turnState); err == nil {
			out = updated
		}
	}
	if lite && !gjson.GetBytes(out, "client_metadata."+responsesLiteWSMetadataKey).Exists() {
		if updated, err := sjson.SetBytes(out, "client_metadata."+responsesLiteWSMetadataKey, "true"); err == nil {
			out = updated
		}
	}
	return out
}

func wrapCodexWSCreateMessage(body []byte) []byte {
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) < 2 || trimmed[0] != '{' {
		return trimmed
	}
	rest := bytes.TrimSpace(trimmed[1:])
	out := make([]byte, 0, len(trimmed)+32)
	out = append(out, `{"type":"response.create"`...)
	if len(rest) > 0 && rest[0] != '}' {
		out = append(out, ',')
	}
	return append(out, rest...)
}

func resolveCodexWSTransportSessionKey(accountID int64, headers http.Header, body []byte, subagentHint string) string {
	if accountID <= 0 {
		return ""
	}
	turnMetaRaw := strings.TrimSpace(headers.Get(openAIWSTurnMetadataHeader))
	if turnMetaRaw == "" && len(body) > 0 {
		turnMetaRaw = strings.TrimSpace(gjson.GetBytes(body, "client_metadata."+openAIWSTurnMetadataHeader).String())
	}
	meta, _ := parseCodexTurnMetadata(turnMetaRaw)

	// Align with openai_ws_execution_scope.go: prefer per-thread identity so
	// parent turns, subagents, and memory/guardian requests sharing session_id
	// never evict each other's kept WebSocket socket.
	threadID := strings.TrimSpace(headers.Get(openAIWSThreadIDHeader))
	if threadID == "" {
		threadID = meta.ThreadID
	}
	if threadID == "" {
		if window := strings.TrimSpace(headers.Get(openAIWSWindowIDHeader)); window != "" {
			if id, _, _ := strings.Cut(window, ":"); strings.TrimSpace(id) != "" {
				threadID = strings.TrimSpace(id)
			}
		}
	}
	if threadID == "" && len(body) > 0 {
		threadID = strings.TrimSpace(gjson.GetBytes(body, "client_metadata.thread_id").String())
	}

	lane := ""
	switch meta.RequestKind {
	case "", openAIWSRequestKindTurn, openAIWSRequestKindPrewarm, openAIWSRequestKindCompaction:
		subagent := strings.ToLower(strings.TrimSpace(subagentHint))
		if subagent == "" {
			subagent = strings.ToLower(strings.TrimSpace(headers.Get(openAISubagentHeader)))
		}
		if subagent == "" && turnMetaRaw != "" {
			subagent = strings.ToLower(strings.TrimSpace(codexSubagentKindFromMetadata(turnMetaRaw)))
		}
		if subagent == "" && len(body) > 0 {
			subagent = strings.ToLower(strings.TrimSpace(gjson.GetBytes(body, "client_metadata."+openAISubagentHeader).String()))
		}
		if subagent != "" {
			lane = "subagent=" + subagent
		}
	default:
		lane = "kind=" + meta.RequestKind
	}

	identity := ""
	if threadID != "" {
		identity = "t:" + threadID
	} else {
		id := strings.TrimSpace(headers.Get("session-id"))
		if id == "" {
			id = strings.TrimSpace(headers.Get("session_id"))
		}
		if id == "" {
			id = strings.TrimSpace(headers.Get("conversation_id"))
		}
		if id == "" && len(body) > 0 {
			id = strings.TrimSpace(gjson.GetBytes(body, "prompt_cache_key").String())
		}
		if id == "" {
			return ""
		}
		identity = "s:" + id
	}
	if lane != "" {
		identity += "|" + lane
	}
	return strconv.FormatInt(accountID, 10) + "\x00" + identity
}

// tryDrainAfterBareOverloadError drains an optional trailing response.failed
// frame after a bare overload error frame before parking the socket for reuse.
// It uses the background readerLoop channel so timing out never aborts the
// underlying WebSocket connection.
func tryDrainAfterBareOverloadError(ctx context.Context, conn *openAIWSConn, timeout time.Duration) bool {
	if conn == nil || conn.isClosed() || conn.isUnusable() || !conn.hasReaderLoop() {
		return false
	}
	if timeout <= 0 {
		timeout = openAICodexWSBareErrorDrainTimeout
	}
	timer := time.NewTimer(timeout)
	defer func() {
		if !timer.Stop() {
			select {
			case <-timer.C:
			default:
			}
		}
	}()
	for range 8 {
		select {
		case payload, ok := <-conn.readerLoopResults:
			if !ok {
				return false
			}
			trimmed := bytes.TrimSpace(payload)
			if len(trimmed) == 0 {
				continue
			}
			switch strings.TrimSpace(gjson.GetBytes(trimmed, "type").String()) {
			case "responsesapi.websocket_timing", "codex.rate_limits", "codex.response.metadata":
				continue
			case "response.failed":
				clean, _ := drainIdleCodexWSTelemetry(conn)
				return clean
			default:
				return false
			}
		case <-timer.C:
			clean, _ := drainIdleCodexWSTelemetry(conn)
			return clean
		case <-ctx.Done():
			return false
		}
	}
	return false
}

func computeCodexWSTurnShape(body []byte) (*codexWSTurnShape, bool) {
	var payload map[string]any
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if err := dec.Decode(&payload); err != nil || len(payload) == 0 {
		return nil, false
	}
	rawInput, ok := payload["input"]
	if !ok {
		return nil, false
	}
	items, ok := rawInput.([]any)
	if !ok || len(items) == 0 {
		return nil, false
	}

	keys := make([]string, 0, len(payload))
	for k := range payload {
		switch k {
		case "type", "input", "previous_response_id", "client_metadata", "stream_options", "generate":
			continue
		default:
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	h := sha256.New()
	for _, k := range keys {
		encoded, err := json.Marshal(payload[k])
		if err != nil {
			return nil, false
		}
		_, _ = h.Write([]byte(k))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write(encoded)
		_, _ = h.Write([]byte{0})
	}
	var fieldsHash [32]byte
	copy(fieldsHash[:], h.Sum(nil))

	itemHashes := make([]codexWSItemDigest, len(items))
	itemSigs := make([]string, len(items))
	for i, it := range items {
		digest, sig, itemOK := canonicalCodexWSItemHashFromAny(it)
		if !itemOK {
			return nil, false
		}
		itemHashes[i] = digest
		itemSigs[i] = sig
	}
	return &codexWSTurnShape{
		fieldsHash: fieldsHash,
		payloadMap: payload,
		items:      items,
		itemHashes: itemHashes,
		itemSigs:   itemSigs,
	}, true
}

func buildCodexWSDeltaMessage(kept *keptCodexWSSocket, shape *codexWSTurnShape) ([]byte, string, string) {
	if kept == nil || shape == nil || kept.lastResponseID == "" {
		return nil, "no_prev_id", ""
	}
	if kept.fieldsHash != shape.fieldsHash {
		return nil, "fields", ""
	}
	suffixStart, matched, detail := matchCodexWSDeltaPrefix(
		kept.inputHashes,
		kept.inputSigs,
		kept.outputHashes,
		kept.outputSigs,
		kept.outputSealed,
		shape.itemHashes,
		shape.itemSigs,
	)
	if !matched || suffixStart >= len(shape.items) {
		return nil, "prefix", detail
	}
	delta := make(map[string]any, len(shape.payloadMap)+2)
	for k, v := range shape.payloadMap {
		delta[k] = v
	}
	delta["type"] = "response.create"
	delta["previous_response_id"] = kept.lastResponseID
	delta["input"] = shape.items[suffixStart:]
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(delta); err != nil {
		return nil, "marshal", ""
	}
	encoded := bytes.TrimSuffix(buf.Bytes(), []byte{'\n'})
	return encoded, "", ""
}

func codexWSSigAt(sigs []string, idx int) string {
	if idx >= 0 && idx < len(sigs) && sigs[idx] != "" {
		return sigs[idx]
	}
	return "?"
}

func matchCodexWSDeltaPrefix(
	prevInput []codexWSItemDigest,
	prevInputSigs []string,
	prevOutput []codexWSItemDigest,
	prevOutputSigs []string,
	prevOutputSealed []bool,
	curr []codexWSItemDigest,
	currSigs []string,
) (int, bool, string) {
	if len(curr) <= len(prevInput) {
		return 0, false, fmt.Sprintf("len:%d+%d/%d", len(prevInput), len(prevOutput), len(curr))
	}
	for i := range prevInput {
		if curr[i] != prevInput[i] {
			return 0, false, fmt.Sprintf("in:%d/%d:%s->%s", i, len(prevInput), codexWSSigAt(prevInputSigs, i), codexWSSigAt(currSigs, i))
		}
	}
	pos := len(prevInput)
	for i, outDigest := range prevOutput {
		if pos < len(curr) && curr[pos] == outDigest {
			pos++
			continue
		}
		if i < len(prevOutputSealed) && prevOutputSealed[i] {
			if pos < len(curr) && strings.HasPrefix(codexWSSigAt(currSigs, pos), "reasoning[") {
				pos++
			}
			continue
		}
		currSig := "eof"
		if pos < len(curr) {
			currSig = codexWSSigAt(currSigs, pos)
		}
		return 0, false, fmt.Sprintf("out:%d/%d:%s->%s", i, len(prevOutput), codexWSSigAt(prevOutputSigs, i), currSig)
	}
	if pos >= len(curr) {
		return pos, false, fmt.Sprintf("no_new:%d+%d/%d", len(prevInput), len(prevOutput), len(curr))
	}
	return pos, true, ""
}

func canonicalCodexWSItemHashFromRaw(raw []byte) (codexWSItemDigest, string, bool) {
	if len(raw) == 0 {
		return codexWSItemDigest{}, "", false
	}
	var decoded any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&decoded); err != nil {
		return codexWSItemDigest{}, "", false
	}
	return canonicalCodexWSItemHashFromAny(decoded)
}

func canonicalCodexWSItemHashFromAny(v any) (codexWSItemDigest, string, bool) {
	b, err := json.Marshal(v)
	if err != nil {
		return codexWSItemDigest{}, "", false
	}
	var copied any
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	if err := dec.Decode(&copied); err != nil {
		return codexWSItemDigest{}, "", false
	}
	m, ok := copied.(map[string]any)
	if !ok {
		return codexWSItemDigest{}, "", false
	}
	delete(m, "id")
	delete(m, "status")
	delete(m, "metadata")
	delete(m, "internal_chat_message_metadata_passthrough")
	itemType := strings.TrimSpace(firstNonEmptyString(m["type"]))
	if itemType == "reasoning" {
		// normalizeOpenAIResponsesReasoningContentReplay strips reasoning.content on replay.
		delete(m, "content")
	}
	cleaned, _ := stripCodexWSVolatileItemFields(m).(map[string]any)
	canonicalBytes, err := json.Marshal(cleaned)
	if err != nil {
		return codexWSItemDigest{}, "", false
	}
	keys := make([]string, 0, len(cleaned))
	for k := range cleaned {
		if k != "type" {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	if itemType == "" {
		itemType = "?"
	}
	return sha256.Sum256(canonicalBytes), itemType + "[" + strings.Join(keys, ",") + "]", true
}

func stripCodexWSVolatileItemFields(v any) any {
	switch x := v.(type) {
	case map[string]any:
		for k, e := range x {
			if k == "annotations" || k == "logprobs" || e == nil {
				delete(x, k)
				continue
			}
			if list, ok := e.([]any); ok && len(list) == 0 {
				delete(x, k)
				continue
			}
			x[k] = stripCodexWSVolatileItemFields(e)
		}
		return x
	case []any:
		for i, e := range x {
			x[i] = stripCodexWSVolatileItemFields(e)
		}
		return x
	default:
		return v
	}
}

// applyCodexRateLimitEventHeaders mirrors a WS codex.rate_limits frame into
// x-codex-* response headers so Sub2API's existing HTTP rate-limit snapshot
// pipeline updates 5h/7d usage transparently.
func applyCodexRateLimitEventHeaders(h http.Header, frame []byte) {
	ev := gjson.ParseBytes(frame)
	name := strings.TrimSpace(ev.Get("metered_limit_name").String())
	if name == "" {
		name = strings.TrimSpace(ev.Get("limit_name").String())
	}
	name = strings.ReplaceAll(strings.ToLower(name), "_", "-")
	if name == "" {
		name = "codex"
	}
	set := func(k, v string) {
		if v != "" {
			h.Set(k, v)
		}
	}
	num := func(r gjson.Result) string {
		if !r.Exists() || r.Type != gjson.Number {
			return ""
		}
		return strconv.FormatFloat(r.Float(), 'f', -1, 64)
	}
	nowUnix := time.Now().Unix()
	if p := ev.Get("plan_type").String(); p != "" {
		set("x-codex-plan-type", p)
	}
	for _, which := range []string{"primary", "secondary"} {
		w := ev.Get("rate_limits." + which)
		if !w.IsObject() {
			continue
		}
		pre := "x-" + name + "-" + which + "-"
		set(pre+"used-percent", num(w.Get("used_percent")))
		set(pre+"window-minutes", num(w.Get("window_minutes")))
		set(pre+"reset-at", num(w.Get("reset_at")))
		if ras := num(w.Get("reset_after_seconds")); ras != "" {
			set(pre+"reset-after-seconds", ras)
		} else if ra := w.Get("reset_at"); ra.Exists() && ra.Type == gjson.Number {
			delta := ra.Int() - nowUnix
			if delta < 0 {
				delta = 0
			}
			set(pre+"reset-after-seconds", strconv.FormatInt(delta, 10))
		}
	}
}

func isCodexWSAccountFailoverError(frame []byte) bool {
	switch strings.ToLower(strings.TrimSpace(gjson.GetBytes(frame, "error.code").String())) {
	case "server_is_overloaded", "slow_down", "rate_limit_exceeded", "usage_limit_reached":
		return true
	default:
		return false
	}
}

func synthesizeCodexWSErrorHTTPResponse(req *http.Request, header http.Header, frame []byte) (*http.Response, bool) {
	code := strings.TrimSpace(gjson.GetBytes(frame, "error.code").String())
	if code == "websocket_connection_limit_reached" {
		return nil, true
	}
	status := 0
	for _, path := range []string{"status", "status_code", "error.status", "error.status_code"} {
		if v := int(gjson.GetBytes(frame, path).Int()); v >= 400 && v <= 599 {
			status = v
			break
		}
	}
	if status == 0 {
		switch strings.ToLower(code) {
		case "server_is_overloaded", "slow_down":
			status = http.StatusServiceUnavailable
		case "rate_limit_exceeded", "usage_limit_reached":
			status = http.StatusTooManyRequests
		case "invalid_encrypted_content":
			status = http.StatusBadRequest
		default:
			return nil, true
		}
	}
	h := header.Clone()
	for _, path := range []string{"headers", "error.headers"} {
		gjson.GetBytes(frame, path).ForEach(func(k, v gjson.Result) bool {
			if key := strings.TrimSpace(k.String()); key != "" {
				h.Set(key, v.String())
			}
			return true
		})
	}
	h.Set("Content-Type", "application/json")
	var bodyBytes []byte
	if e := gjson.GetBytes(frame, "error"); e.IsObject() {
		bodyBytes = []byte(`{"error":` + e.Raw + `}`)
	} else {
		bodyBytes = frame
	}
	return &http.Response{
		Status:        fmt.Sprintf("%d %s", status, http.StatusText(status)),
		StatusCode:    status,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        h,
		Body:          io.NopCloser(bytes.NewReader(bodyBytes)),
		ContentLength: int64(len(bodyBytes)),
		Request:       req,
	}, false
}

func formatCodexWSSSEEvent(kind string, frame []byte) []byte {
	if bytes.ContainsAny(frame, "\r\n") {
		var compacted bytes.Buffer
		if json.Compact(&compacted, frame) == nil {
			frame = compacted.Bytes()
		}
	}
	out := make([]byte, 0, len(kind)+len(frame)+18)
	if kind != "" {
		out = append(out, "event: "...)
		out = append(out, kind...)
		out = append(out, '\n')
	}
	out = append(out, "data: "...)
	out = append(out, frame...)
	return append(out, "\n\n"...)
}

func isOpenAIWSMessageTooBigError(err error) bool {
	if err == nil {
		return false
	}
	if coderws.CloseStatus(err) == coderws.StatusMessageTooBig {
		return true
	}
	var closeErr coderws.CloseError
	if errors.As(err, &closeErr) && closeErr.Code == coderws.StatusMessageTooBig {
		return true
	}
	lower := strings.ToLower(err.Error())
	return strings.Contains(lower, "message too big") || strings.Contains(lower, "statusmessagetoobig") || strings.Contains(lower, "1009")
}
