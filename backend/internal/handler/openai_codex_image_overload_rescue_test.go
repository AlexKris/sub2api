//go:build unit

package handler

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/service"
	coderws "github.com/coder/websocket"
	"github.com/gin-gonic/gin"
	"github.com/klauspost/compress/zstd"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

type imageOverloadRescueUpstream struct {
	service.HTTPUpstream
	mu         sync.Mutex
	accountIDs []int64
	bodies     [][]byte
	onRequest  func(attempt int, accountID int64, body []byte) *http.Response
}

func (u *imageOverloadRescueUpstream) Do(req *http.Request, _ string, accountID int64, _ int) (*http.Response, error) {
	bodyBytes, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	if req.Header.Get("Content-Encoding") == "zstd" && len(bodyBytes) > 0 {
		if dec, decErr := zstd.NewReader(nil); decErr == nil {
			if decoded, err := dec.DecodeAll(bodyBytes, nil); err == nil {
				bodyBytes = decoded
			}
			dec.Close()
		}
	}
	u.mu.Lock()
	attempt := len(u.bodies) + 1
	u.accountIDs = append(u.accountIDs, accountID)
	u.bodies = append(u.bodies, bodyBytes)
	fn := u.onRequest
	u.mu.Unlock()
	if fn != nil {
		return fn(attempt, accountID, bodyBytes), nil
	}
	return astra200(), nil
}

func makeHandlerTestBulkyPNGDataURL(t *testing.T, w, h int) string {
	t.Helper()
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetNRGBA(x, y, color.NRGBA{
				R: uint8((x*7 + y*13) % 256),
				G: uint8((x*17 + y*3) % 256),
				B: uint8((x*29 + y*11) % 256),
				A: 255,
			})
		}
	}
	var buf bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.NoCompression}
	require.NoError(t, enc.Encode(&buf, img))
	require.Greater(t, buf.Len(), 160*1024)
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func makeRescueMultiTurnHTTPBody(imgURL, encryptedContent string) string {
	return fmt.Sprintf(
		`{"model":"gpt-5.4","stream":false,"input":[`+
			`{"type":"message","role":"user","content":[{"type":"input_text","text":"read table"},{"type":"input_image","image_url":%q}]},`+
			`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"checked"}],"encrypted_content":%q},`+
			`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"read 14 rows"}]},`+
			`{"type":"function_call","call_id":"call_1","name":"run_skill","arguments":"{}"},`+
			`{"type":"function_call_output","call_id":"call_1","output":"skill text output"}`+
			`]}`,
		imgURL,
		encryptedContent,
	)
}

func TestOpenAIGatewayHandlerResponses_HistoricalImageOverloadRescue_Pass1AfterPass0(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	sink, restoreLog := captureHandlerStructuredLog(t)
	defer restoreLog()

	const encrypted = "gAAAAABnExactEncryptedBlob+/=987654"
	const imgURL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
	reqBody := makeRescueMultiTurnHTTPBody(imgURL, encrypted)

	upstream := &imageOverloadRescueUpstream{
		onRequest: func(_ int, _ int64, body []byte) *http.Response {
			// Vision pool rejects any payload carrying input_image with 503; pure-text pool succeeds.
			if bytes.Contains(body, []byte("input_image")) {
				return capacityShedHTTPOverloadResponse("315")
			}
			return astra200()
		},
	}
	handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
	handler.cfg.Gateway.CodexImageOverloadRescueEnabled = true

	c, rec := newAstraProFailoverContext(t, reqBody)
	handler.Responses(c)

	require.Equal(t, http.StatusOK, rec.Code)
	// Pass 0 tries all 2 accounts with original image -> RetryPoolPass enters passCount=1 -> attempt 3 strips & succeeds.
	require.Len(t, upstream.bodies, 3)
	require.Equal(t, []int64{1, 2, 1}, upstream.accountIDs)
	for i := 0; i < 2; i++ {
		require.Contains(t, string(upstream.bodies[i]), "input_image", "attempt %d (Pass 0) must preserve original image", i+1)
		require.Contains(t, string(upstream.bodies[i]), imgURL, "attempt %d must keep exact image_url", i+1)
	}
	require.NotContains(t, string(upstream.bodies[2]), "input_image", "attempt 3 (Pass 1) must strip historical image")
	require.Contains(t, string(upstream.bodies[2]), "earlier image omitted")
	require.Contains(t, string(upstream.bodies[2]), encrypted, "encrypted_content must stay intact")
	require.True(t, sink.ContainsMessageAtLevel("codex_image_overload_rescue path=http stripped_images=1", "info"))
	require.True(t, sink.ContainsMessageAtLevel("pass=1", "info"))
}

func TestOpenAIGatewayHandlerResponses_HistoricalImageOverloadRescue_DisabledByConfig(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	const imgURL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
	reqBody := makeRescueMultiTurnHTTPBody(imgURL, "enc_disabled")

	upstream := &imageOverloadRescueUpstream{
		onRequest: func(_ int, _ int64, body []byte) *http.Response {
			if bytes.Contains(body, []byte("input_image")) {
				return capacityShedHTTPOverloadResponse("315")
			}
			return astra200()
		},
	}
	handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
	handler.cfg.Gateway.CodexImageOverloadRescueEnabled = false

	c, rec := newAstraProFailoverContext(t, reqBody)
	handler.Responses(c)

	require.Equal(t, http.StatusServiceUnavailable, rec.Code)
	require.Len(t, upstream.bodies, maxTransientCapacitySwitches+1)
	for i, body := range upstream.bodies {
		require.Contains(t, string(body), "input_image", "attempt %d must never strip when rescue toggle is disabled", i+1)
	}
}

func TestOpenAIGatewayHandlerResponses_HistoricalImageOverloadRescue_SlowPass1EarlyTriggerAnd150sGrace(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	var clockMu sync.Mutex
	now := time.Date(2026, 12, 9, 18, 0, 0, 0, time.UTC)
	origNow := transientCapacityNowFunc
	transientCapacityNowFunc = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	}
	t.Cleanup(func() { transientCapacityNowFunc = origNow })
	advanceClock := func(d time.Duration) {
		clockMu.Lock()
		now = now.Add(d)
		clockMu.Unlock()
	}

	const imgURL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
	reqBody := makeRescueMultiTurnHTTPBody(imgURL, "enc_grace")

	t.Run("slow_pass0_triggers_early_after_3_distinct_accounts_at_45s", func(t *testing.T) {
		clockMu.Lock()
		now = time.Date(2026, 12, 9, 17, 30, 0, 0, time.UTC)
		clockMu.Unlock()

		fourAccounts := make([]service.Account, 0, 4)
		for i := 1; i <= 4; i++ {
			fourAccounts = append(fourAccounts, service.Account{
				ID:            int64(i),
				Name:          fmt.Sprintf("slow-pass0-acct-%d", i),
				Platform:      service.PlatformOpenAI,
				Type:          service.AccountTypeOAuth,
				Status:        service.StatusActive,
				Schedulable:   true,
				Priority:      i - 1,
				Credentials:   map[string]any{"access_token": fmt.Sprintf("token-%d", i)},
				AccountGroups: []service.AccountGroup{{AccountID: int64(i), GroupID: 3132}},
			})
		}

		upstream := &imageOverloadRescueUpstream{
			onRequest: func(attempt int, _ int64, body []byte) *http.Response {
				switch attempt {
				case 1:
					// Account 1 fails at t=0.
					return capacityShedHTTPOverloadResponse("315")
				case 2:
					// Account 2 fails at t=+46s: elapsed>=45s, but only 2 distinct accounts -> must NOT strip yet.
					advanceClock(46 * time.Second)
					return capacityShedHTTPOverloadResponse("315")
				case 3:
					// Account 3 fails at t=+46s: 3 distinct accounts && elapsed>=45s -> triggers Pass 0 early rescue!
					return capacityShedHTTPOverloadResponse("315")
				default:
					if !bytes.Contains(body, []byte("input_image")) {
						return astra200()
					}
					return capacityShedHTTPOverloadResponse("315")
				}
			},
		}
		handler := newStickyOpenAIResponsesTestHandler(t, &dynamicSchedulableAccountRepo{accounts: fourAccounts}, nil, upstream)
		handler.cfg.Gateway.CodexImageOverloadRescueEnabled = true

		c, rec := newAstraProFailoverContext(t, reqBody)
		handler.Responses(c)

		require.Equal(t, http.StatusOK, rec.Code)
		require.Equal(t, []int64{1, 2, 3, 4}, upstream.accountIDs)
		require.Contains(t, string(upstream.bodies[0]), "input_image")
		require.Contains(t, string(upstream.bodies[1]), "input_image")
		require.Contains(t, string(upstream.bodies[2]), "input_image", "only 2 failed accounts before attempt 3 must keep original image")
		require.NotContains(t, string(upstream.bodies[3]), "input_image", "3 distinct failed accounts at >=45s in Pass 0 must strip before attempt 4")
	})

	t.Run("pass1_triggers_and_succeeds_at_130s_within_150s_grace", func(t *testing.T) {
		clockMu.Lock()
		now = time.Date(2026, 12, 9, 18, 0, 0, 0, time.UTC)
		clockMu.Unlock()

		upstream := &imageOverloadRescueUpstream{
			onRequest: func(attempt int, _ int64, body []byte) *http.Response {
				switch attempt {
				case 1:
					// Pass 0 account 1 fails at t=0 -> startedAt set.
					return capacityShedHTTPOverloadResponse("315")
				case 2:
					// Pass 0 finishes at t=+65s (2-account pool: <3 failed accounts in Pass 0) -> RetryPoolPass enters passCount=1 -> triggers rescue!
					advanceClock(65 * time.Second)
					return capacityShedHTTPOverloadResponse("315")
				case 3:
					// Stripped attempt 3 fails at t=+130s (>120s base cap, <150s rescue grace) -> must keep going!
					advanceClock(65 * time.Second)
					return capacityShedHTTPOverloadResponse("315")
				default:
					if !bytes.Contains(body, []byte("input_image")) {
						return astra200()
					}
					return capacityShedHTTPOverloadResponse("315")
				}
			},
		}
		handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
		handler.cfg.Gateway.CodexImageOverloadRescueEnabled = true

		c, rec := newAstraProFailoverContext(t, reqBody)
		handler.Responses(c)

		require.Equal(t, http.StatusOK, rec.Code)
		require.Len(t, upstream.bodies, 4)
		require.Contains(t, string(upstream.bodies[0]), "input_image")
		require.Contains(t, string(upstream.bodies[1]), "input_image")
		require.NotContains(t, string(upstream.bodies[2]), "input_image", "passCount==1 must strip before attempt 3")
		require.NotContains(t, string(upstream.bodies[3]), "input_image", "attempt 4 at 130s must succeed within 150s rescue grace")
	})

	t.Run("stops_cleanly_at_150s_rescue_cap", func(t *testing.T) {
		clockMu.Lock()
		now = time.Date(2026, 12, 9, 19, 0, 0, 0, time.UTC)
		clockMu.Unlock()

		upstream := &imageOverloadRescueUpstream{
			onRequest: func(attempt int, _ int64, _ []byte) *http.Response {
				switch attempt {
				case 2:
					advanceClock(65 * time.Second) // t=65s -> triggers rescue entering pass 1
				case 3:
					advanceClock(85 * time.Second) // t=150s -> hits 150s hard cap
				}
				return capacityShedHTTPOverloadResponse("315")
			},
		}
		handler := newOpenAIResponsesFailoverTestHandler(t, upstream)
		handler.cfg.Gateway.CodexImageOverloadRescueEnabled = true

		c, rec := newAstraProFailoverContext(t, reqBody)
		handler.Responses(c)

		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
		require.Len(t, upstream.bodies, 3, "must stop once 150s rescue cap is reached")
		require.NotContains(t, string(upstream.bodies[2]), "input_image")
	})
}

func TestResponsesWebSocket_InTurnFailover_HistoricalImageOverloadRescueAndSingleFit(t *testing.T) {
	gin.SetMode(gin.TestMode)

	origDelays := transientCapacityPoolPassDelays
	transientCapacityPoolPassDelays = [...]time.Duration{time.Millisecond, time.Millisecond, time.Millisecond}
	t.Cleanup(func() { transientCapacityPoolPassDelays = origDelays })

	sink, restoreLog := captureHandlerStructuredLog(t)
	defer restoreLog()

	const (
		overloadedEvent = `{"type":"response.failed","response":{"id":"resp_503","status":"failed","error":{"type":"server_error","code":"server_is_overloaded","message":"Our servers are currently overloaded. Please try again later."}}}`
		encryptedBlob   = "gAAAAABnWSExactEncryptedBlob+/=112233"
	)

	var (
		mu              sync.Mutex
		turn1Attempts   int
		turn2Payloads   [][]byte
		turn2AccountIDs []int64
	)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var acctID int64
		_, _ = fmt.Sscanf(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer oauth-tok-"), "%d", &acctID)

		conn, err := coderws.Accept(w, r, &coderws.AcceptOptions{CompressionMode: coderws.CompressionContextTakeover})
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		conn.SetReadLimit(16 << 20)

		for {
			_, payload, readErr := conn.Read(r.Context())
			if readErr != nil {
				return
			}
			isTurn2 := strings.Contains(string(payload), "skill-turn2-text-output")

			mu.Lock()
			var reply string
			if !isTurn2 {
				turn1Attempts++
				if turn1Attempts == 1 {
					// Fail Turn 1 once on Account 1 so we also assert Turn 1 WS failover fits image only once.
					reply = overloadedEvent
				} else {
					reply = fmt.Sprintf(
						`{"type":"response.completed","response":{"id":"resp_ws_t1","model":"gpt-5.4","output":[`+
							`{"type":"reasoning","id":"rs_ws_1","summary":[{"type":"summary_text","text":"s"}],"encrypted_content":%q},`+
							`{"type":"function_call","call_id":"call_ws_1","name":"run_skill","arguments":"{}"}`+
							`],"usage":{"input_tokens":10,"output_tokens":5}}}`,
						encryptedBlob,
					)
				}
			} else {
				turn2Payloads = append(turn2Payloads, append([]byte(nil), payload...))
				turn2AccountIDs = append(turn2AccountIDs, acctID)
				// Attempt 1 (incremental frame on Account 2) fails with 503 -> triggers in_turn_failover.
				// Subsequent failover attempts carry full history; reject any carrying input_image with 503.
				if len(turn2Payloads) == 1 || bytes.Contains(payload, []byte("input_image")) {
					reply = overloadedEvent
				} else {
					reply = `{"type":"response.completed","response":{"id":"resp_ws_t2_rescued","model":"gpt-5.4","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"rescued ok"}]}],"usage":{"input_tokens":4,"output_tokens":2}}}`
				}
			}
			mu.Unlock()

			if writeErr := conn.Write(r.Context(), coderws.MessageText, []byte(reply)); writeErr != nil {
				return
			}
		}
	}))
	defer upstream.Close()

	wsURL := newOAuthWSPreemptionTestServer(t, makeOAuthWSPreemptionAccounts(2), "ws"+strings.TrimPrefix(upstream.URL, "http"), false)
	client := dialWSWithSessionHeaders(t, wsURL, "sess-ws-img-rescue", "thread-ws-img-rescue")
	client.SetReadLimit(16 << 20)

	// Turn 1: send a bulky >160KB PNG screenshot so codex_image_fit runs on Turn 1.
	bulkyPNG := makeHandlerTestBulkyPNGDataURL(t, 360, 240)
	turn1Msg := fmt.Sprintf(
		`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"read screenshot"},{"type":"input_image","image_url":%q}]}]}`,
		bulkyPNG,
	)
	writeWSText(t, client, turn1Msg)
	ev1 := readWSCompletedEvent(t, client)
	require.Equal(t, "resp_ws_t1", gjson.GetBytes(ev1, "response.id").String())

	// Turn 1 failed over from Account 1 to Account 2 -> codex_image_fit must have logged ONLY ONCE (not once per failover attempt).
	countSinkSubstr := func(substr string) int {
		sink.mu.Lock()
		defer sink.mu.Unlock()
		n := 0
		for _, ev := range sink.events {
			if ev != nil && strings.Contains(ev.Message, substr) {
				n++
			}
		}
		return n
	}
	require.Equal(t, 1, countSinkSubstr("codex_image_fit "), "Turn 1 WS failover must not repeatedly run/log codex_image_fit")

	// Turn 2: lightweight pure-text function_call_output with previous_response_id.
	// Account 2 fails -> in_turn_failover rebuilds full self-contained payload carrying Turn 1's image.
	// Pass 1 & Pass 2 must keep original image; Pass 3 must strip historical image and succeed!
	turn2Msg := `{"type":"response.create","model":"gpt-5.4","previous_response_id":"resp_ws_t1","input":[{"type":"function_call_output","call_id":"call_ws_1","output":"skill-turn2-text-output"}]}`
	writeWSText(t, client, turn2Msg)
	ev2 := readWSCompletedEvent(t, client)
	require.Equal(t, "resp_ws_t2_rescued", gjson.GetBytes(ev2, "response.id").String())

	_ = client.Close(coderws.StatusNormalClosure, "done")

	mu.Lock()
	defer mu.Unlock()
	// Attempt 0: incremental Turn 2 on Account 2 (503 -> triggers in_turn_failover).
	// Attempt 1 (Pass 0 Account 1): full replay WITH input_image (503 -> Pass 0 exhausted, RetryPoolPass enters passCount=1).
	// Attempt 2 (Pass 1 Account 2): stripped historical input_image -> succeeds immediately!
	require.Len(t, turn2Payloads, 3)
	require.Equal(t, []int64{2, 1, 2}, turn2AccountIDs)
	require.Equal(t, "resp_ws_t1", gjson.GetBytes(turn2Payloads[0], "previous_response_id").String())
	require.False(t, gjson.GetBytes(turn2Payloads[1], "previous_response_id").Exists())
	require.Contains(t, string(turn2Payloads[1]), "input_image", "WS in_turn_failover Pass 0 attempt 1 must keep original image")
	lastPayload := string(turn2Payloads[2])
	require.NotContains(t, lastPayload, "input_image", "WS in_turn_failover Pass 1 must strip historical image")
	require.Contains(t, lastPayload, "earlier image omitted")
	require.Contains(t, lastPayload, encryptedBlob, "encrypted_content must survive WS historical image rescue intact")
	require.True(t, sink.ContainsMessageAtLevel("codex_image_overload_rescue path=ws stripped_images=1", "info"))
	require.True(t, sink.ContainsMessageAtLevel("pass=1", "info"))
	// Across Turn 1 (2 attempts) + Turn 2 in_turn_failover (5 attempts), codex_image_fit must log at most twice (once per unique turn payload, never once per retry).
	require.LessOrEqual(t, countSinkSubstr("codex_image_fit "), 2)
}
