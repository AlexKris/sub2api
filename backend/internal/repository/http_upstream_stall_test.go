package repository

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type stallTransportFunc func(req *http.Request) (*http.Response, error)

func (f stallTransportFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestDoUpstreamRequest_UploadStallAbortsDropsConnAndRetriesOnce(t *testing.T) {
	origTimeout := upstreamUploadStallTimeout
	upstreamUploadStallTimeout = 40 * time.Millisecond
	t.Cleanup(func() {
		upstreamUploadStallTimeout = origTimeout
	})

	var attempts atomic.Int32
	var firstConnClosed atomic.Bool
	c1, c2 := net.Pipe()
	t.Cleanup(func() {
		_ = c1.Close()
		_ = c2.Close()
	})

	client := &http.Client{
		Transport: stallTransportFunc(func(req *http.Request) (*http.Response, error) {
			attempt := attempts.Add(1)
			buf := make([]byte, 4)
			if attempt == 1 {
				if trace := httptrace.ContextClientTrace(req.Context()); trace != nil && trace.GotConn != nil {
					trace.GotConn(httptrace.GotConnInfo{Conn: c1})
				}
				// Read first chunk, then stall without reading the rest (simulating H2 awaitFlowControl).
				n, err := req.Body.Read(buf)
				require.NoError(t, err)
				require.Equal(t, 4, n)
				<-req.Context().Done()
				// Verify c1 gets closed when stall fires.
				go func() {
					_, readErr := c2.Read(make([]byte, 1))
					if readErr != nil {
						firstConnClosed.Store(true)
					}
				}()
				return nil, req.Context().Err()
			}
			data, err := io.ReadAll(req.Body)
			require.NoError(t, err)
			require.Equal(t, "hello-stalled-upload-body", string(data))
			if trace := httptrace.ContextClientTrace(req.Context()); trace != nil && trace.WroteRequest != nil {
				trace.WroteRequest(httptrace.WroteRequestInfo{})
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"ok":true}`)),
			}, nil
		}),
	}

	payload := []byte("hello-stalled-upload-body")
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, "https://chatgpt.com/backend-api/codex/responses", bytes.NewReader(payload))
	require.NoError(t, err)

	resp, err := doUpstreamRequest(client, req)
	require.NoError(t, err)
	defer func() { _ = resp.Body.Close() }()

	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Equal(t, `{"ok":true}`, string(body))
	require.Equal(t, int32(2), attempts.Load())
	// Confirm wedged connection was closed by stall guard.
	_, err = c2.Read(make([]byte, 1))
	require.Error(t, err, "wedged connection must be closed on upload stall")
}

func TestDoUpstreamRequest_UploadStallWithoutGetBodyReturnsStalledError(t *testing.T) {
	origTimeout := upstreamUploadStallTimeout
	upstreamUploadStallTimeout = 40 * time.Millisecond
	t.Cleanup(func() {
		upstreamUploadStallTimeout = origTimeout
	})

	client := &http.Client{
		Transport: stallTransportFunc(func(req *http.Request) (*http.Response, error) {
			buf := make([]byte, 4)
			_, _ = req.Body.Read(buf)
			<-req.Context().Done()
			return nil, req.Context().Err()
		}),
	}

	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, "https://chatgpt.com/backend-api/codex/responses", io.NopCloser(strings.NewReader("streaming-non-replayable-body")))
	require.NoError(t, err)
	req.GetBody = nil

	_, err = doUpstreamRequest(client, req)
	require.Error(t, err)
	require.Contains(t, err.Error(), "request body stalled")
}

// Regression test: a completed body on a real HTTP/2 connection whose upstream
// thinks longer than upstreamUploadStallTimeout before sending response headers
// MUST NOT be falsely aborted as an upload stall.
func TestDoUpstreamRequest_HTTP2SlowThinkingHeadersNeverFalseStalls(t *testing.T) {
	origTimeout := upstreamUploadStallTimeout
	upstreamUploadStallTimeout = 40 * time.Millisecond
	t.Cleanup(func() {
		upstreamUploadStallTimeout = origTimeout
	})

	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if string(body) == "" {
			http.Error(w, "empty body", http.StatusBadRequest)
			return
		}
		// Simulate deep reasoning: wait well past the 40ms upload stall timeout
		// BEFORE writing response headers.
		time.Sleep(150 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"thought":"done"}`))
	}))
	srv.EnableHTTP2 = true
	srv.StartTLS()
	defer srv.Close()

	client := srv.Client()
	// Body fits into a single Read returning (len, nil) with known ContentLength
	// (no trailing EOF Read on HTTP/2). WroteRequest MUST disarm the stall timer.
	payload := bytes.Repeat([]byte("a"), 20*1024)
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, srv.URL+"/backend-api/codex/responses", bytes.NewReader(payload))
	require.NoError(t, err)

	resp, err := doUpstreamRequest(client, req)
	require.NoError(t, err, "completed HTTP/2 upload waiting for slow response headers must not trip stall guard")
	defer func() { _ = resp.Body.Close() }()
	require.Equal(t, 2, resp.ProtoMajor, "test must exercise real HTTP/2")
	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Equal(t, `{"thought":"done"}`, string(got))
}
