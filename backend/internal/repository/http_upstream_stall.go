package repository

import (
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptrace"
	"strings"
	"sync"
	"time"
)

// upstreamUploadStallTimeout bounds how long an HTTP request body upload may
// make zero progress between transport Reads (for example, when an HTTP/2
// upstream answers connection PINGs but stops sending WINDOW_UPDATE, leaving
// http2clientStream.awaitFlowControl wedged indefinitely).
//
// The watch stops as soon as httptrace.ClientTrace.WroteRequest fires (all body
// bytes written to the wire) or the body returns EOF/Close, so a long-thinking
// model waiting >90s before sending response headers is never aborted.
var upstreamUploadStallTimeout = 90 * time.Second

type errUpstreamUploadStalled struct {
	after time.Duration
}

func (e errUpstreamUploadStalled) Error() string {
	return fmt.Sprintf("request body stalled: no upload progress for %s (flow-control window stalled); connection aborted", e.after.Round(time.Millisecond))
}

func (e errUpstreamUploadStalled) Timeout() bool   { return true }
func (e errUpstreamUploadStalled) Temporary() bool { return true }

type uploadStallTry struct {
	timeout time.Duration
	onStall func()

	mu      sync.Mutex
	cur     *uploadStallReader
	conn    net.Conn
	stopped bool
}

func newUploadStallTry(timeout time.Duration, onStall func()) *uploadStallTry {
	return &uploadStallTry{
		timeout: timeout,
		onStall: onStall,
	}
}

func (st *uploadStallTry) watch(base io.ReadCloser) *uploadStallReader {
	r := &uploadStallReader{
		base:    base,
		timeout: st.timeout,
		owner:   st,
	}
	st.mu.Lock()
	old := st.cur
	if st.stopped {
		r.stopped = true
	} else {
		st.cur = r
	}
	st.mu.Unlock()
	if old != nil {
		old.finish()
	}
	return r
}

func (st *uploadStallTry) setConn(c net.Conn) {
	st.mu.Lock()
	st.conn = c
	st.mu.Unlock()
}

func (st *uploadStallTry) dropConn() {
	st.mu.Lock()
	c := st.conn
	st.mu.Unlock()
	if c != nil {
		_ = c.Close()
	}
}

func (st *uploadStallTry) stop() {
	st.mu.Lock()
	st.stopped = true
	cur := st.cur
	st.mu.Unlock()
	if cur != nil {
		cur.finish()
	}
}

func (st *uploadStallTry) attachToRequest(req *http.Request) *http.Request {
	trace := &httptrace.ClientTrace{
		GotConn: func(info httptrace.GotConnInfo) {
			st.setConn(info.Conn)
		},
		WroteRequest: func(httptrace.WroteRequestInfo) {
			// Request body has finished writing to the wire; waiting for
			// response headers (e.g. long reasoning) is not an upload stall.
			st.stop()
		},
	}
	out := req.WithContext(httptrace.WithClientTrace(req.Context(), trace))
	out.Body = st.watch(req.Body)
	if req.GetBody != nil {
		origGetBody := req.GetBody
		out.GetBody = func() (io.ReadCloser, error) {
			rc, err := origGetBody()
			if err != nil {
				return nil, err
			}
			return st.watch(rc), nil
		}
	}
	return out
}

type uploadStallReader struct {
	base    io.ReadCloser
	timeout time.Duration
	owner   *uploadStallTry

	mu      sync.Mutex
	timer   *time.Timer
	stopped bool
}

func (r *uploadStallReader) stopTimerLocked() {
	if r.timer != nil {
		r.timer.Stop()
		r.timer = nil
	}
}

func (r *uploadStallReader) finish() {
	r.mu.Lock()
	r.stopped = true
	r.stopTimerLocked()
	r.mu.Unlock()
}

func (r *uploadStallReader) fire() {
	r.mu.Lock()
	if r.stopped {
		r.mu.Unlock()
		return
	}
	r.stopped = true
	r.timer = nil
	r.mu.Unlock()
	if r.owner != nil && r.owner.onStall != nil {
		r.owner.onStall()
	}
}

func (r *uploadStallReader) Read(p []byte) (int, error) {
	// Transport came back for the next chunk, so the previous chunk made progress.
	r.mu.Lock()
	r.stopTimerLocked()
	r.mu.Unlock()

	n, err := r.base.Read(p)
	r.mu.Lock()
	defer r.mu.Unlock()
	if err != nil || r.stopped {
		r.stopped = true
		return n, err
	}
	if n > 0 && r.timeout > 0 {
		r.timer = time.AfterFunc(r.timeout, r.fire)
	}
	return n, err
}

func (r *uploadStallReader) Close() error {
	r.finish()
	return r.base.Close()
}

// isClosedConnRetryErr reports whether err is a transient pool-race failure
// against the connection we just forcefully closed after an upload stall.
func isClosedConnRetryErr(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "use of closed network connection") || strings.Contains(msg, "broken pipe")
}
