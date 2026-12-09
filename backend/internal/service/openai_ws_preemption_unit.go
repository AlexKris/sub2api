//go:build unit

package service

import (
	"context"
	"net/http"
	"testing"
)

type rewriteURLOpenAIWSDialer struct {
	base      openAIWSClientDialer
	targetURL string
}

func (d *rewriteURLOpenAIWSDialer) Dial(
	ctx context.Context,
	_ string,
	headers http.Header,
	proxyURL string,
) (openAIWSClientConn, int, http.Header, error) {
	return d.base.Dial(ctx, d.targetURL, headers, proxyURL)
}

// RedirectOpenAIWSConnPoolForTest redirects pooled OpenAI WS dials on s to wsURL
// so handler unit tests can exercise OAuth WS accounts against local httptest servers.
func (s *OpenAIGatewayService) RedirectOpenAIWSConnPoolForTest(t testing.TB, wsURL string) {
	t.Helper()
	pool := s.getOpenAIWSConnPool()
	pool.setClientDialerForTest(&rewriteURLOpenAIWSDialer{
		base:      newDefaultOpenAIWSClientDialer(),
		targetURL: wsURL,
	})
}
