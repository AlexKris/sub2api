package service

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/klauspost/compress/zstd"
	"github.com/stretchr/testify/require"
)

func init() {
	codexRequestCompressionDisabledForTests.Store(true)
}

func decodeCodexZstdBody(t *testing.T, compressed []byte) []byte {
	t.Helper()
	decoder, err := zstd.NewReader(nil)
	require.NoError(t, err)
	defer decoder.Close()
	decoded, err := decoder.DecodeAll(compressed, nil)
	require.NoError(t, err)
	return decoded
}

func TestApplyCodexRequestCompression(t *testing.T) {
	prev := codexRequestCompressionDisabledForTests.Swap(false)
	t.Cleanup(func() { codexRequestCompressionDisabledForTests.Store(prev) })

	oauthAccount := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	optOutAccount := &Account{
		ID:       2,
		Platform: PlatformOpenAI,
		Type:     AccountTypeOAuth,
		Extra:    map[string]any{"codex_request_compression": false},
	}
	apiKeyAccount := &Account{ID: 3, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}
	largeBody := []byte(`{"model":"gpt-6.1-sol","input":"` + strings.Repeat("context ", 50000) + `"}`)

	t.Run("compresses default OAuth Codex responses turn via doOpenAIUpstream and keeps GetBody replayable", func(t *testing.T) {
		var capturedEncoding string
		var capturedWire []byte
		var capturedContentLength int64
		upstream := &codexCompressionUpstreamStub{
			doFunc: func(req *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
				capturedEncoding = req.Header.Get("Content-Encoding")
				capturedContentLength = req.ContentLength
				var err error
				capturedWire, err = io.ReadAll(req.Body)
				require.NoError(t, err)
				replayReader, err := req.GetBody()
				require.NoError(t, err)
				replayWire, err := io.ReadAll(replayReader)
				require.NoError(t, err)
				require.Equal(t, capturedWire, replayWire)
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(`{}`)), Header: make(http.Header)}, nil
			},
		}
		svc := &OpenAIGatewayService{httpUpstream: upstream}
		req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, chatgptCodexURL, bytes.NewReader(largeBody))
		require.NoError(t, err)

		resp, err := svc.doOpenAIUpstream(req, "", oauthAccount)
		require.NoError(t, err)
		_ = resp.Body.Close()

		require.Equal(t, "zstd", capturedEncoding)
		require.Equal(t, int64(len(capturedWire)), capturedContentLength)
		require.Less(t, capturedContentLength, int64(len(largeBody)/10))
		require.Equal(t, largeBody, decodeCodexZstdBody(t, capturedWire))

		// Calling again must not double-compress.
		require.NoError(t, applyCodexRequestCompression(req, oauthAccount))
		require.Equal(t, capturedContentLength, req.ContentLength)
	})

	t.Run("skips opt-out account, API key account, and /compact sub-path", func(t *testing.T) {
		for _, tc := range []struct {
			name    string
			url     string
			account *Account
		}{
			{name: "opt-out OAuth", url: chatgptCodexURL, account: optOutAccount},
			{name: "API key", url: openaiPlatformAPIURL, account: apiKeyAccount},
			{name: "compact endpoint", url: chatgptCodexURL + "/compact", account: oauthAccount},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, tc.url, bytes.NewReader(largeBody))
				require.NoError(t, err)
				require.NoError(t, applyCodexRequestCompression(req, tc.account))
				require.Empty(t, req.Header.Get("Content-Encoding"))
				got, err := io.ReadAll(req.Body)
				require.NoError(t, err)
				require.Equal(t, largeBody, got)
			})
		}
	})
}

type codexCompressionUpstreamStub struct {
	HTTPUpstream
	doFunc func(req *http.Request, proxyURL string, accountID int64, accountConcurrency int) (*http.Response, error)
}

func (s *codexCompressionUpstreamStub) Do(req *http.Request, proxyURL string, accountID int64, accountConcurrency int) (*http.Response, error) {
	return s.doFunc(req, proxyURL, accountID, accountConcurrency)
}
