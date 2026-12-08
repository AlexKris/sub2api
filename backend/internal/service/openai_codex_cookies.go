package service

import (
	"net/http"
	"net/http/cookiejar"
	"net/url"
	"strings"
	"sync"
	"time"
)

// ChatGPT backend / Cloudflare load-balancer cookies kept per account, matching
// Codex CLI's cookie allowlist (is_allowed_cloudflare_cookie_name). Keeping
// these cookies per account pins subsequent HTTP and WebSocket handshakes to an
// already-admitted backend/LB and reduces repeated 529 server_is_overloaded
// rejections, without ever leaking cookies across accounts or hosts.
var codexAllowedCookieNames = map[string]struct{}{
	"__cf_bm":         {},
	"__cflb":          {},
	"__cfruid":        {},
	"__cfseq":         {},
	"__cfwaitingroom": {},
	"__oailb":         {},
	"_cfuvid":         {},
	"cf_clearance":    {},
	"cf_ob_info":      {},
	"cf_use_ob":       {},
}

const (
	codexCookieJarIdleTTL    = 6 * time.Hour
	codexCookieJarMaxEntries = 256
)

type codexAccountCookieJar struct {
	jar      *cookiejar.Jar
	lastUsed time.Time
}

type codexCookieStore struct {
	mu      sync.Mutex
	byAcct  map[int64]*codexAccountCookieJar
	nowFunc func() time.Time
}

var defaultCodexCookieStore = newCodexCookieStore()

func newCodexCookieStore() *codexCookieStore {
	return &codexCookieStore{
		byAcct:  make(map[int64]*codexAccountCookieJar),
		nowFunc: time.Now,
	}
}

func isCodexAllowedCookieName(name string) bool {
	if _, ok := codexAllowedCookieNames[name]; ok {
		return true
	}
	return strings.HasPrefix(name, "cf_chl_")
}

// normalizeCodexCookieURL validates that u points to the ChatGPT Codex backend
// host and normalizes ws/wss schemes to http/https for net/http/cookiejar.
func normalizeCodexCookieURL(u *url.URL) (*url.URL, bool) {
	if u == nil {
		return nil, false
	}
	base, err := url.Parse(chatgptCodexURL)
	if err != nil || base.Host == "" || !strings.EqualFold(u.Host, base.Host) {
		return nil, false
	}
	scheme := strings.ToLower(u.Scheme)
	switch scheme {
	case "wss":
		scheme = "https"
	case "ws":
		scheme = "http"
	}
	if scheme != strings.ToLower(base.Scheme) {
		return nil, false
	}
	cloned := *u
	cloned.Scheme = scheme
	return &cloned, true
}

func (s *codexCookieStore) jarForAccount(accountID int64, create bool) *cookiejar.Jar {
	if s == nil || accountID <= 0 {
		return nil
	}
	now := s.nowFunc()
	s.mu.Lock()
	defer s.mu.Unlock()
	if entry, ok := s.byAcct[accountID]; ok {
		entry.lastUsed = now
		return entry.jar
	}
	if !create {
		return nil
	}
	if len(s.byAcct) >= codexCookieJarMaxEntries {
		for id, entry := range s.byAcct {
			if now.Sub(entry.lastUsed) > codexCookieJarIdleTTL {
				delete(s.byAcct, id)
			}
		}
		if len(s.byAcct) >= codexCookieJarMaxEntries {
			var oldestID int64
			var oldestTime time.Time
			for id, entry := range s.byAcct {
				if oldestID == 0 || entry.lastUsed.Before(oldestTime) {
					oldestID = id
					oldestTime = entry.lastUsed
				}
			}
			if oldestID != 0 {
				delete(s.byAcct, oldestID)
			}
		}
	}
	jar, _ := cookiejar.New(nil)
	s.byAcct[accountID] = &codexAccountCookieJar{
		jar:      jar,
		lastUsed: now,
	}
	return jar
}

func (s *codexCookieStore) injectHeaders(account *Account, targetURL *url.URL, headers http.Header) {
	if s == nil || account == nil || account.ID <= 0 || !account.UsesOpenAICodexProtocol() || headers == nil {
		return
	}
	u, ok := normalizeCodexCookieURL(targetURL)
	if !ok {
		return
	}
	jar := s.jarForAccount(account.ID, false)
	if jar == nil {
		return
	}
	cookies := jar.Cookies(u)
	if len(cookies) == 0 {
		return
	}
	existingNames := make(map[string]struct{})
	existingRaw := strings.TrimSpace(headers.Get("Cookie"))
	if existingRaw != "" {
		probe := http.Request{Header: http.Header{"Cookie": {existingRaw}}}
		for _, c := range probe.Cookies() {
			existingNames[c.Name] = struct{}{}
		}
	}
	var add []string
	for _, c := range cookies {
		if !isCodexAllowedCookieName(c.Name) {
			continue
		}
		if _, exists := existingNames[c.Name]; exists {
			continue
		}
		add = append(add, c.Name+"="+c.Value)
	}
	if len(add) == 0 {
		return
	}
	combined := strings.Join(add, "; ")
	if existingRaw != "" {
		combined = existingRaw + "; " + combined
	}
	headers.Set("Cookie", combined)
}

func (s *codexCookieStore) recordHeaders(account *Account, targetURL *url.URL, respHeaders http.Header) {
	if s == nil || account == nil || account.ID <= 0 || !account.UsesOpenAICodexProtocol() || len(respHeaders) == 0 {
		return
	}
	u, ok := normalizeCodexCookieURL(targetURL)
	if !ok {
		return
	}
	setCookieValues := respHeaders.Values("Set-Cookie")
	if len(setCookieValues) == 0 {
		return
	}
	probe := http.Response{Header: http.Header{"Set-Cookie": setCookieValues}}
	var keep []*http.Cookie
	for _, c := range probe.Cookies() {
		if isCodexAllowedCookieName(c.Name) {
			keep = append(keep, c)
		}
	}
	if len(keep) == 0 {
		return
	}
	if jar := s.jarForAccount(account.ID, true); jar != nil {
		jar.SetCookies(u, keep)
	}
}

func applyCodexCookiesToRequest(req *http.Request, account *Account) {
	if req == nil {
		return
	}
	defaultCodexCookieStore.injectHeaders(account, req.URL, req.Header)
}

func recordCodexCookiesFromResponse(account *Account, req *http.Request, resp *http.Response) {
	if req == nil || resp == nil {
		return
	}
	defaultCodexCookieStore.recordHeaders(account, req.URL, resp.Header)
}

func applyCodexCookiesToWSHeaders(account *Account, rawWSURL string, headers http.Header) {
	u, err := url.Parse(strings.TrimSpace(rawWSURL))
	if err != nil {
		return
	}
	defaultCodexCookieStore.injectHeaders(account, u, headers)
}

func recordCodexCookiesFromWSHeaders(account *Account, rawWSURL string, respHeaders http.Header) {
	u, err := url.Parse(strings.TrimSpace(rawWSURL))
	if err != nil {
		return
	}
	defaultCodexCookieStore.recordHeaders(account, u, respHeaders)
}
