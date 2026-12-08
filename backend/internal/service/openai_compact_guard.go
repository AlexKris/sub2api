package service

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	openAICompactGuardMaxFails   = 3
	openAICompactGuardHoldFor    = 5 * time.Minute
	openAICompactGuardMaxEntries = 4096
)

type openAICompactGuardEntry struct {
	failures int
	lastFail time.Time
	reason   string
}

// openAICompactGuard breaks repeated failing background /responses/compact
// loops for a single conversation (prompt_cache_key + model). After
// openAICompactGuardMaxFails consecutive non-auth failures within
// openAICompactGuardHoldFor, subsequent compact requests for that conversation
// are short-circuited locally with HTTP 400 until the hold window passes or a
// compaction succeeds.
type openAICompactGuard struct {
	mu      sync.Mutex
	entries map[string]openAICompactGuardEntry
	nowFunc func() time.Time
}

func newOpenAICompactGuard() *openAICompactGuard {
	return &openAICompactGuard{
		entries: make(map[string]openAICompactGuardEntry),
		nowFunc: time.Now,
	}
}

func openAICompactGuardKey(groupID int64, promptCacheKey, model string) string {
	promptCacheKey = strings.TrimSpace(promptCacheKey)
	if promptCacheKey == "" {
		return ""
	}
	model = strings.ToLower(strings.TrimSpace(model))
	return strconv.FormatInt(groupID, 10) + "\x00" + promptCacheKey + "\x00" + model
}

func (g *openAICompactGuard) check(groupID int64, promptCacheKey, model string) (bool, string) {
	key := openAICompactGuardKey(groupID, promptCacheKey, model)
	if g == nil || key == "" {
		return false, ""
	}
	now := g.nowFunc()
	g.mu.Lock()
	defer g.mu.Unlock()
	entry, ok := g.entries[key]
	if !ok {
		return false, ""
	}
	if now.Sub(entry.lastFail) >= openAICompactGuardHoldFor {
		delete(g.entries, key)
		return false, ""
	}
	if entry.failures >= openAICompactGuardMaxFails {
		return true, entry.reason
	}
	return false, ""
}

func (g *openAICompactGuard) recordFailure(groupID int64, promptCacheKey, model string, statusCode int, err error) {
	key := openAICompactGuardKey(groupID, promptCacheKey, model)
	if g == nil || key == "" {
		return
	}
	// Auth errors and client cancellations do not count toward compaction hold.
	if statusCode == http.StatusUnauthorized || statusCode == http.StatusForbidden {
		return
	}
	if err != nil && (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)) {
		return
	}
	reason := ""
	if err != nil {
		reason = strings.TrimSpace(err.Error())
	}
	if reason == "" && statusCode > 0 {
		reason = fmt.Sprintf("upstream status %d", statusCode)
	}
	now := g.nowFunc()
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(g.entries) >= openAICompactGuardMaxEntries {
		for k, e := range g.entries {
			if now.Sub(e.lastFail) >= openAICompactGuardHoldFor {
				delete(g.entries, k)
			}
		}
		if len(g.entries) >= openAICompactGuardMaxEntries {
			var oldestKey string
			var oldestTime time.Time
			for k, e := range g.entries {
				if oldestKey == "" || e.lastFail.Before(oldestTime) {
					oldestKey = k
					oldestTime = e.lastFail
				}
			}
			if oldestKey != "" {
				delete(g.entries, oldestKey)
			}
		}
	}
	entry := g.entries[key]
	if !entry.lastFail.IsZero() && now.Sub(entry.lastFail) >= openAICompactGuardHoldFor {
		entry.failures = 0
	}
	entry.failures++
	entry.lastFail = now
	if reason != "" {
		entry.reason = truncateString(reason, 200)
	}
	g.entries[key] = entry
}

func (g *openAICompactGuard) recordSuccess(groupID int64, promptCacheKey, model string) {
	key := openAICompactGuardKey(groupID, promptCacheKey, model)
	if g == nil || key == "" {
		return
	}
	g.mu.Lock()
	delete(g.entries, key)
	g.mu.Unlock()
}

func (s *OpenAIGatewayService) getOpenAICompactGuard() *openAICompactGuard {
	if s == nil {
		return nil
	}
	s.openaiCompactGuardOnce.Do(func() {
		if s.openaiCompactGuard == nil {
			s.openaiCompactGuard = newOpenAICompactGuard()
		}
	})
	return s.openaiCompactGuard
}

func (s *OpenAIGatewayService) CheckOpenAICompactGuard(groupID int64, promptCacheKey, model string) (bool, string) {
	return s.getOpenAICompactGuard().check(groupID, promptCacheKey, model)
}

func (s *OpenAIGatewayService) RecordOpenAICompactSuccess(groupID int64, promptCacheKey, model string) {
	s.getOpenAICompactGuard().recordSuccess(groupID, promptCacheKey, model)
}

func (s *OpenAIGatewayService) RecordOpenAICompactFailure(groupID int64, promptCacheKey, model string, statusCode int, err error) {
	s.getOpenAICompactGuard().recordFailure(groupID, promptCacheKey, model, statusCode, err)
}
