package service

import (
	"bytes"
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"math"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/tidwall/gjson"
	"golang.org/x/image/webp"
)

var codexInputImageNeedle = []byte("input_image")

const (
	// codexImagePatchSize is the patch size (32px) used by OpenAI Responses vision models.
	codexImagePatchSize = 32
	// codexImageFitWorkers bounds concurrent image decode/resize workers per request.
	codexImageFitWorkers = 4
	// codexImageFitBatchBudget bounds combined decoded memory across concurrent workers in one batch.
	codexImageFitBatchBudget = 512 << 20
	// codexImageMaxDecodedBytes caps raw + decoded RGBA memory for a single image (guards against header bombs).
	codexImageMaxDecodedBytes = 320 << 20
	codexImageHoldsMost       = codexImageMaxDecodedBytes + 1
	// codexImageJPEGQuality matches official Codex client JPEG re-encode quality.
	codexImageJPEGQuality = 85
	// codexImageReencodeMinRawBytes triggers deterministic same-size re-encoding for
	// bulky inline images (e.g. 1080p PNG screenshots) independent of total request body size.
	codexImageReencodeMinRawBytes = 160 * 1024
	// codexImageFlatBlockThreshold separates UI/code/hybrid screenshots (>=30% flat/UI
	// 8x8 blocks -> 256-color palette PNG) from continuous-tone photos (<30% -> JPEG q=85).
	codexImageFlatBlockThreshold = 0.30
)

type openAICodexImagesFittedCtxKey struct{}

// WithOpenAICodexImagesFitted marks ctx as already having passed
// FitOpenAICodexInlineImages so failover retries skip rescanning large bodies.
func WithOpenAICodexImagesFitted(ctx context.Context) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, openAICodexImagesFittedCtxKey{}, true)
}

// IsOpenAICodexImagesFitted reports whether inline Codex images in the request
// body have already been fitted for the current request.
func IsOpenAICodexImagesFitted(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	v, _ := ctx.Value(openAICodexImagesFittedCtxKey{}).(bool)
	return v
}

// FitOpenAICodexInlineImages exposes fitOpenAICodexInlineImages for handler-level
// request-scoped reuse across failover attempts.
func FitOpenAICodexInlineImages(account *Account, body []byte) ([]byte, bool) {
	return fitOpenAICodexInlineImages(account, body)
}

const codexHistoricalImageOmittedReplacement = `{"type":"input_text","text":"[earlier image omitted due to upstream capacity overload; if you need visual details not already stated in prior messages, ask the user to re-attach the image instead of guessing]"}`

type codexHistoricalImageSpan struct {
	at, end int
}

// StripOpenAICodexHistoricalImagesForOverloadRescue replaces input_image blocks
// from turns strictly prior to the latest model output (assistant message,
// function_call, or custom_tool_call) with a valid input_text placeholder.
//
// Turn 1 requests (no prior model output) and unseen images in the latest user
// message or latest tool output (index > lastModelOutputIndex) are preserved
// untouched. Replacement splices only the matched JSON object spans so the rest
// of the payload (including encrypted_content) remains byte-for-byte identical,
// and never mutates the input slice.
func StripOpenAICodexHistoricalImagesForOverloadRescue(account *Account, body []byte) (out []byte, stripped int, changed bool) {
	if account == nil || !account.UsesOpenAICodexProtocol() || len(body) == 0 || !bytes.Contains(body, codexInputImageNeedle) {
		return body, 0, false
	}
	if !gjson.ValidBytes(body) {
		return body, 0, false
	}
	input := gjson.Get(openAIWSPayloadStringView(body), "input")
	if !input.Exists() || !input.IsArray() {
		return body, 0, false
	}

	var items []gjson.Result
	lastModelOutputIndex := -1
	input.ForEach(func(_, item gjson.Result) bool {
		idx := len(items)
		items = append(items, item)
		if !item.IsObject() {
			return true
		}
		var role, typ string
		item.ForEach(func(k, v gjson.Result) bool {
			switch k.Str {
			case "role":
				if role == "" {
					role = v.String()
				}
			case "type":
				if typ == "" {
					typ = v.String()
				}
			}
			return role == "" || typ == ""
		})
		if role == "assistant" || typ == "function_call" || typ == "custom_tool_call" {
			lastModelOutputIndex = idx
		}
		return true
	})
	if lastModelOutputIndex <= 0 {
		return body, 0, false
	}

	var spans []codexHistoricalImageSpan
	for i := 0; i < lastModelOutputIndex; i++ {
		item := items[i]
		if !strings.Contains(item.Raw, "input_image") {
			continue
		}
		item.ForEach(func(key, parts gjson.Result) bool {
			if (key.Str != "content" && key.Str != "output") || !parts.IsArray() {
				return true
			}
			parts.ForEach(func(_, part gjson.Result) bool {
				if !part.IsObject() {
					return true
				}
				var kind gjson.Result
				part.ForEach(func(k, v gjson.Result) bool {
					if k.Str == "type" && !kind.Exists() {
						kind = v
						return false
					}
					return true
				})
				if kind.String() != "input_image" {
					return true
				}
				end := part.Index + len(part.Raw)
				if part.Index <= 0 || end > len(body) || string(body[part.Index:end]) != part.Raw {
					return true
				}
				spans = append(spans, codexHistoricalImageSpan{at: part.Index, end: end})
				return true
			})
			return true
		})
	}
	if len(spans) == 0 {
		return body, 0, false
	}

	slices.SortFunc(spans, func(a, b codexHistoricalImageSpan) int { return a.at - b.at })
	var buf bytes.Buffer
	last := 0
	for _, s := range spans {
		if s.at < last {
			continue
		}
		if stripped == 0 {
			buf.Grow(len(body))
		}
		_, _ = buf.Write(body[last:s.at])
		_, _ = buf.WriteString(codexHistoricalImageOmittedReplacement)
		last = s.end
		stripped++
	}
	if stripped == 0 {
		return body, 0, false
	}
	_, _ = buf.Write(body[last:])
	return buf.Bytes(), stripped, true
}

type codexPNGBufferPool struct {
	pool sync.Pool
}

func (p *codexPNGBufferPool) Get() *png.EncoderBuffer {
	if v := p.pool.Get(); v != nil {
		if buf, ok := v.(*png.EncoderBuffer); ok {
			return buf
		}
	}
	return nil
}

func (p *codexPNGBufferPool) Put(b *png.EncoderBuffer) {
	if b != nil {
		p.pool.Put(b)
	}
}

var defaultCodexPNGBufferPool codexPNGBufferPool

var (
	codexImageCacheMaxEntries = 512
	codexImageCacheMaxBytes   = 128 << 20
	codexImageCacheIdleTTL    = time.Hour

	defaultCodexImageFitCache = newCodexImageFitCache()
	// codexImageRefitCount tracks actual decode+resize operations for deterministic cache-hit tests.
	codexImageRefitCount atomic.Int64
)

type codexImageLimits struct {
	side    int
	patches int
}

func resolveCodexImageLimits(detail string) (codexImageLimits, bool) {
	switch strings.ToLower(strings.TrimSpace(detail)) {
	case "", "auto", "high":
		return codexImageLimits{side: 2048, patches: 2500}, true
	case "original":
		return codexImageLimits{side: 6000, patches: 10000}, true
	default:
		// detail="low" or unknown modes are left untouched.
		return codexImageLimits{}, false
	}
}

func (l codexImageLimits) fits(w, h int) bool {
	pw := (w + codexImagePatchSize - 1) / codexImagePatchSize
	ph := (h + codexImagePatchSize - 1) / codexImagePatchSize
	return w <= l.side && h <= l.side && pw*ph <= l.patches
}

// targetSize computes Codex's output dimensions for an image of w x h:
// unchanged if within limits, scaled to max side first, then scaled by area
// with the 32px patch grid rounded down if patches still exceed the limit.
func (l codexImageLimits) targetSize(w, h int) (int, int) {
	w, h = max(w, 1), max(h, 1)
	if l.fits(w, h) {
		return w, h
	}
	scale := math.Min(float64(l.side)/float64(max(w, h)), 1)
	w = max(int(math.Round(float64(w)*scale)), 1)
	h = max(int(math.Round(float64(h)*scale)), 1)
	if l.fits(w, h) {
		return w, h
	}
	fw, fh := float64(w), float64(h)
	scale = math.Sqrt(codexImagePatchSize * codexImagePatchSize * float64(l.patches) / fw / fh)
	pw, ph := fw*scale/codexImagePatchSize, fh*scale/codexImagePatchSize
	scale *= math.Min(math.Floor(pw)/pw, math.Floor(ph)/ph)
	return max(int(math.Floor(fw*scale)), 1), max(int(math.Floor(fh*scale)), 1)
}

type codexImageFitEntry struct {
	dataURL string
}

type codexImageFitJob struct {
	at, end int
	url     string
	limits  codexImageLimits
	key     [32]byte
	with    string
	changed bool
	cached  bool
}

type codexImageCacheItem struct {
	key  [32]byte
	e    codexImageFitEntry
	used time.Time
}

type codexImageFitCache struct {
	mu      sync.Mutex
	items   map[[32]byte]*list.Element
	order   list.List // front = MRU
	bytes   int
	nowFunc func() time.Time
}

func newCodexImageFitCache() *codexImageFitCache {
	return &codexImageFitCache{
		items:   make(map[[32]byte]*list.Element),
		nowFunc: time.Now,
	}
}

func (c *codexImageFitCache) evictExpired() {
	if c == nil {
		return
	}
	now := c.nowFunc()
	c.mu.Lock()
	defer c.mu.Unlock()
	for back := c.order.Back(); back != nil; back = c.order.Back() {
		it, ok := back.Value.(*codexImageCacheItem)
		if ok && now.Sub(it.used) <= codexImageCacheIdleTTL {
			break
		}
		c.dropLocked(back)
	}
}

func (c *codexImageFitCache) get(k [32]byte) (codexImageFitEntry, bool) {
	if c == nil {
		return codexImageFitEntry{}, false
	}
	now := c.nowFunc()
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.items[k]
	if !ok {
		return codexImageFitEntry{}, false
	}
	it, ok := el.Value.(*codexImageCacheItem)
	if !ok {
		c.dropLocked(el)
		return codexImageFitEntry{}, false
	}
	if now.Sub(it.used) > codexImageCacheIdleTTL {
		c.dropLocked(el)
		return codexImageFitEntry{}, false
	}
	it.used = now
	c.order.MoveToFront(el)
	return it.e, true
}

func (c *codexImageFitCache) put(k [32]byte, e codexImageFitEntry) {
	if c == nil {
		return
	}
	now := c.nowFunc()
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, ok := c.items[k]; ok || len(e.dataURL) > codexImageCacheMaxBytes {
		return
	}
	for c.order.Len() > 0 && (c.bytes+len(e.dataURL) > codexImageCacheMaxBytes || len(c.items) >= codexImageCacheMaxEntries) {
		c.dropLocked(c.order.Back())
	}
	c.items[k] = c.order.PushFront(&codexImageCacheItem{key: k, e: e, used: now})
	c.bytes += len(e.dataURL)
}

func (c *codexImageFitCache) dropLocked(el *list.Element) {
	it, ok := c.order.Remove(el).(*codexImageCacheItem)
	if !ok {
		return
	}
	delete(c.items, it.key)
	c.bytes -= len(it.e.dataURL)
}

// fitOpenAICodexInlineImages downscales oversized inline data-URL input_image
// items for ChatGPT Codex OAuth accounts, matching official Codex client limits.
// It splices only resized image_url JSON literals so the rest of the request
// remains byte-for-byte identical for prompt caching and WS delta prefix reuse.
func fitOpenAICodexInlineImages(account *Account, body []byte) ([]byte, bool) {
	if account == nil || !account.UsesOpenAICodexProtocol() || len(body) == 0 || !bytes.Contains(body, codexInputImageNeedle) {
		return body, false
	}
	jobs := collectCodexImageJobs(body)
	if len(jobs) == 0 {
		return body, false
	}

	start := time.Now()
	cacheHits := fitCodexImageJobs(account.ID, jobs)

	slices.SortFunc(jobs, func(a, b codexImageFitJob) int { return a.at - b.at })
	var out bytes.Buffer
	last := 0
	resizedCount := 0
	for _, j := range jobs {
		if !j.changed || j.at < last {
			continue
		}
		if resizedCount == 0 {
			out.Grow(len(body))
		}
		_, _ = out.Write(body[last:j.at])
		_ = out.WriteByte('"')
		_, _ = out.WriteString(j.with)
		_ = out.WriteByte('"')
		last = j.end
		resizedCount++
	}
	if resizedCount == 0 {
		return body, false
	}
	_, _ = out.Write(body[last:])
	result := out.Bytes()
	saved := len(body) - len(result)
	logger.LegacyPrintf(
		"service.openai_gateway",
		"[OpenAI] codex_image_fit account_id=%d resized_count=%d total_images=%d cache_hits=%d before_bytes=%d after_bytes=%d saved_bytes=%d elapsed_ms=%d",
		account.ID,
		resizedCount,
		len(jobs),
		cacheHits,
		len(body),
		len(result),
		saved,
		time.Since(start).Milliseconds(),
	)
	return result, true
}

func collectCodexImageJobs(body []byte) []codexImageFitJob {
	input := gjson.Get(openAIWSPayloadStringView(body), "input")
	if !input.Exists() || !input.IsArray() {
		return nil
	}
	var jobs []codexImageFitJob
	input.ForEach(func(_, item gjson.Result) bool {
		if !strings.Contains(item.Raw, "input_image") {
			return true
		}
		item.ForEach(func(key, parts gjson.Result) bool {
			if (key.Str != "content" && key.Str != "output") || !parts.IsArray() {
				return true
			}
			parts.ForEach(func(_, part gjson.Result) bool {
				var kind, detail, url gjson.Result
				part.ForEach(func(k, v gjson.Result) bool {
					switch {
					case k.Str == "type" && !kind.Exists():
						kind = v
					case k.Str == "detail" && !detail.Exists():
						detail = v
					case k.Str == "image_url" && !url.Exists():
						url = v
					}
					return true
				})
				if kind.String() != "input_image" {
					return true
				}
				end := url.Index + len(url.Raw)
				if url.Type != gjson.String || url.Index <= 0 || end > len(body) || string(body[url.Index:end]) != url.Raw {
					return true
				}
				if !strings.HasPrefix(url.Str, "data:") {
					return true
				}
				if limits, ok := resolveCodexImageLimits(detail.String()); ok {
					jobs = append(jobs, codexImageFitJob{
						at:     url.Index,
						end:    end,
						url:    url.Str,
						limits: limits,
					})
				}
				return true
			})
			return true
		})
		return true
	})
	return jobs
}

func codexImageFitKey(url string, l codexImageLimits) [32]byte {
	h := sha256.New()
	var n [16]byte
	binary.LittleEndian.PutUint64(n[:8], uint64(l.side))
	binary.LittleEndian.PutUint64(n[8:], uint64(l.patches))
	_, _ = h.Write(n[:])
	_, _ = h.Write(unsafe.Slice(unsafe.StringData(url), len(url)))
	var k [32]byte
	h.Sum(k[:0])
	return k
}

func fitCodexImageJobs(accountID int64, jobs []codexImageFitJob) (cacheHits int) {
	defaultCodexImageFitCache.evictExpired()
	var todo []int
	for i := range jobs {
		j := &jobs[i]
		comma := strings.IndexByte(j.url, ',')
		if comma < 0 || !strings.HasSuffix(j.url[:comma], ";base64") {
			continue
		}
		j.key = codexImageFitKey(j.url, j.limits)
		if e, ok := defaultCodexImageFitCache.get(j.key); ok {
			j.with, j.changed, j.cached = e.dataURL, e.dataURL != "", true
			cacheHits++
			continue
		}
		todo = append(todo, i)
	}
	if len(todo) == 0 {
		return cacheHits
	}

	// Deduplicate identical images appearing multiple times in the same request.
	made := make(map[[32]byte]*codexImageFitEntry, len(todo))
	var order []int
	for _, i := range todo {
		if _, ok := made[jobs[i].key]; !ok {
			made[jobs[i].key] = &codexImageFitEntry{}
			order = append(order, i)
		}
	}

	holds := make([]int, len(order))
	for n, i := range order {
		holds[n] = codexImageEstimateHolds(jobs[i].url)
	}
	for _, batch := range codexImageBatchRanges(holds, codexImageFitBatchBudget) {
		fitCodexImageBatch(accountID, jobs, order[batch[0]:batch[1]], made)
	}
	for _, i := range order {
		entry := *made[jobs[i].key]
		defaultCodexImageFitCache.put(jobs[i].key, entry)
		// Register self-idempotent no-op entry for the produced output so nested
		// calls (e.g. Forward -> buildUpstreamRequest) hit cache with zero re-decode.
		if entry.dataURL != "" {
			defaultCodexImageFitCache.put(codexImageFitKey(entry.dataURL, jobs[i].limits), codexImageFitEntry{})
		}
	}
	for _, i := range todo {
		e := made[jobs[i].key]
		jobs[i].with, jobs[i].changed = e.dataURL, e.dataURL != ""
	}
	return cacheHits
}

func codexImageBatchRanges(holds []int, budget int) [][2]int {
	var out [][2]int
	for at := 0; at < len(holds); {
		room, end := budget, at
		for ; end < len(holds); end++ {
			if holds[end] > room {
				break
			}
			room -= holds[end]
		}
		if end == at {
			end++
		}
		out = append(out, [2]int{at, end})
		at = end
	}
	return out
}

func fitCodexImageBatch(accountID int64, jobs []codexImageFitJob, batch []int, made map[[32]byte]*codexImageFitEntry) {
	workers := min(codexImageFitWorkers, runtime.GOMAXPROCS(0), len(batch))
	if workers <= 1 {
		for _, i := range batch {
			j := jobs[i]
			*made[j.key] = refitCodexImage(accountID, j.url[strings.IndexByte(j.url, ',')+1:], j.limits)
		}
		return
	}
	next := make(chan int)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				j := jobs[i]
				*made[j.key] = refitCodexImage(accountID, j.url[strings.IndexByte(j.url, ',')+1:], j.limits)
			}
		}()
	}
	for _, i := range batch {
		next <- i
	}
	close(next)
	wg.Wait()
}

func codexImageHeaderHolds(cfg image.Config, format string) (int, bool) {
	if cfg.Width <= 0 || cfg.Height <= 0 {
		return 0, false
	}
	bytesPerPixel := 4
	switch {
	case cfg.ColorModel == color.GrayModel:
		bytesPerPixel = 1
	case format == "png" && cfg.ColorModel == color.Gray16Model:
		bytesPerPixel = 2
	case format == "png" && (cfg.ColorModel == color.RGBA64Model || cfg.ColorModel == color.NRGBA64Model):
		bytesPerPixel = 8
	}
	maxPixels := int64(codexImageHoldsMost) / int64(bytesPerPixel)
	if int64(cfg.Width) > maxPixels/int64(cfg.Height) {
		return codexImageHoldsMost, true
	}
	return int(int64(cfg.Width)*int64(cfg.Height)) * bytesPerPixel, true
}

func codexImageEstimateHolds(url string) int {
	comma := strings.IndexByte(url, ',')
	if comma < 0 || !strings.HasSuffix(url[:comma], ";base64") {
		return 0
	}
	b64 := url[comma+1:]
	if len(b64) > codexImageMaxDecodedBytes {
		return 0
	}
	cfg, format, err := image.DecodeConfig(base64.NewDecoder(base64.StdEncoding, strings.NewReader(b64)))
	if err != nil {
		return 0
	}
	holds, ok := codexImageHeaderHolds(cfg, format)
	if !ok {
		return 0
	}
	return min(base64.StdEncoding.DecodedLen(len(b64))+holds, codexImageHoldsMost)
}

func refitCodexImage(accountID int64, b64 string, limits codexImageLimits) codexImageFitEntry {
	if len(b64) > codexImageMaxDecodedBytes {
		logger.LegacyPrintf("service.openai_gateway", "[OpenAI] WARN codex_image_fit_skip account_id=%d reason=b64_too_large b64_bytes=%d", accountID, len(b64))
		return codexImageFitEntry{}
	}
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		logger.LegacyPrintf("service.openai_gateway", "[OpenAI] WARN codex_image_fit_skip account_id=%d reason=invalid_base64 b64_bytes=%d", accountID, len(b64))
		return codexImageFitEntry{}
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		// WebP or unsupported/corrupt payloads are left untouched without breaking the request.
		return codexImageFitEntry{}
	}
	holds, ok := codexImageHeaderHolds(cfg, format)
	if !ok || len(raw)+holds > codexImageMaxDecodedBytes {
		logger.LegacyPrintf("service.openai_gateway", "[OpenAI] WARN codex_image_fit_skip account_id=%d reason=decoded_memory_exceeded format=%s width=%d height=%d raw_bytes=%d", accountID, format, cfg.Width, cfg.Height, len(raw))
		return codexImageFitEntry{}
	}
	w, h := limits.targetSize(cfg.Width, cfg.Height)
	resized := w != cfg.Width || h != cfg.Height
	if !resized && format != "gif" && len(raw) <= codexImageReencodeMinRawBytes {
		return codexImageFitEntry{}
	}

	var src image.Image
	switch format {
	case "png":
		src, err = png.Decode(bytes.NewReader(raw))
	case "jpeg":
		src, err = jpeg.Decode(bytes.NewReader(raw))
	case "gif":
		src, err = gif.Decode(bytes.NewReader(raw))
	case "webp":
		src, err = webp.Decode(bytes.NewReader(raw))
	default:
		return codexImageFitEntry{}
	}
	if err != nil {
		logger.LegacyPrintf("service.openai_gateway", "[OpenAI] WARN codex_image_fit_skip account_id=%d reason=decode_failed format=%s raw_bytes=%d", accountID, format, len(raw))
		return codexImageFitEntry{}
	}
	if src == nil || src.Bounds().Dx() <= 0 || src.Bounds().Dy() <= 0 {
		return codexImageFitEntry{}
	}
	codexImageRefitCount.Add(1)
	var rgba *image.RGBA
	if resized {
		rgba = codexTriangleResize(src, w, h)
	} else {
		rgba = codexImageToRGBA(src)
	}

	var out bytes.Buffer
	mime, encErr := encodeCodexImageAdaptive(&out, rgba, format)
	if encErr != nil {
		logger.LegacyPrintf("service.openai_gateway", "[OpenAI] WARN codex_image_fit_skip account_id=%d reason=encode_failed format=%s raw_bytes=%d", accountID, format, len(raw))
		return codexImageFitEntry{}
	}
	// Same-size re-encodes require >=10% net byte savings; resized/GIF only require strictly smaller bytes.
	if !resized && format != "gif" {
		if out.Len() > len(raw)*9/10 {
			return codexImageFitEntry{}
		}
	} else if out.Len() >= len(raw) {
		return codexImageFitEntry{}
	}
	return codexImageFitEntry{
		dataURL: "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(out.Bytes()),
	}
}

func codexImageToRGBA(src image.Image) *image.RGBA {
	b := src.Bounds()
	if rgba, ok := src.(*image.RGBA); ok && rgba.Rect.Min == (image.Point{}) {
		return rgba
	}
	rgba := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(rgba, rgba.Rect, src, b.Min, draw.Src)
	return rgba
}

func codexImageIsOpaque(rgba *image.RGBA) bool {
	w, h := rgba.Rect.Dx(), rgba.Rect.Dy()
	for y := 0; y < h; y++ {
		row := rgba.Pix[y*rgba.Stride : y*rgba.Stride+w*4]
		for x := 3; x < len(row); x += 4 {
			if row[x] != 255 {
				return false
			}
		}
	}
	return true
}

// codexImageFlatOrUIBlockRatio classifies opaque images via deterministic 8x8
// block flatness and sharp-run checks: UI/code/hybrid screenshots have abundant
// flat or crisp-run blocks (>=30%), while continuous-tone photos do not.
func codexImageFlatOrUIBlockRatio(rgba *image.RGBA) float64 {
	w, h := rgba.Rect.Dx(), rgba.Rect.Dy()
	bxCount := w / 8
	byCount := h / 8
	if bxCount == 0 || byCount == 0 {
		return 1.0
	}
	flatOrUI := 0
	total := bxCount * byCount
	for by := 0; by < byCount; by++ {
		y0 := by * 8
		for bx := 0; bx < bxCount; bx++ {
			x0 := bx * 8
			var minR, minG, minB uint8 = 255, 255, 255
			var maxR, maxG, maxB uint8
			sameAdj := 0
			for dy := 0; dy < 8; dy++ {
				row := rgba.Pix[(y0+dy)*rgba.Stride+x0*4:]
				for dx := 0; dx < 8; dx++ {
					off := dx * 4
					r, g, bl := row[off], row[off+1], row[off+2]
					if r < minR {
						minR = r
					}
					if r > maxR {
						maxR = r
					}
					if g < minG {
						minG = g
					}
					if g > maxG {
						maxG = g
					}
					if bl < minB {
						minB = bl
					}
					if bl > maxB {
						maxB = bl
					}
					if dx > 0 && r == row[off-4] && g == row[off-3] && bl == row[off-2] {
						sameAdj++
					}
				}
			}
			spread := max(int(maxR-minR), max(int(maxG-minG), int(maxB-minB)))
			// Flat background/panel block (spread <= 12) OR sharp UI/text block
			// with crisp identical pixel runs (>= 40% of 56 horizontal pairs).
			if spread <= 12 || sameAdj >= 23 {
				flatOrUI++
			}
		}
	}
	return float64(flatOrUI) / float64(total)
}

func encodeCodexImageAdaptive(out *bytes.Buffer, rgba *image.RGBA, format string) (string, error) {
	if format == "jpeg" {
		return "image/jpeg", jpeg.Encode(out, rgba, &jpeg.Options{Quality: codexImageJPEGQuality})
	}
	enc := png.Encoder{
		CompressionLevel: png.BestCompression,
		BufferPool:       &defaultCodexPNGBufferPool,
	}
	if !codexImageIsOpaque(rgba) {
		return "image/png", enc.Encode(out, rgba)
	}
	// GIF and images with <=256 unique RGB colors always encode cleanly as lossless
	// 8-bit paletted PNG without risking JPEG ringing or size inflation.
	if pal, ok := codexTryLosslessPaletted256(rgba); ok {
		return "image/png", enc.Encode(out, pal)
	}
	if format != "gif" && codexImageFlatOrUIBlockRatio(rgba) < codexImageFlatBlockThreshold {
		return "image/jpeg", jpeg.Encode(out, rgba, &jpeg.Options{Quality: codexImageJPEGQuality})
	}
	paletted := codexQuantizeToPaletted256(rgba)
	return "image/png", enc.Encode(out, paletted)
}

func codexTryLosslessPaletted256(rgba *image.RGBA) (*image.Paletted, bool) {
	w, h := rgba.Rect.Dx(), rgba.Rect.Dy()
	unique := make(map[uint32]uint8, 257)
	for y := 0; y < h; y++ {
		row := rgba.Pix[y*rgba.Stride : y*rgba.Stride+w*4]
		for x := 0; x < len(row); x += 4 {
			key := uint32(row[x])<<16 | uint32(row[x+1])<<8 | uint32(row[x+2])
			if _, ok := unique[key]; !ok {
				if len(unique) >= 256 {
					return nil, false
				}
				unique[key] = 0
			}
		}
	}
	if len(unique) == 0 {
		return nil, false
	}
	keys := make([]uint32, 0, len(unique))
	for k := range unique {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	pal := make(color.Palette, len(keys))
	for i, k := range keys {
		unique[k] = uint8(i)
		pal[i] = color.RGBA{R: uint8(k >> 16), G: uint8(k >> 8), B: uint8(k), A: 255}
	}
	dst := image.NewPaletted(image.Rect(0, 0, w, h), pal)
	for y := 0; y < h; y++ {
		srcRow := rgba.Pix[y*rgba.Stride : y*rgba.Stride+w*4]
		dstRow := dst.Pix[y*dst.Stride : y*dst.Stride+w]
		for x := 0; x < w; x++ {
			off := x * 4
			key := uint32(srcRow[off])<<16 | uint32(srcRow[off+1])<<8 | uint32(srcRow[off+2])
			dstRow[x] = unique[key]
		}
	}
	return dst, true
}

type codexQuantBin struct {
	idx     uint16
	r, g, b uint8
	count   uint32
	sumR    uint64
	sumG    uint64
	sumB    uint64
	weight  float64
}

type codexQuantBox struct {
	bins        []codexQuantBin
	minR, maxR  uint8
	minG, maxG  uint8
	minB, maxB  uint8
	totalWeight float64
}

func (b *codexQuantBox) recompute() {
	b.minR, b.minG, b.minB = 255, 255, 255
	b.maxR, b.maxG, b.maxB = 0, 0, 0
	b.totalWeight = 0
	for i := range b.bins {
		bin := b.bins[i]
		if bin.r < b.minR {
			b.minR = bin.r
		}
		if bin.r > b.maxR {
			b.maxR = bin.r
		}
		if bin.g < b.minG {
			b.minG = bin.g
		}
		if bin.g > b.maxG {
			b.maxG = bin.g
		}
		if bin.b < b.minB {
			b.minB = bin.b
		}
		if bin.b > b.maxB {
			b.maxB = bin.b
		}
		b.totalWeight += bin.weight
	}
}

func (b *codexQuantBox) maxRange() (int, int) {
	rr := int(b.maxR - b.minR)
	rg := int(b.maxG - b.minG)
	rb := int(b.maxB - b.minB)
	if rg >= rr && rg >= rb {
		return rg, 1
	}
	if rr >= rb {
		return rr, 0
	}
	return rb, 2
}

func (b *codexQuantBox) score() float64 {
	if len(b.bins) <= 1 {
		return 0
	}
	mr, _ := b.maxRange()
	if mr == 0 {
		return 0
	}
	return float64(mr*mr) * (1.0 + math.Log2(b.totalWeight+1.0))
}

// codexQuantizeToPaletted256 performs deterministic, zero-dither 8-bit 256-color
// quantization with chroma and background-contrast weighting so sparse syntax
// highlighting text (e.g. red/green code on dark IDE backgrounds) stays crisp.
// Images with <= 256 unique RGB colors are encoded losslessly.
func codexQuantizeToPaletted256(rgba *image.RGBA) *image.Paletted {
	if pal, ok := codexTryLosslessPaletted256(rgba); ok {
		return pal
	}
	w, h := rgba.Rect.Dx(), rgba.Rect.Dy()

	// Build 15-bit RGB555 histogram with exact 8-bit centroids.
	var counts [32768]uint32
	var sumR, sumG, sumB [32768]uint64
	for y := 0; y < h; y++ {
		row := rgba.Pix[y*rgba.Stride : y*rgba.Stride+w*4]
		for x := 0; x < len(row); x += 4 {
			r, g, b := row[x], row[x+1], row[x+2]
			idx := (uint16(r>>3) << 10) | (uint16(g>>3) << 5) | uint16(b>>3)
			counts[idx]++
			sumR[idx] += uint64(r)
			sumG[idx] += uint64(g)
			sumB[idx] += uint64(b)
		}
	}

	// Identify dominant background bin for foreground contrast weighting.
	var bgIdx uint16
	var bgCount uint32
	nonEmpty := 0
	for i := range counts {
		if c := counts[i]; c > 0 {
			nonEmpty++
			if c > bgCount {
				bgCount = c
				bgIdx = uint16(i)
			}
		}
	}
	bgDenom := uint64(bgCount)
	if bgDenom == 0 {
		bgDenom = 1
	}
	bgR := int(sumR[bgIdx] / bgDenom)
	bgG := int(sumG[bgIdx] / bgDenom)
	bgB := int(sumB[bgIdx] / bgDenom)

	bins := make([]codexQuantBin, 0, nonEmpty)
	for i := range counts {
		c := counts[i]
		if c == 0 {
			continue
		}
		r := uint8((sumR[i] + uint64(c)/2) / uint64(c))
		g := uint8((sumG[i] + uint64(c)/2) / uint64(c))
		b := uint8((sumB[i] + uint64(c)/2) / uint64(c))
		chroma := max(int(r), max(int(g), int(b))) - min(int(r), min(int(g), int(b)))
		bgDist := absInt(int(r)-bgR) + absInt(int(g)-bgG) + absInt(int(b)-bgB)
		wt := math.Log2(float64(c)+1.0) * (1.0 + float64(chroma)/64.0 + float64(bgDist)/192.0)
		bins = append(bins, codexQuantBin{
			idx:    uint16(i),
			r:      r,
			g:      g,
			b:      b,
			count:  c,
			sumR:   sumR[i],
			sumG:   sumG[i],
			sumB:   sumB[i],
			weight: wt,
		})
	}

	boxes := make([]codexQuantBox, 1, 256)
	boxes[0] = codexQuantBox{bins: bins}
	boxes[0].recompute()

	for len(boxes) < 256 {
		bestIdx := -1
		bestScore := 0.0
		for i := range boxes {
			sc := boxes[i].score()
			if sc > bestScore {
				bestScore = sc
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			break
		}
		box := &boxes[bestIdx]
		_, axis := box.maxRange()
		slices.SortFunc(box.bins, func(a, b codexQuantBin) int {
			var da, db uint8
			switch axis {
			case 0:
				da, db = a.r, b.r
			case 1:
				da, db = a.g, b.g
			default:
				da, db = a.b, b.b
			}
			if da != db {
				return int(da) - int(db)
			}
			return int(a.idx) - int(b.idx)
		})
		half := box.totalWeight / 2.0
		acc := 0.0
		split := 1
		for i := 0; i < len(box.bins)-1; i++ {
			acc += box.bins[i].weight
			if acc >= half {
				split = i + 1
				break
			}
		}
		right := codexQuantBox{bins: box.bins[split:]}
		box.bins = box.bins[:split]
		box.recompute()
		right.recompute()
		boxes = append(boxes, right)
	}

	palColors := make([]color.RGBA, 0, len(boxes))
	for i := range boxes {
		var sr, sg, sb, sc uint64
		for _, bin := range boxes[i].bins {
			sr += bin.sumR
			sg += bin.sumG
			sb += bin.sumB
			sc += uint64(bin.count)
		}
		if sc == 0 {
			continue
		}
		palColors = append(palColors, color.RGBA{
			R: uint8((sr + sc/2) / sc),
			G: uint8((sg + sc/2) / sc),
			B: uint8((sb + sc/2) / sc),
			A: 255,
		})
	}
	slices.SortFunc(palColors, func(a, b color.RGBA) int {
		ka := uint32(a.R)<<16 | uint32(a.G)<<8 | uint32(a.B)
		kb := uint32(b.R)<<16 | uint32(b.G)<<8 | uint32(b.B)
		if ka < kb {
			return -1
		}
		if ka > kb {
			return 1
		}
		return 0
	})

	pal := make(color.Palette, len(palColors))
	for i, c := range palColors {
		pal[i] = c
	}

	// Precompute RGB555 -> palette index LUT for non-empty bins only.
	var lut [32768]uint8
	for i := range counts {
		if counts[i] == 0 {
			continue
		}
		c := uint64(counts[i])
		r := int((sumR[i] + c/2) / c)
		g := int((sumG[i] + c/2) / c)
		b := int((sumB[i] + c/2) / c)
		best := 0
		bestDist := math.MaxInt
		for pi, pc := range palColors {
			dr := r - int(pc.R)
			dg := g - int(pc.G)
			db := b - int(pc.B)
			d := dr*dr + dg*dg + db*db
			if d < bestDist {
				bestDist = d
				best = pi
				if d == 0 {
					break
				}
			}
		}
		lut[i] = uint8(best)
	}

	dst := image.NewPaletted(image.Rect(0, 0, w, h), pal)
	for y := 0; y < h; y++ {
		srcRow := rgba.Pix[y*rgba.Stride : y*rgba.Stride+w*4]
		dstRow := dst.Pix[y*dst.Stride : y*dst.Stride+w]
		for x := 0; x < w; x++ {
			off := x * 4
			idx := (uint16(srcRow[off]>>3) << 10) | (uint16(srcRow[off+1]>>3) << 5) | uint16(srcRow[off+2]>>3)
			dstRow[x] = lut[idx]
		}
	}
	return dst
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// codexTriangleResize scales src to w x h with a separable triangle (linear)
// filter widened by the downscale ratio, matching Codex's Rust image crate.
func codexTriangleResize(src image.Image, w, h int) *image.RGBA {
	b := src.Bounds()
	rgba, ok := src.(*image.RGBA)
	if !ok || rgba.Rect.Min != (image.Point{}) {
		rgba = image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
		draw.Draw(rgba, rgba.Rect, src, b.Min, draw.Src)
	}
	sw, sh := b.Dx(), b.Dy()
	mid := make([]float32, w*sh*4)
	for x, k := range codexTriangleWeights(sw, w) {
		for y := 0; y < sh; y++ {
			row := rgba.Pix[y*rgba.Stride:]
			var r, g, bl, a float32
			for i, wt := range k.w {
				p := row[(k.from+i)*4:]
				r += wt * float32(p[0])
				g += wt * float32(p[1])
				bl += wt * float32(p[2])
				a += wt * float32(p[3])
			}
			o := (y*w + x) * 4
			mid[o], mid[o+1], mid[o+2], mid[o+3] = r, g, bl, a
		}
	}
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	for y, k := range codexTriangleWeights(sh, h) {
		for x := 0; x < w; x++ {
			var c [4]float32
			for i, wt := range k.w {
				o := ((k.from+i)*w + x) * 4
				c[0] += wt * mid[o]
				c[1] += wt * mid[o+1]
				c[2] += wt * mid[o+2]
				c[3] += wt * mid[o+3]
			}
			o := y*dst.Stride + x*4
			for ch := range c {
				dst.Pix[o+ch] = uint8(math.Min(math.Max(math.Round(float64(c[ch])), 0), 255))
			}
			for ch := 0; ch < 3; ch++ {
				dst.Pix[o+ch] = min(dst.Pix[o+ch], dst.Pix[o+3])
			}
		}
	}
	return dst
}

type codexTriangleTap struct {
	from int
	w    []float32
}

func codexTriangleWeights(src, n int) []codexTriangleTap {
	ratio := float64(src) / float64(n)
	scale := math.Max(ratio, 1)
	support := scale
	taps := make([]codexTriangleTap, n)
	for i := range taps {
		center := (float64(i) + 0.5) * ratio
		from := max(int(math.Floor(center-support)), 0)
		to := min(int(math.Ceil(center+support)), src)
		var ws []float32
		var sum float64
		for j := from; j < to; j++ {
			wt := math.Max(1-math.Abs((float64(j)+0.5-center)/scale), 0)
			ws = append(ws, float32(wt))
			sum += wt
		}
		if sum == 0 {
			j := min(max(int(center), 0), src-1)
			taps[i] = codexTriangleTap{from: j, w: []float32{1}}
			continue
		}
		for k := range ws {
			ws[k] = float32(float64(ws[k]) / sum)
		}
		taps[i] = codexTriangleTap{from: from, w: ws}
	}
	return taps
}
