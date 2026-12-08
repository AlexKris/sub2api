package service

import (
	"bytes"
	"container/list"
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
)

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
	mime string
	data []byte
}

func (e codexImageFitEntry) dataURL() string {
	if len(e.data) == 0 {
		return ""
	}
	return "data:" + e.mime + ";base64," + base64.StdEncoding.EncodeToString(e.data)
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
	if _, ok := c.items[k]; ok || len(e.data) > codexImageCacheMaxBytes {
		return
	}
	for c.order.Len() > 0 && (c.bytes+len(e.data) > codexImageCacheMaxBytes || len(c.items) >= codexImageCacheMaxEntries) {
		c.dropLocked(c.order.Back())
	}
	c.items[k] = c.order.PushFront(&codexImageCacheItem{key: k, e: e, used: now})
	c.bytes += len(e.data)
}

func (c *codexImageFitCache) dropLocked(el *list.Element) {
	it, ok := c.order.Remove(el).(*codexImageCacheItem)
	if !ok {
		return
	}
	delete(c.items, it.key)
	c.bytes -= len(it.e.data)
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
			j.with, j.changed, j.cached = e.dataURL(), len(e.data) > 0, true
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
		defaultCodexImageFitCache.put(jobs[i].key, *made[jobs[i].key])
	}
	for _, i := range todo {
		e := made[jobs[i].key]
		jobs[i].with, jobs[i].changed = e.dataURL(), len(e.data) > 0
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
	if w == cfg.Width && h == cfg.Height && format != "gif" {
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
	if w != cfg.Width || h != cfg.Height {
		src = codexTriangleResize(src, w, h)
	}
	var out bytes.Buffer
	mime := "image/png"
	if format == "jpeg" {
		mime = "image/jpeg"
		err = jpeg.Encode(&out, src, &jpeg.Options{Quality: codexImageJPEGQuality})
	} else {
		err = png.Encode(&out, src)
	}
	if err != nil {
		logger.LegacyPrintf("service.openai_gateway", "[OpenAI] WARN codex_image_fit_skip account_id=%d reason=encode_failed format=%s raw_bytes=%d", accountID, format, len(raw))
		return codexImageFitEntry{}
	}
	// Never inflate an image: if re-encoding is not strictly smaller, keep original bytes.
	if out.Len() >= len(raw) {
		return codexImageFitEntry{}
	}
	return codexImageFitEntry{mime: mime, data: out.Bytes()}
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
