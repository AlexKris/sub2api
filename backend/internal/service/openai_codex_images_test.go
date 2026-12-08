//go:build unit

package service

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func (c *codexImageFitCache) reset() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	clear(c.items)
	c.order.Init()
	c.bytes = 0
}

func makeTestPNGDataURL(t *testing.T, w, h int) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	// Deterministic high-entropy pixels (xorshift32) so PNG byte size scales with pixel count.
	state := uint32(0x12345678)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			off := y*img.Stride + x*4
			img.Pix[off] = uint8(state)
			img.Pix[off+1] = uint8(state >> 8)
			img.Pix[off+2] = uint8(state >> 16)
			img.Pix[off+3] = 255
		}
	}
	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, img))
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func makeFlatTestPNGDataURL(t *testing.T, w, h int) string {
	t.Helper()
	// 1-channel Gray PNG compresses much tighter than a 4-channel RGBA PNG of the same pattern.
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetGray(x, y, color.Gray{Y: uint8((x*7 + y*13) & 0xff)})
		}
	}
	var buf bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.BestCompression}
	require.NoError(t, enc.Encode(&buf, img))
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func makeTestJPEGDataURL(t *testing.T, w, h int, quality int) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := y*img.Stride + x*4
			img.Pix[off] = uint8((x*17 + y*29) & 0xff)
			img.Pix[off+1] = uint8((x*11 ^ y*7) & 0xff)
			img.Pix[off+2] = uint8((x*5 + y*19) & 0xff)
			img.Pix[off+3] = 255
		}
	}
	var buf bytes.Buffer
	require.NoError(t, jpeg.Encode(&buf, img, &jpeg.Options{Quality: quality}))
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func makeAnimatedTestGIFDataURL(t *testing.T, w, h, frames int) string {
	t.Helper()
	pal := color.Palette{
		color.RGBA{0, 0, 0, 255},
		color.RGBA{255, 0, 0, 255},
		color.RGBA{0, 255, 0, 255},
		color.RGBA{0, 0, 255, 255},
		color.RGBA{255, 255, 0, 255},
		color.RGBA{0, 255, 255, 255},
	}
	anim := &gif.GIF{}
	for f := 0; f < frames; f++ {
		frame := image.NewPaletted(image.Rect(0, 0, w, h), pal)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				frame.SetColorIndex(x, y, uint8((x+y*3+f*5)%len(pal)))
			}
		}
		anim.Image = append(anim.Image, frame)
		anim.Delay = append(anim.Delay, 5)
	}
	var buf bytes.Buffer
	require.NoError(t, gif.EncodeAll(&buf, anim))
	return "data:image/gif;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func decodeDataURLDimensions(t *testing.T, dataURL string) (mime string, w, h int) {
	t.Helper()
	comma := strings.IndexByte(dataURL, ',')
	require.Greater(t, comma, 0)
	meta := dataURL[:comma]
	require.True(t, strings.HasPrefix(meta, "data:"))
	require.True(t, strings.HasSuffix(meta, ";base64"))
	mime = strings.TrimSuffix(strings.TrimPrefix(meta, "data:"), ";base64")
	raw, err := base64.StdEncoding.DecodeString(dataURL[comma+1:])
	require.NoError(t, err)
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	require.NoError(t, err)
	return mime, cfg.Width, cfg.Height
}

func codexOAuthImageTestAccount() *Account {
	return &Account{
		ID:       7701,
		Platform: PlatformOpenAI,
		Type:     AccountTypeOAuth,
		Credentials: map[string]any{
			"chatgpt_account_id": "acct-img",
		},
	}
}

func TestCodexImageLimitsTargetSize(t *testing.T) {
	auto, ok := resolveCodexImageLimits("auto")
	require.True(t, ok)
	require.Equal(t, codexImageLimits{side: 2048, patches: 2500}, auto)

	high, ok := resolveCodexImageLimits("high")
	require.True(t, ok)
	require.Equal(t, auto, high)

	empty, ok := resolveCodexImageLimits("")
	require.True(t, ok)
	require.Equal(t, auto, empty)

	orig, ok := resolveCodexImageLimits("original")
	require.True(t, ok)
	require.Equal(t, codexImageLimits{side: 6000, patches: 10000}, orig)

	_, ok = resolveCodexImageLimits("low")
	require.False(t, ok)

	// Within limits stays unchanged
	w, h := auto.targetSize(1024, 768)
	require.Equal(t, 1024, w)
	require.Equal(t, 768, h)

	// Side > 2048 scales to side first, then checks patches (2048x2048 = 64x64 = 4096 > 2500 -> area scaled)
	w, h = auto.targetSize(3000, 3000)
	require.LessOrEqual(t, w, 2048)
	require.LessOrEqual(t, h, 2048)
	require.True(t, auto.fits(w, h))
	require.Equal(t, 1600, w)
	require.Equal(t, 1600, h)

	// Rectangular image where side=2048 already fits patches (2048x1024 = 64x32 = 2048 <= 2500)
	w, h = auto.targetSize(4096, 2048)
	require.Equal(t, 2048, w)
	require.Equal(t, 1024, h)
	require.True(t, auto.fits(w, h))

	// Original detail allows 4096x2048 untouched (128x64 = 8192 <= 10000)
	w, h = orig.targetSize(4096, 2048)
	require.Equal(t, 4096, w)
	require.Equal(t, 2048, h)
}

func TestFitOpenAICodexInlineImages_ResizesPNGJPEGAndGIF(t *testing.T) {
	defaultCodexImageFitCache.reset()
	account := codexOAuthImageTestAccount()

	t.Run("oversized_png_resized_preserving_other_bytes", func(t *testing.T) {
		pngURL := makeTestPNGDataURL(t, 3200, 400)
		prefix := `{"model":"gpt-5.4","instructions":"keep exact   spacing","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"look"},{"type":"input_image","detail":"auto","image_url":`
		suffix := `}]}],"stream":true}`
		body := []byte(prefix + `"` + pngURL + `"` + suffix)

		out, changed := fitOpenAICodexInlineImages(account, body)
		require.True(t, changed)
		require.Less(t, len(out), len(body))
		require.True(t, bytes.HasPrefix(out, []byte(prefix)), "JSON bytes before image_url must be preserved byte-for-byte")
		require.True(t, bytes.HasSuffix(out, []byte(suffix)), "JSON bytes after image_url must be preserved byte-for-byte")

		newURL := gjson.GetBytes(out, "input.0.content.1.image_url").String()
		mime, w, h := decodeDataURLDimensions(t, newURL)
		require.Equal(t, "image/png", mime)
		require.Equal(t, 2048, w)
		require.Equal(t, 256, h)
	})

	t.Run("oversized_png_keeps_original_when_reencode_not_smaller", func(t *testing.T) {
		pngURL := makeFlatTestPNGDataURL(t, 2400, 300)
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, pngURL))
		out, changed := fitOpenAICodexInlineImages(account, body)
		require.False(t, changed)
		require.Equal(t, body, out)
	})

	t.Run("oversized_jpeg_reencoded_as_jpeg_in_function_output", func(t *testing.T) {
		jpgURL := makeTestJPEGDataURL(t, 2400, 2400, 95)
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_image","detail":"high","image_url":%q}]}]}`, jpgURL))

		out, changed := fitOpenAICodexInlineImages(account, body)
		require.True(t, changed)
		require.Less(t, len(out), len(body))

		newURL := gjson.GetBytes(out, "input.0.output.0.image_url").String()
		mime, w, h := decodeDataURLDimensions(t, newURL)
		require.Equal(t, "image/jpeg", mime)
		require.Equal(t, 1600, w)
		require.Equal(t, 1600, h)
	})

	t.Run("animated_gif_within_dimensions_flattens_to_smaller_png", func(t *testing.T) {
		gifURL := makeAnimatedTestGIFDataURL(t, 128, 128, 12)
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, gifURL))

		out, changed := fitOpenAICodexInlineImages(account, body)
		require.True(t, changed)
		require.Less(t, len(out), len(body))

		newURL := gjson.GetBytes(out, "input.0.content.0.image_url").String()
		mime, w, h := decodeDataURLDimensions(t, newURL)
		require.Equal(t, "image/png", mime)
		require.Equal(t, 128, w)
		require.Equal(t, 128, h)
	})

	t.Run("tiny_single_frame_gif_keeps_original_when_png_not_smaller", func(t *testing.T) {
		// 1x1 GIF is ~35 bytes, smaller than any PNG (~67+ bytes).
		gifURL := makeAnimatedTestGIFDataURL(t, 1, 1, 1)
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, gifURL))

		out, changed := fitOpenAICodexInlineImages(account, body)
		require.False(t, changed)
		require.Equal(t, body, out)
	})
}

func TestFitOpenAICodexInlineImages_UntouchedCases(t *testing.T) {
	defaultCodexImageFitCache.reset()
	oauthAccount := codexOAuthImageTestAccount()
	apiKeyAccount := &Account{ID: 7702, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}
	oversizedPNG := makeTestPNGDataURL(t, 2200, 1100)
	smallPNG := makeTestPNGDataURL(t, 128, 128)

	t.Run("api_key_account_untouched", func(t *testing.T) {
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, oversizedPNG))
		out, changed := fitOpenAICodexInlineImages(apiKeyAccount, body)
		require.False(t, changed)
		require.Equal(t, body, out)
	})

	t.Run("detail_low_untouched", func(t *testing.T) {
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","detail":"low","image_url":%q}]}]}`, oversizedPNG))
		out, changed := fitOpenAICodexInlineImages(oauthAccount, body)
		require.False(t, changed)
		require.Equal(t, body, out)
	})

	t.Run("within_limit_png_untouched", func(t *testing.T) {
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, smallPNG))
		out, changed := fitOpenAICodexInlineImages(oauthAccount, body)
		require.False(t, changed)
		require.Equal(t, body, out)
	})

	t.Run("detail_original_allows_2200x1100_untouched", func(t *testing.T) {
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","detail":"original","image_url":%q}]}]}`, oversizedPNG))
		out, changed := fitOpenAICodexInlineImages(oauthAccount, body)
		require.False(t, changed)
		require.Equal(t, body, out)
	})

	t.Run("webp_and_http_urls_untouched", func(t *testing.T) {
		webpStub := "data:image/webp;base64," + base64.StdEncoding.EncodeToString([]byte("RIFF\x00\x00\x00\x00WEBPVP8 "))
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q},{"type":"input_image","image_url":"https://example.com/a.png"}]}]}`, webpStub))
		out, changed := fitOpenAICodexInlineImages(oauthAccount, body)
		require.False(t, changed)
		require.Equal(t, body, out)
	})
}

func TestFitOpenAICodexInlineImages_CacheHitAndDeltaPrefixMatch(t *testing.T) {
	defaultCodexImageFitCache.reset()
	account := codexOAuthImageTestAccount()
	pngURL := makeTestPNGDataURL(t, 3000, 300)

	turn1 := []byte(fmt.Sprintf(`{"model":"gpt-5.4","instructions":"sys","prompt_cache_key":"pck-img-1","stream":true,"input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q},{"type":"input_text","text":"q1"}]}]}`, pngURL))
	turn2 := []byte(fmt.Sprintf(`{"model":"gpt-5.4","instructions":"sys","prompt_cache_key":"pck-img-1","stream":true,"input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q},{"type":"input_text","text":"q1"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a1"}]},{"type":"message","role":"user","content":[{"type":"input_text","text":"q2"}]}]}`, pngURL))

	beforeRefits := codexImageRefitCount.Load()
	out1, changed1 := fitOpenAICodexInlineImages(account, turn1)
	require.True(t, changed1)
	afterTurn1 := codexImageRefitCount.Load()
	require.Equal(t, beforeRefits+1, afterTurn1, "Turn 1 should refit once")

	out2, changed2 := fitOpenAICodexInlineImages(account, turn2)
	require.True(t, changed2)
	require.Equal(t, afterTurn1, codexImageRefitCount.Load(), "Turn 2 must hit LRU cache without re-decoding")

	// Verify HTTP->WS mode=delta prefix matches across Turn 1 and Turn 2 after image fitting.
	shape1, ok1 := computeCodexWSTurnShape(out1)
	require.True(t, ok1)
	shape2, ok2 := computeCodexWSTurnShape(out2)
	require.True(t, ok2)

	assistantDigest, assistantSig, okA := canonicalCodexWSItemHashFromRaw([]byte(`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a1"}]}`))
	require.True(t, okA)
	kept := &keptCodexWSSocket{
		lastResponseID: "resp_img_1",
		fieldsHash:     shape1.fieldsHash,
		inputHashes:    shape1.itemHashes,
		inputSigs:      shape1.itemSigs,
		outputHashes:   []codexWSItemDigest{assistantDigest},
		outputSigs:     []string{assistantSig},
		outputSealed:   []bool{false},
	}
	deltaMsg, miss, detail := buildCodexWSDeltaMessage(kept, shape2)
	require.Empty(t, miss, "mode=delta must hit after deterministic image resize (detail=%s)", detail)
	require.Equal(t, "resp_img_1", gjson.GetBytes(deltaMsg, "previous_response_id").String())
	require.Equal(t, int64(1), gjson.GetBytes(deltaMsg, "input.#").Int())
}

func TestFitOpenAICodexInlineImages_MalformedAndHeaderBombGuarded(t *testing.T) {
	defaultCodexImageFitCache.reset()
	account := codexOAuthImageTestAccount()

	// Construct a tiny PNG header declaring 20000x20000 RGBA (1.6 GB decoded -> exceeds 320 MiB cap).
	var bomb bytes.Buffer
	bomb.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	var ihdr [13]byte
	binary.BigEndian.PutUint32(ihdr[0:4], 20000)
	binary.BigEndian.PutUint32(ihdr[4:8], 20000)
	ihdr[8] = 8 // bit depth
	ihdr[9] = 6 // RGBA
	var lenBuf [4]byte
	binary.BigEndian.PutUint32(lenBuf[:], 13)
	bomb.Write(lenBuf[:])
	ihdrChunk := append([]byte("IHDR"), ihdr[:]...)
	bomb.Write(ihdrChunk)
	var crcBuf [4]byte
	binary.BigEndian.PutUint32(crcBuf[:], crc32.ChecksumIEEE(ihdrChunk))
	bomb.Write(crcBuf[:])

	bombURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(bomb.Bytes())
	badBase64URL := "data:image/png;base64,!!!not-valid-base64!!!"
	body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q},{"type":"input_image","image_url":%q}]}]}`, bombURL, badBase64URL))

	beforeRefits := codexImageRefitCount.Load()
	out, changed := fitOpenAICodexInlineImages(account, body)
	require.False(t, changed)
	require.Equal(t, body, out)
	require.Equal(t, beforeRefits, codexImageRefitCount.Load(), "header bomb and malformed base64 must never trigger full decode")
}

func TestFitOpenAICodexInlineImages_ConcurrentRaceSafety(t *testing.T) {
	defaultCodexImageFitCache.reset()
	account := codexOAuthImageTestAccount()
	pngURL := makeTestPNGDataURL(t, 3000, 300)
	body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, pngURL))

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, changed := fitOpenAICodexInlineImages(account, body)
			require.True(t, changed)
			require.Less(t, len(out), len(body))
		}()
	}
	wg.Wait()
}

func TestCodexImageHeaderHolds_OverflowSafe(t *testing.T) {
	// 1.5e9 * 1.5e9 * 8 overflows int64 if multiplied naively; must cap at codexImageHoldsMost.
	holds, ok := codexImageHeaderHolds(image.Config{
		ColorModel: color.RGBA64Model,
		Width:      1_500_000_000,
		Height:     1_500_000_000,
	}, "png")
	require.True(t, ok)
	require.Equal(t, codexImageHoldsMost, holds)

	// Zero or negative dimensions must be rejected.
	_, ok = codexImageHeaderHolds(image.Config{ColorModel: color.RGBAModel, Width: 0, Height: 100}, "png")
	require.False(t, ok)
}
