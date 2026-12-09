//go:build unit

package service

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	coderws "github.com/coder/websocket"
	"github.com/gin-gonic/gin"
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
		// High-entropy noise PNG has <30% flat/UI blocks so adaptive encoder routes it to JPEG q=85.
		require.Equal(t, "image/jpeg", mime)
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

	t.Run("detail_original_keeps_2200x1100_dimensions", func(t *testing.T) {
		// Compact 2200x1100 (<=160KB) under detail="original" stays completely untouched.
		compact2200 := makeFlatTestPNGDataURL(t, 2200, 1100)
		bodyCompact := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","detail":"original","image_url":%q}]}]}`, compact2200))
		outCompact, changedCompact := fitOpenAICodexInlineImages(oauthAccount, bodyCompact)
		require.False(t, changedCompact)
		require.Equal(t, bodyCompact, outCompact)

		// Bulky 2200x1100 (>160KB) under detail="original" re-encodes without shrinking dimensions.
		bodyBulky := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","detail":"original","image_url":%q}]}]}`, oversizedPNG))
		outBulky, changedBulky := fitOpenAICodexInlineImages(oauthAccount, bodyBulky)
		require.True(t, changedBulky)
		require.Less(t, len(outBulky), len(bodyBulky))
		_, w, h := decodeDataURLDimensions(t, gjson.GetBytes(outBulky, "input.0.content.0.image_url").String())
		require.Equal(t, 2200, w)
		require.Equal(t, 1100, h)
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

func make1080pDarkIDEWithRedGreenTextPNG(t *testing.T) (*image.RGBA, []byte, []image.Point) {
	t.Helper()
	const w, h = 1920, 1080
	img := image.NewRGBA(image.Rect(0, 0, w, h))

	// Realistic 1080p dark IDE + embedded smooth browser/image preview (>1MB raw RGBA PNG):
	// - Dark editor canvas (#1e1e1e), sidebar (#252526), subtle smooth top/status gradients
	// - Embedded smooth multi-tone browser preview (continuous tones >256 unique RGB colors,
	//   realistic smooth shading rather than artificial pixel-alternating XOR static)
	// - Dense anti-aliased monospace code lines with sharp red (#f14c4c) & green (#4ec9b0) tokens
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var r, g, b uint8 = 30, 30, 30
			switch {
			case y < 44:
				// Smooth title/tab bar gradient
				r = uint8(42 + (x*18)/w)
				g = uint8(43 + (y*12)/44)
				b = uint8(48 + (x*16)/w)
			case y >= h-28:
				// Status bar blue gradient
				r = uint8(0 + (x*12)/w)
				g = uint8(116 + (x*16)/w)
				b = uint8(198 + (x*24)/w)
			case x < 280:
				// Sidebar with subtle depth gradient near divider
				shade := uint8(37)
				if x > 264 {
					shade = uint8(37 - (x-264)/2)
				}
				r, g, b = shade, shade, shade+1
			case x >= 1180 && y >= 72 && y < 1012:
				// Smooth embedded browser/preview card with rich smooth 2D color gradients
				// (thousands of unique 24-bit RGB colors, high raw RGBA PNG size, smooth contours).
				px := float64(x-1180) / 720.0
				py := float64(y-72) / 940.0
				wave := 0.5 + 0.5*(px*(1-px)*4.0)*(py*(1-py)*4.0)
				r = uint8(45 + 175*px*wave + 20*py)
				g = uint8(55 + 160*py + 35*(1-px)*wave)
				b = uint8(80 + 145*(1-px*0.6)*(0.4+0.6*py))
			}
			off := y*img.Stride + x*4
			img.Pix[off], img.Pix[off+1], img.Pix[off+2], img.Pix[off+3] = r, g, b, 255
		}
	}

	// Render dense anti-aliased syntax-highlighted monospace code lines across editor pane.
	redColor := color.RGBA{R: 241, G: 76, B: 76, A: 255}
	greenColor := color.RGBA{R: 78, G: 201, B: 176, A: 255}
	var fgPixels []image.Point
	state := uint32(0x9e3779b9)
	for row := 0; row < 48; row++ {
		baseY := 56 + row*20
		for col := 0; col < 92; col++ {
			baseX := 296 + col*9
			state ^= state << 13
			state ^= state >> 17
			state ^= state << 5
			if state%7 == 0 {
				continue // word spacing
			}
			var c color.RGBA
			recordFG := false
			switch state % 8 {
			case 0:
				c = redColor
				recordFG = true
			case 1:
				c = greenColor
				recordFG = true
			case 2:
				c = color.RGBA{R: 86, G: 156, B: 214, A: 255}
			case 3:
				c = color.RGBA{R: 220, G: 220, B: 170, A: 255}
			case 4:
				c = color.RGBA{R: 197, G: 134, B: 192, A: 255}
			default:
				c = color.RGBA{R: 212, G: 212, B: 212, A: 255}
			}
			for gy := 0; gy < 13; gy++ {
				for gx := 0; gx < 7; gx++ {
					px, py := baseX+gx, baseY+gy
					if ((state>>(uint((gx*3+gy)%24)))&1) == 0 && (gx == 1 || gx == 4 || gy == 2 || gy == 6 || gy == 10) {
						img.SetRGBA(px, py, c)
						if recordFG {
							fgPixels = append(fgPixels, image.Pt(px, py))
						}
						// Smooth subpixel anti-alias edge (creates hundreds of blended shades around glyphs)
						if gx+1 < 7 {
							alpha := int(30 + ((state >> 5) & 63))
							blend := color.RGBA{
								R: uint8((int(c.R)*alpha + 30*(255-alpha)) / 255),
								G: uint8((int(c.G)*alpha + 30*(255-alpha)) / 255),
								B: uint8((int(c.B)*alpha + 30*(255-alpha)) / 255),
								A: 255,
							}
							img.SetRGBA(px+1, py, blend)
						}
					}
				}
			}
		}
	}

	var raw bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.DefaultCompression}
	require.NoError(t, enc.Encode(&raw, img))
	require.Greater(t, raw.Len(), codexImageReencodeMinRawBytes, "fixture must exceed 160KB trigger")
	return img, raw.Bytes(), fgPixels
}

func TestFitOpenAICodexInlineImages_Adaptive1080pDarkIDEWithRedGreenText(t *testing.T) {
	defaultCodexImageFitCache.reset()
	account := codexOAuthImageTestAccount()

	origImg, origRaw, fgPixels := make1080pDarkIDEWithRedGreenTextPNG(t)
	require.NotEmpty(t, fgPixels)
	origURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(origRaw)
	body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","detail":"auto","image_url":%q}]}]}`, origURL))

	out, changed := fitOpenAICodexInlineImages(account, body)
	require.True(t, changed, "1080p IDE PNG >160KB must trigger adaptive palette PNG compression")

	newURL := gjson.GetBytes(out, "input.0.content.0.image_url").String()
	mime, w, h := decodeDataURLDimensions(t, newURL)
	require.Equal(t, "image/png", mime, "UI/code screenshot must stay image/png (never 4:2:0 JPEG)")
	require.Equal(t, 1920, w)
	require.Equal(t, 1080, h)

	comma := strings.IndexByte(newURL, ',')
	outRaw, err := base64.StdEncoding.DecodeString(newURL[comma+1:])
	require.NoError(t, err)
	reduction := 1.0 - float64(len(outRaw))/float64(len(origRaw))
	require.GreaterOrEqual(t, reduction, 0.55, "expected >=55%% reduction on 1080p dark IDE PNG, got %.1f%% (%d -> %d)", reduction*100, len(origRaw), len(outRaw))

	decoded, err := png.Decode(bytes.NewReader(outRaw))
	require.NoError(t, err)
	errs := make([]int, 0, len(fgPixels))
	for _, pt := range fgPixels {
		or, og, ob, _ := origImg.At(pt.X, pt.Y).RGBA()
		dr, dg, db, _ := decoded.At(pt.X, pt.Y).RGBA()
		maxChErr := max(
			absInt(int(or>>8)-int(dr>>8)),
			max(absInt(int(og>>8)-int(dg>>8)), absInt(int(ob>>8)-int(db>>8))),
		)
		errs = append(errs, maxChErr)
	}
	slices.Sort(errs)
	p95 := errs[(len(errs)*95)/100]
	require.LessOrEqual(t, p95, 12, "red/green text P95 max-channel error must be <=12, got %d", p95)
}

func TestFitOpenAICodexInlineImages_PhotoJPEGTransparentPNGAndDoubleCallIdempotency(t *testing.T) {
	defaultCodexImageFitCache.reset()
	account := codexOAuthImageTestAccount()

	t.Run("continuous_tone_photo_png_reencodes_as_jpeg_same_size", func(t *testing.T) {
		photoURL := makeTestPNGDataURL(t, 640, 480) // >160KB high-entropy opaque PNG within 2048px
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, photoURL))
		out, changed := fitOpenAICodexInlineImages(account, body)
		require.True(t, changed)
		newURL := gjson.GetBytes(out, "input.0.content.0.image_url").String()
		mime, w, h := decodeDataURLDimensions(t, newURL)
		require.Equal(t, "image/jpeg", mime)
		require.Equal(t, 640, w)
		require.Equal(t, 480, h)
	})

	t.Run("transparent_png_stays_lossless_png_with_alpha", func(t *testing.T) {
		img := image.NewNRGBA(image.Rect(0, 0, 800, 600))
		for y := 0; y < 600; y++ {
			for x := 0; x < 800; x++ {
				alpha := uint8(255)
				if x < 200 {
					alpha = 128
				}
				img.SetNRGBA(x, y, color.NRGBA{R: uint8(x % 256), G: uint8(y % 256), B: uint8((x + y) % 256), A: alpha})
			}
		}
		var uncompressed bytes.Buffer
		enc := png.Encoder{CompressionLevel: png.NoCompression}
		require.NoError(t, enc.Encode(&uncompressed, img))
		alphaURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(uncompressed.Bytes())
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, alphaURL))

		out, changed := fitOpenAICodexInlineImages(account, body)
		require.True(t, changed)
		newURL := gjson.GetBytes(out, "input.0.content.0.image_url").String()
		mime, w, h := decodeDataURLDimensions(t, newURL)
		require.Equal(t, "image/png", mime)
		require.Equal(t, 800, w)
		require.Equal(t, 600, h)
		comma := strings.IndexByte(newURL, ',')
		outRaw, err := base64.StdEncoding.DecodeString(newURL[comma+1:])
		require.NoError(t, err)
		dec, err := png.Decode(bytes.NewReader(outRaw))
		require.NoError(t, err)
		_, _, _, a := dec.At(50, 50).RGBA()
		require.Equal(t, uint32(128), a>>8, "alpha channel must be preserved losslessly")
	})

	t.Run("double_call_forward_to_buildUpstreamRequest_is_idempotent_zero_reencode", func(t *testing.T) {
		defaultCodexImageFitCache.reset()
		_, origRaw, _ := make1080pDarkIDEWithRedGreenTextPNG(t)
		origURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(origRaw)
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","stream":true,"input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, origURL))

		before := codexImageRefitCount.Load()
		out1, changed1 := fitOpenAICodexInlineImages(account, body)
		require.True(t, changed1)
		afterFirst := codexImageRefitCount.Load()
		require.Equal(t, before+1, afterFirst)

		// Second call on already-fitted body (simulates Forward:830 -> buildUpstreamRequest:1613)
		// must hit self-idempotent cache entry with zero re-decode and unchanged bytes.
		out2, changed2 := fitOpenAICodexInlineImages(account, out1)
		require.False(t, changed2)
		require.Equal(t, out1, out2)
		require.Equal(t, afterFirst, codexImageRefitCount.Load(), "second call on fitted output must never decode or re-encode")

		// Context flag WithOpenAICodexImagesFitted skips image fitting inside buildUpstreamRequest.
		gin.SetMode(gin.TestMode)
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(body))
		svc := &OpenAIGatewayService{}
		req, err := svc.buildUpstreamRequest(WithOpenAICodexImagesFitted(context.Background()), c, account, out1, "tok", true, "", true)
		require.NoError(t, err)
		require.NotNil(t, req)
		require.Equal(t, afterFirst, codexImageRefitCount.Load())
	})
}

func TestOpenAIWSV2Passthrough_FitsInlineImagesOnFirstAndFollowUpFrames(t *testing.T) {
	gin.SetMode(gin.TestMode)
	defaultCodexImageFitCache.reset()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	upstream := newStagedPassthroughConn()
	cfg := passthroughLifecycleConfig()
	cfg.Gateway.OpenAIWS.OAuthEnabled = true
	svc := newPassthroughLifecycleService(cfg, upstream)

	account := &Account{
		ID:          7799,
		Name:        "oauth-ws-passthrough-img",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-ws-img"},
		Extra: map[string]any{
			"openai_oauth_responses_websockets_v2_enabled": true,
			"openai_oauth_responses_websockets_v2_mode":    OpenAIWSIngressModePassthrough,
		},
	}

	serverErr := make(chan error, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, acceptErr := coderws.Accept(w, r, &coderws.AcceptOptions{CompressionMode: coderws.CompressionContextTakeover})
		if acceptErr != nil {
			serverErr <- acceptErr
			return
		}
		defer func() { _ = conn.CloseNow() }()
		conn.SetReadLimit(16 << 20)

		msgType, firstMessage, readErr := ReadOpenAIWSClientMessage(
			ctx,
			conn,
			3*time.Second,
			coderws.StatusPolicyViolation,
			"missing first response.create message",
		)
		if readErr != nil {
			serverErr <- readErr
			return
		}
		if msgType != coderws.MessageText {
			serverErr <- fmt.Errorf("unexpected first frame type: %v", msgType)
			return
		}
		rec := httptest.NewRecorder()
		ginCtx, _ := gin.CreateTestContext(rec)
		req := r.Clone(ctx)
		req.Header = req.Header.Clone()
		ginCtx.Request = req
		serverErr <- svc.ProxyResponsesWebSocketFromClient(ctx, ginCtx, conn, account, "tok-oauth", firstMessage, nil)
	}))
	defer server.Close()

	wsURL := "ws" + strings.TrimPrefix(server.URL, "http")
	client, _, err := coderws.Dial(ctx, wsURL, &coderws.DialOptions{
		HTTPHeader: http.Header{
			"User-Agent": []string{"codex_cli_rs/0.167.0"},
		},
	})
	require.NoError(t, err)
	defer func() { _ = client.CloseNow() }()
	client.SetReadLimit(16 << 20)

	imgURL1 := makeTestPNGDataURL(t, 640, 480)
	imgURL2 := makeTestPNGDataURL(t, 660, 480)

	// Turn 1: firstClientMessage carries >160KB inline image.
	turn1 := fmt.Sprintf(`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, imgURL1)
	require.NoError(t, client.Write(ctx, coderws.MessageText, []byte(turn1)))

	sent1 := <-upstream.writes
	require.Less(t, len(sent1), len(turn1), "first WS passthrough frame must shrink inline image before sending upstream")
	require.NotEqual(t, imgURL1, gjson.GetBytes(sent1, "input.0.content.0.image_url").String())

	upstream.Send(`{"type":"response.completed","response":{"id":"resp_ws_img_1","model":"gpt-5.4","output":[],"usage":{"input_tokens":5,"output_tokens":2}}}`)
	_, ev1, err := client.Read(ctx)
	require.NoError(t, err)
	require.Equal(t, "response.completed", gjson.GetBytes(ev1, "type").String())

	// Turn 2: follow-up response.create frame carries another >160KB inline image.
	turn2 := fmt.Sprintf(`{"type":"response.create","model":"gpt-5.4","previous_response_id":"resp_ws_img_1","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, imgURL2)
	require.NoError(t, client.Write(ctx, coderws.MessageText, []byte(turn2)))

	sent2 := <-upstream.writes
	require.Less(t, len(sent2), len(turn2), "follow-up WS passthrough response.create frame must shrink inline image before sending upstream")
	require.NotEqual(t, imgURL2, gjson.GetBytes(sent2, "input.0.content.0.image_url").String())

	upstream.Send(`{"type":"response.completed","response":{"id":"resp_ws_img_2","model":"gpt-5.4","output":[],"usage":{"input_tokens":5,"output_tokens":2}}}`)
	_, ev2, err := client.Read(ctx)
	require.NoError(t, err)
	require.Equal(t, "response.completed", gjson.GetBytes(ev2, "type").String())

	_ = client.Close(coderws.StatusNormalClosure, "done")
	select {
	case <-serverErr:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for passthrough handler exit")
	}
}

func TestStripOpenAICodexHistoricalImagesForOverloadRescue(t *testing.T) {
	oauthAcct := &Account{ID: 77, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	apiKeyAcct := &Account{ID: 78, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}

	const (
		img1URL          = "data:image/png;base64,AAAA_IMG_1_HISTORICAL"
		img2URL          = "data:image/png;base64,BBBB_IMG_2_UNSEEN_NEW"
		img3URL          = "data:image/jpeg;base64,CCCC_IMG_3_TOOL_HISTORICAL"
		encryptedPayload = "gAAAAABnEncryptedReasoningBlob+/=XYZ1234567890"
	)

	t.Run("turn1_no_model_output_preserves_user_image", func(t *testing.T) {
		body := []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"read this"},{"type":"input_image","image_url":%q,"detail":"high"}]}]}`, img1URL))
		orig := append([]byte(nil), body...)

		out, stripped, changed := StripOpenAICodexHistoricalImagesForOverloadRescue(oauthAcct, body)
		require.False(t, changed)
		require.Zero(t, stripped)
		require.Equal(t, orig, out)
		require.Equal(t, orig, body)
	})

	t.Run("preserves_unseen_tool_screenshot_after_function_call", func(t *testing.T) {
		body := []byte(fmt.Sprintf(
			`{"model":"gpt-5.4","input":[`+
				`{"type":"message","role":"user","content":[{"type":"input_text","text":"inspect"},{"type":"input_image","image_url":%q}]},`+
				`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"checking"}]},`+
				`{"type":"function_call","call_id":"call_1","name":"screenshot","arguments":"{}"},`+
				`{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"new capture"},{"type":"input_image","image_url":%q}]}`+
				`]}`,
			img1URL, img2URL,
		))
		orig := append([]byte(nil), body...)

		out, stripped, changed := StripOpenAICodexHistoricalImagesForOverloadRescue(oauthAcct, body)
		require.True(t, changed)
		require.Equal(t, 1, stripped)
		require.True(t, gjson.ValidBytes(out))
		require.Equal(t, orig, body, "input slice must never be mutated in place")

		require.Equal(t, "input_text", gjson.GetBytes(out, "input.0.content.1.type").String())
		require.Contains(t, gjson.GetBytes(out, "input.0.content.1.text").String(), "earlier image omitted")
		require.Equal(t, "input_image", gjson.GetBytes(out, "input.3.output.1.type").String())
		require.Equal(t, img2URL, gjson.GetBytes(out, "input.3.output.1.image_url").String())
	})

	t.Run("preserves_latest_user_turn_new_image", func(t *testing.T) {
		body := []byte(fmt.Sprintf(
			`{"model":"gpt-5.4","input":[`+
				`{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]},`+
				`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"saw img1"}]},`+
				`{"type":"message","role":"user","content":[{"type":"input_text","text":"now look at img2"},{"type":"input_image","image_url":%q}]}`+
				`]}`,
			img1URL, img2URL,
		))

		out, stripped, changed := StripOpenAICodexHistoricalImagesForOverloadRescue(oauthAcct, body)
		require.True(t, changed)
		require.Equal(t, 1, stripped)
		require.True(t, gjson.ValidBytes(out))
		require.Equal(t, "input_text", gjson.GetBytes(out, "input.0.content.0.type").String())
		require.Equal(t, "input_image", gjson.GetBytes(out, "input.2.content.1.type").String())
		require.Equal(t, img2URL, gjson.GetBytes(out, "input.2.content.1.image_url").String())
	})

	t.Run("text_only_followup_strips_historical_image_and_keeps_encrypted_content_exact", func(t *testing.T) {
		reasoningItem := fmt.Sprintf(`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"s"}],"encrypted_content":%q}`, encryptedPayload)
		body := []byte(fmt.Sprintf(
			`{"model":"gpt-5.4","store":false,"input":[`+
				`{"type":"message","role":"user","content":[{"type":"input_text","text":"parse table"},{"type":"input_image","image_url":%q,"detail":"original"}]},`+
				`%s,`+
				`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"found 14 items"}]},`+
				`{"type":"function_call","call_id":"call_skill","name":"run_skill","arguments":"{\"n\":14}"},`+
				`{"type":"function_call_output","call_id":"call_skill","output":"skill completed ok"}`+
				`]}`,
			img1URL, reasoningItem,
		))
		orig := append([]byte(nil), body...)

		out, stripped, changed := StripOpenAICodexHistoricalImagesForOverloadRescue(oauthAcct, body)
		require.True(t, changed)
		require.Equal(t, 1, stripped)
		require.True(t, gjson.ValidBytes(out))
		require.Equal(t, orig, body, "input slice must never be mutated in place")
		require.NotContains(t, string(out), "input_image")
		require.Contains(t, string(out), reasoningItem, "reasoning item with encrypted_content must stay byte-for-byte identical")
		require.Equal(t, "input_text", gjson.GetBytes(out, "input.0.content.1.type").String())
		require.Equal(t, "[earlier image omitted due to upstream capacity overload; if you need visual details not already stated in prior messages, ask the user to re-attach the image instead of guessing]", gjson.GetBytes(out, "input.0.content.1.text").String())
		require.Equal(t, "skill completed ok", gjson.GetBytes(out, "input.4.output").String())
	})

	t.Run("custom_tool_call_strips_earlier_user_and_tool_images_but_keeps_later_output", func(t *testing.T) {
		body := []byte(fmt.Sprintf(
			`{"model":"gpt-5.4","input":[`+
				`{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]},`+
				`{"type":"function_call","call_id":"c1","name":"tool1","arguments":"{}"},`+
				`{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":%q}]},`+
				`{"type":"custom_tool_call","call_id":"c2","name":"tool2","input":"go"},`+
				`{"type":"custom_tool_call_output","call_id":"c2","output":[{"type":"input_image","image_url":%q}]}`+
				`]}`,
			img1URL, img3URL, img2URL,
		))

		out, stripped, changed := StripOpenAICodexHistoricalImagesForOverloadRescue(oauthAcct, body)
		require.True(t, changed)
		require.Equal(t, 2, stripped)
		require.True(t, gjson.ValidBytes(out))
		require.Equal(t, "input_text", gjson.GetBytes(out, "input.0.content.0.type").String())
		require.Equal(t, "input_text", gjson.GetBytes(out, "input.2.output.0.type").String())
		require.Equal(t, "input_image", gjson.GetBytes(out, "input.4.output.0.type").String())
		require.Equal(t, img2URL, gjson.GetBytes(out, "input.4.output.0.image_url").String())
	})

	t.Run("non_codex_nil_malformed_and_no_image_are_noops", func(t *testing.T) {
		validWithHistImg := []byte(fmt.Sprintf(
			`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}`,
			img1URL,
		))
		out, stripped, changed := StripOpenAICodexHistoricalImagesForOverloadRescue(apiKeyAcct, validWithHistImg)
		require.False(t, changed)
		require.Zero(t, stripped)
		require.Equal(t, validWithHistImg, out)

		out, stripped, changed = StripOpenAICodexHistoricalImagesForOverloadRescue(nil, validWithHistImg)
		require.False(t, changed)
		require.Zero(t, stripped)
		require.Equal(t, validWithHistImg, out)

		malformed := []byte(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":"x"}]},{"role":"assistant"`)
		out, stripped, changed = StripOpenAICodexHistoricalImagesForOverloadRescue(oauthAcct, malformed)
		require.False(t, changed)
		require.Zero(t, stripped)
		require.Equal(t, malformed, out)

		textOnly := []byte(`{"model":"gpt-5.4","input":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}`)
		out, stripped, changed = StripOpenAICodexHistoricalImagesForOverloadRescue(oauthAcct, textOnly)
		require.False(t, changed)
		require.Zero(t, stripped)
		require.Equal(t, textOnly, out)
	})
}

func TestOpenAIWSV2Passthrough_SkipsFirstFrameFitWhenAlreadyFittedInContext(t *testing.T) {
	gin.SetMode(gin.TestMode)
	defaultCodexImageFitCache.reset()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	upstream := newStagedPassthroughConn()
	cfg := passthroughLifecycleConfig()
	cfg.Gateway.OpenAIWS.OAuthEnabled = true
	svc := newPassthroughLifecycleService(cfg, upstream)
	account := &Account{
		ID:          9012,
		Name:        "oauth-ws-passthrough-img-skip",
		Platform:    PlatformOpenAI,
		Type:        AccountTypeOAuth,
		Status:      StatusActive,
		Schedulable: true,
		Concurrency: 2,
		Credentials: map[string]any{"access_token": "tok-oauth", "chatgpt_account_id": "acct-ws-img-skip"},
		Extra: map[string]any{
			"openai_oauth_responses_websockets_v2_enabled": true,
			"openai_oauth_responses_websockets_v2_mode":    OpenAIWSIngressModePassthrough,
		},
	}

	serverErr := make(chan error, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := coderws.Accept(w, r, &coderws.AcceptOptions{CompressionMode: coderws.CompressionContextTakeover})
		if err != nil {
			serverErr <- err
			return
		}
		defer func() { _ = conn.CloseNow() }()
		conn.SetReadLimit(16 << 20)

		_, firstMessage, readErr := ReadOpenAIWSClientMessage(
			ctx, conn, 3*time.Second, coderws.StatusPolicyViolation, "missing first",
		)
		if readErr != nil {
			serverErr <- readErr
			return
		}
		rec := httptest.NewRecorder()
		ginCtx, _ := gin.CreateTestContext(rec)
		req := r.Clone(ctx)
		req.Header = req.Header.Clone()
		ginCtx.Request = req
		// Mark ctx as already fitted (simulating handler-level WS pre-fit reuse across failover).
		serverErr <- svc.ProxyResponsesWebSocketFromClient(WithOpenAICodexImagesFitted(ctx), ginCtx, conn, account, "tok-oauth", firstMessage, nil)
	}))
	defer server.Close()

	client, _, err := coderws.Dial(ctx, "ws"+strings.TrimPrefix(server.URL, "http"), &coderws.DialOptions{
		HTTPHeader: http.Header{"User-Agent": []string{"codex_cli_rs/0.167.0"}},
	})
	require.NoError(t, err)
	defer func() { _ = client.CloseNow() }()
	client.SetReadLimit(16 << 20)

	imgURL1 := makeTestPNGDataURL(t, 640, 480)
	imgURL2 := makeTestPNGDataURL(t, 660, 480)
	beforeRefits := codexImageRefitCount.Load()

	// Turn 1: ctx carries WithOpenAICodexImagesFitted, so first frame must skip refit.
	turn1 := fmt.Sprintf(`{"type":"response.create","model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, imgURL1)
	require.NoError(t, client.Write(ctx, coderws.MessageText, []byte(turn1)))

	sent1 := <-upstream.writes
	require.Equal(t, imgURL1, gjson.GetBytes(sent1, "input.0.content.0.image_url").String(), "first frame must skip re-fitting when ctx has WithOpenAICodexImagesFitted")
	require.Equal(t, beforeRefits, codexImageRefitCount.Load())

	upstream.Send(`{"type":"response.completed","response":{"id":"resp_skip_1","model":"gpt-5.4","output":[],"usage":{"input_tokens":5,"output_tokens":2}}}`)
	_, ev1, err := client.Read(ctx)
	require.NoError(t, err)
	require.Equal(t, "response.completed", gjson.GetBytes(ev1, "type").String())

	// Turn 2: follow-up client frames must STILL be fitted.
	turn2 := fmt.Sprintf(`{"type":"response.create","model":"gpt-5.4","previous_response_id":"resp_skip_1","input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q}]}]}`, imgURL2)
	require.NoError(t, client.Write(ctx, coderws.MessageText, []byte(turn2)))

	sent2 := <-upstream.writes
	require.Less(t, len(sent2), len(turn2), "follow-up frame must still be fitted")
	require.Equal(t, beforeRefits+1, codexImageRefitCount.Load())

	upstream.Send(`{"type":"response.completed","response":{"id":"resp_skip_2","model":"gpt-5.4","output":[],"usage":{"input_tokens":5,"output_tokens":2}}}`)
	_, ev2, err := client.Read(ctx)
	require.NoError(t, err)
	require.Equal(t, "response.completed", gjson.GetBytes(ev2, "type").String())

	_ = client.Close(coderws.StatusNormalClosure, "done")
	select {
	case <-serverErr:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for passthrough handler exit")
	}
}
