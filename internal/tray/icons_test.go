package tray

import (
	"bytes"
	"image"
	"image/png"
	"testing"
)

func decodeIcon(t *testing.T, b []byte) image.Image {
	t.Helper()
	img, err := png.Decode(bytes.NewReader(b))
	if err != nil {
		t.Fatalf("icon is not a PNG: %v", err)
	}
	return img
}

func TestIcons(t *testing.T) {
	for k := range iconCount {
		c := decodeIcon(t, colorIcons[k])
		if c.Bounds().Dx() != 64 || c.Bounds().Dy() != 64 {
			t.Errorf("color icon %d is %v", k, c.Bounds())
		}
		tmpl := decodeIcon(t, templateIcons[k])
		opaque := 0
		b := tmpl.Bounds()
		for y := b.Min.Y; y < b.Max.Y; y++ {
			for x := b.Min.X; x < b.Max.X; x++ {
				r, g, bl, a := tmpl.At(x, y).RGBA()
				if r|g|bl != 0 {
					t.Fatalf("template icon %d has a non-black pixel at %d,%d", k, x, y)
				}
				if a > 0x8000 {
					opaque++
				}
			}
		}
		// The glyph must be visible but not fill the canvas.
		if total := b.Dx() * b.Dy(); opaque < total/10 || opaque > total*2/3 {
			t.Errorf("template icon %d covers %d of %d pixels", k, opaque, total)
		}
	}
	for a := range iconCount {
		for b := a + 1; b < iconCount; b++ {
			if bytes.Equal(templateIcons[a], templateIcons[b]) || bytes.Equal(colorIcons[a], colorIcons[b]) {
				t.Errorf("icon variants %d and %d are identical", a, b)
			}
		}
	}
}
