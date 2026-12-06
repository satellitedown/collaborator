package tray

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
)

// Icons are drawn at init: a cloud with a chip cut-out, plus a status badge
// (filled dot while serving, half-filled ring while busy). Color icons are
// used by StatusNotifierItem hosts; macOS gets black-on-transparent template
// images that the menu bar recolors for light/dark mode.
var (
	colorIcons    [iconCount][]byte
	templateIcons [iconCount][]byte
)

var (
	cloudColor  = color.NRGBA{0x8a, 0xb4, 0xf8, 0xff} // light blue, readable on dark and light panels
	activeColor = color.NRGBA{0x34, 0xa8, 0x53, 0xff}
	busyColor   = color.NRGBA{0xfb, 0xbc, 0x04, 0xff}
	black       = color.NRGBA{0, 0, 0, 0xff}
)

func init() {
	for k := range iconCount {
		colorIcons[k] = renderIcon(k, 64, false)
		templateIcons[k] = renderIcon(k, 32, true)
	}
}

const (
	badgeX, badgeY = 0.80, 0.78
	badgeR         = 0.17
	badgeGap       = 0.23 // cloud is cut away around the badge
)

func inCircle(u, v, cx, cy, r float64) bool {
	return math.Hypot(u-cx, v-cy) <= r
}

// cloud reports whether (u,v) in the unit square is part of the cloud
// silhouette, excluding the chip cut-out.
func cloud(u, v float64) bool {
	in := inCircle(u, v, 0.30, 0.60, 0.18) ||
		inCircle(u, v, 0.52, 0.45, 0.23) ||
		inCircle(u, v, 0.73, 0.62, 0.16) ||
		(u >= 0.30 && u <= 0.73 && v >= 0.50 && v <= 0.78)
	if !in {
		return false
	}
	// Chip: a square hole with a smaller die in the middle.
	du, dv := math.Abs(u-0.51), math.Abs(v-0.58)
	if du <= 0.09 && dv <= 0.09 {
		return du <= 0.04 && dv <= 0.04
	}
	return true
}

// badge reports whether (u,v) is part of the status badge for kind.
func badge(kind iconKind, u, v float64) bool {
	d := math.Hypot(u-badgeX, v-badgeY)
	switch kind {
	case iconActive:
		return d <= badgeR
	case iconBusy:
		return d <= badgeR && (d >= badgeR-0.055 || u <= badgeX)
	}
	return false
}

func renderIcon(kind iconKind, size int, template bool) []byte {
	const ss = 4 // supersampling per axis for anti-aliasing
	img := image.NewNRGBA(image.Rect(0, 0, size, size))
	badgeColor := activeColor
	if kind == iconBusy {
		badgeColor = busyColor
	}
	if template {
		badgeColor = black
	}
	base := cloudColor
	if template {
		base = black
	}
	for y := range size {
		for x := range size {
			var nc, nb int
			for sy := range ss {
				for sx := range ss {
					u := (float64(x) + (float64(sx)+0.5)/ss) / float64(size)
					v := (float64(y) + (float64(sy)+0.5)/ss) / float64(size)
					switch {
					case badge(kind, u, v):
						nb++
					case cloud(u, v) && (kind == iconIdle || math.Hypot(u-badgeX, v-badgeY) > badgeGap):
						nc++
					}
				}
			}
			n := nc + nb
			if n == 0 {
				continue
			}
			mix := func(c, b uint8) uint8 { return uint8((int(c)*nc + int(b)*nb) / n) }
			img.SetNRGBA(x, y, color.NRGBA{
				R: mix(base.R, badgeColor.R),
				G: mix(base.G, badgeColor.G),
				B: mix(base.B, badgeColor.B),
				A: uint8(n * 255 / (ss * ss)),
			})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		panic("tray: encode icon: " + err.Error()) // in-memory encoding of a valid image cannot fail
	}
	return buf.Bytes()
}
