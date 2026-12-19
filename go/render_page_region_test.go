//go:build cgo

package pdfoxide

import (
	"errors"
	"testing"
)

func TestRenderingAPageRegionReturnsAnImageOfThatRegion(t *testing.T) {
	doc := openSavedText(t, "A region of this page.")
	img, err := doc.RenderPageRegion(0, 0, 0, 144, 72, 0)
	if errors.Is(err, ErrUnsupported) {
		t.Skip("library built without rendering")
	}
	if err != nil {
		t.Fatalf("RenderPageRegion: %v", err)
	}
	defer img.Close()
	if img.Width <= 0 || img.Height <= 0 {
		t.Fatalf("region image is %dx%d", img.Width, img.Height)
	}
	data, err := img.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	if len(data) < 8 || data[0] != 0x89 || data[1] != 'P' {
		t.Fatalf("region image is not PNG")
	}
}
