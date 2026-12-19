//go:build cgo

package pdfoxide

import "testing"

// The images a page paints are listed with their size and placement without
// decoding them. Surface only: the reading is tested in Rust.
func TestPageImageHandlesListThePaintedImages(t *testing.T) {
	doc, err := Open("../tests/fixtures/image_placements.pdf")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer doc.Close()
	got, err := doc.PageImageHandles(0)
	if err != nil {
		t.Fatalf("PageImageHandles: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("want three images, got %d", len(got))
	}
	first := got[0]
	if first.Width != 16 || first.Height != 16 || first.Colorspace != "DeviceGray" || first.BitsPerComponent != 8 {
		t.Errorf("first image %+v", first)
	}
	if first.Matrix != [6]float32{200, 0, 0, 100, 50, 60} || first.BBox != (Rect{X: 50, Y: 60, Width: 200, Height: 100}) {
		t.Errorf("first placement %+v", first)
	}
	if got[1].Rotation != 90 || got[1].IsInline || !got[2].IsInline {
		t.Errorf("placements %+v", got)
	}
	if _, err := doc.PageImageHandles(9); err == nil {
		t.Errorf("a page past the end is refused")
	}
}
