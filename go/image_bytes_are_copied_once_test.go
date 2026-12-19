//go:build cgo

package pdfoxide

import (
	"bytes"
	"fmt"
	"testing"
)

// rawImagePDF is one page drawing a 32x32 RGB image (the least size
// extraction keeps) whose samples are stored unfiltered.
func rawImagePDF(samples []byte) []byte {
	content := "q 100 0 0 100 50 50 cm /Im1 Do Q"
	objects := []string{
		"<</Type/Catalog/Pages 2 0 R>>",
		"<</Type/Pages/Kids[3 0 R]/Count 1>>",
		"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Resources<</XObject<</Im1 4 0 R>>>>/Contents 5 0 R>>",
		fmt.Sprintf("<</Type/XObject/Subtype/Image/Width 32/Height 32/ColorSpace/DeviceRGB/BitsPerComponent 8/Length %d>>\nstream\n%s\nendstream", len(samples), samples),
		fmt.Sprintf("<</Length %d>>\nstream\n%s\nendstream", len(content), content),
	}
	var out bytes.Buffer
	out.WriteString("%PDF-1.7\n")
	offsets := make([]int, len(objects))
	for i, body := range objects {
		offsets[i] = out.Len()
		fmt.Fprintf(&out, "%d 0 obj\n%s\nendobj\n", i+1, body)
	}
	xref := out.Len()
	fmt.Fprintf(&out, "xref\n0 %d\n0000000000 65535 f \n", len(objects)+1)
	for _, o := range offsets {
		fmt.Fprintf(&out, "%010d 00000 n \n", o)
	}
	fmt.Fprintf(&out, "trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF", len(objects)+1, xref)
	return out.Bytes()
}

// An extracted image's bytes, read from the list the library holds and
// copied once into Go memory, are the samples the file stores, and stay
// valid after the list is gone.
func TestAnExtractedImageCarriesTheBytesTheFileStores(t *testing.T) {
	samples := make([]byte, 32*32*3)
	for i := range samples {
		samples[i] = byte(i % 251)
	}
	doc, err := OpenFromBytes(rawImagePDF(samples))
	if err != nil {
		t.Fatalf("OpenFromBytes: %v", err)
	}
	defer doc.Close()
	images, err := doc.Images(0)
	if err != nil {
		t.Fatalf("Images: %v", err)
	}
	if len(images) != 1 {
		t.Fatalf("want one image, got %d", len(images))
	}
	if !bytes.Equal(images[0].Data, samples) {
		t.Fatalf("image bytes = %v, want %v", images[0].Data, samples)
	}
	again, err := doc.Images(0)
	if err != nil || !bytes.Equal(again[0].Data, images[0].Data) {
		t.Fatalf("a second read differs: %v %v", again, err)
	}
}
