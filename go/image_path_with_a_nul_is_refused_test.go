//go:build cgo

package pdfoxide

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// The C interface reads a path up to its first NUL, so one with a NUL inside
// is refused and no image is written under the shorter name.
func TestAnImagePathWithANulIsRefusedAndWritesNothing(t *testing.T) {
	doc := openSavedText(t, "text")
	img, err := doc.RenderPage(0, 0)
	if errors.Is(err, ErrUnsupported) {
		t.Skip("library built without rendering")
	}
	if err != nil {
		t.Fatalf("RenderPage: %v", err)
	}
	defer img.Close()
	path := filepath.Join(t.TempDir(), "page.png")
	if err := img.SaveToFile(path + "\x00.txt"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("SaveToFile: %v", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Errorf("a file was written at the path before the NUL")
	}
}
