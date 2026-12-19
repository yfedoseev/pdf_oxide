//go:build cgo

// Goroutines sharing one document read what one goroutine reads.
//
// The Rust suite pins the semantics; this pins the binding used the way a Go
// caller uses it: one *PdfDocument, many goroutines, every page once. The
// fixture carries the hazards of the concurrency defects that returned another
// page's text with no error.

package pdfoxide

import (
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestGoroutinesSharingADocumentReadWhatOneReads(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "tests", "fixtures", "concurrency_hazards.pdf"))
	if err != nil {
		t.Fatalf("fixture: %v", err)
	}
	surfaces := map[string]func(*PdfDocument, int) (string, error){
		"ExtractText": (*PdfDocument).ExtractText,
		"ToMarkdown":  (*PdfDocument).ToMarkdown,
		"ToHtml":      (*PdfDocument).ToHtml,
	}
	for name, surface := range surfaces {
		// The fixture has a page-tree kid the file lacks: that page reports an
		// error, and it must be the same error on every goroutine.
		read := func(doc *PdfDocument, page int) (string, error) {
			text, err := surface(doc, page)
			if err != nil {
				text = "error: " + err.Error()
			}
			return text, nil
		}
		serial, err := OpenFromBytes(data)
		if err != nil {
			t.Fatalf("open: %v", err)
		}
		n, err := serial.PageCount()
		if err != nil {
			t.Fatalf("page count: %v", err)
		}
		want := make([]string, n)
		for i := 0; i < n; i++ {
			want[i], _ = read(serial, i)
		}
		serial.Close()

		shared, err := OpenFromBytes(data)
		if err != nil {
			t.Fatalf("open: %v", err)
		}
		got := make([]string, n)
		var wg sync.WaitGroup
		pages := make(chan int)
		for w := 0; w < 8; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range pages {
					got[i], _ = read(shared, i)
				}
			}()
		}
		for i := 0; i < n; i++ {
			pages <- i
		}
		close(pages)
		wg.Wait()
		shared.Close()

		var differ []int
		for i := range want {
			if got[i] != want[i] {
				differ = append(differ, i)
			}
		}
		if len(differ) > 0 {
			t.Errorf("%s: %d of %d pages differ from the serial read, first %v", name, len(differ), n, differ[:min(len(differ), 10)])
		}
	}
}
