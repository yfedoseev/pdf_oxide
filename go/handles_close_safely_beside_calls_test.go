//go:build cgo

package pdfoxide

import (
	"errors"
	"os"
	"sync"
	"testing"
)

// A handle closed while other goroutines use it finishes those calls first:
// each call either runs on the live handle or reports it closed, and the
// close never frees a handle a call is still reading.
func TestACertificateClosedBesideReadsLetsThemFinish(t *testing.T) {
	p12, err := os.ReadFile("../tests/fixtures/test_signing.p12")
	if err != nil {
		t.Fatalf("fixture: %v", err)
	}
	for round := 0; round < 20; round++ {
		cert, err := LoadCertificate(p12, "testpass")
		if err != nil {
			t.Fatalf("LoadCertificate: %v", err)
		}
		var wg sync.WaitGroup
		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := 0; i < 50; i++ {
					subject, err := cert.Subject()
					if err == nil && subject == "" {
						t.Errorf("a live certificate read an empty subject")
						return
					}
					if err != nil && !errors.Is(err, ErrInternal) {
						t.Errorf("a read beside a close failed oddly: %v", err)
						return
					}
				}
			}()
		}
		cert.Close()
		wg.Wait()
		cert.Close() // a second close is harmless
	}
}
