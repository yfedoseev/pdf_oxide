//go:build cgo

package pdfoxide

import (
	"errors"
	"testing"
)

// A failure the binding finds itself, before any native call, carries no
// reason: the one the core keeps from an earlier failure on the thread is
// that call's, not this one's.
func TestAFailureFoundBeforeTheNativeCallCarriesNoEarlierReason(t *testing.T) {
	defer lockOSThread()()
	b, err := NewDocumentBuilder()
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	p, err := b.A4Page()
	if err != nil {
		t.Fatal(err)
	}
	// An earlier native failure on this thread, just before, leaves its
	// reason behind (a successful call would clear it).
	if _, err := OpenFromBytes([]byte("not a pdf at all")); err == nil {
		t.Fatal("bytes that are not a PDF opened")
	}
	_, err = p.Image(nil, 0, 0, 10, 10).Done()
	var e *Error
	if !errors.As(err, &e) {
		t.Fatalf("empty image bytes gave %v, not *Error", err)
	}
	if e.Message != sentinelForCode(e.Code).Error() {
		t.Errorf("Message %q carries another call's reason", e.Message)
	}
}
