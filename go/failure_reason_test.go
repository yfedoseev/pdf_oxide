package pdfoxide

import (
	"errors"
	"path/filepath"
	"strings"
	"testing"
)

// openReasonFixture opens a one-page document through calls both backends have.
func openReasonFixture(t *testing.T) *PdfDocument {
	t.Helper()
	creator, err := FromText("Failure reasons.\nSecond line of text.")
	if err != nil {
		t.Fatalf("FromText: %v", err)
	}
	defer creator.Close()
	path := filepath.Join(t.TempDir(), "reason.pdf")
	if err := creator.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	doc, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	return doc
}

// A native failure carries the reason the core gave after the sentinel's text,
// and names the exported function that hit it.
func TestAFailureCarriesTheCoreReasonAndItsOperation(t *testing.T) {
	_, err := OpenFromBytes([]byte("not a pdf at all"))
	if err == nil {
		t.Fatal("bytes that are not a PDF opened")
	}
	var e *Error
	if !errors.As(err, &e) {
		t.Fatalf("error is %T, not *Error", err)
	}
	if e.Op != "OpenFromBytes" {
		t.Errorf("Op = %q, want OpenFromBytes", e.Op)
	}
	prefix := sentinelForCode(e.Code).Error() + ": "
	if !strings.HasPrefix(e.Message, prefix) || len(e.Message) == len(prefix) {
		t.Errorf("Message %q does not carry a reason after %q", e.Message, prefix)
	}
	if !errors.Is(err, sentinelForCode(e.Code)) {
		t.Errorf("errors.Is no longer matches the sentinel")
	}
}

// The reason is read on the thread of the failing call: goroutines failing
// concurrently, in two different ways, each get their own call's reason.
func TestConcurrentFailuresEachCarryTheirOwnReason(t *testing.T) {
	doc := openReasonFixture(t)
	defer doc.Close()
	failures := []func() error{
		func() error { _, err := OpenFromBytes([]byte("not a pdf at all")); return err },
		func() error { _, err := doc.ExtractText(9999); return err },
	}
	want := make([]string, len(failures))
	for k, fail := range failures {
		var e *Error
		if !errors.As(fail(), &e) {
			t.Fatalf("failure %d is not an *Error", k)
		}
		want[k] = e.Message
	}
	if want[0] == want[1] {
		t.Fatalf("the two failures share one message (%q); the test cannot tell them apart", want[0])
	}
	const workers = 16
	done := make(chan error, workers)
	for i := 0; i < workers; i++ {
		go func(i int) {
			for j := 0; j < 50; j++ {
				k := (i + j) % len(failures)
				err := failures[k]()
				var e *Error
				if !errors.As(err, &e) || e.Message != want[k] {
					done <- err
					return
				}
			}
			done <- nil
		}(i)
	}
	for i := 0; i < workers; i++ {
		if err := <-done; err != nil {
			t.Fatalf("a failure carried another call's reason: %v", err)
		}
	}
}
