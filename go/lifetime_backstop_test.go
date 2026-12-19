//go:build cgo

package pdfoxide

import (
	"errors"
	"os"
	"testing"
	"time"
)

func sampleDocument(t *testing.T) (*PdfDocument, func()) {
	t.Helper()
	return openCovDoc(t, "# Title\n\nBody text for the lifetime checks.")
}

func TestIsClosedDoesNotWaitForReaders(t *testing.T) {
	doc, cleanup := sampleDocument(t)
	defer cleanup()

	// A reader holds the shared lock; IsClosed only reads, so it must not wait.
	if err := doc.acquireRead(); err != nil {
		t.Fatal(err)
	}
	done := make(chan bool, 1)
	go func() { done <- doc.IsClosed() }()
	select {
	case closed := <-done:
		if closed {
			t.Fatal("an open document reported closed")
		}
	case <-time.After(5 * time.Second):
		doc.mu.RUnlock()
		t.Fatal("IsClosed waited for a reader")
	}
	doc.mu.RUnlock()
}

func TestTheFinalizerClosesAForgottenDocumentAndIsHarmlessAfterClose(t *testing.T) {
	doc, cleanup := sampleDocument(t)
	defer cleanup()
	finalizeDocument(doc)
	if !doc.IsClosed() {
		t.Fatal("the finalizer left the document open")
	}
	// The owner's own Close, and a second finalizer run, must not free twice.
	if err := doc.Close(); err != nil {
		t.Fatalf("Close after the finalizer: %v", err)
	}
	finalizeDocument(doc)
}

func TestTheFinalizerClosesAForgottenEditor(t *testing.T) {
	path := makeTempPDF(t, "# Title\n\nEditable.")
	defer os.Remove(path)
	editor, err := OpenEditor(path)
	if err != nil {
		t.Fatalf("OpenEditor: %v", err)
	}
	finalizeEditor(editor)
	if err := editor.acquireRead(); !errors.Is(err, ErrEditorClosed) {
		t.Fatalf("the finalizer left the editor open: %v", err)
	}
	editor.Close()
}
