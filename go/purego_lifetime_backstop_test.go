//go:build !cgo

package pdfoxide

import (
	"testing"
	"time"
)

func TestPurego_TheFinalizerClosesAForgottenDocumentAndIsHarmlessAfterClose(t *testing.T) {
	requireLib(t)
	doc, err := Open(makePDF(t))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	finalizeDocument(doc)
	if !doc.IsClosed() {
		t.Fatal("the finalizer left the document open")
	}
	if err := doc.Close(); err != nil {
		t.Fatalf("Close after the finalizer: %v", err)
	}
	finalizeDocument(doc)
}

func TestPurego_TheFinalizerClosesAForgottenEditor(t *testing.T) {
	requireLib(t)
	editor, err := OpenEditor(makePDF(t))
	if err != nil {
		t.Fatalf("OpenEditor: %v", err)
	}
	finalizeEditor(editor)
	if err := editor.acquireWrite(); err != ErrEditorClosed {
		t.Fatalf("the finalizer left the editor open: %v", err)
	}
	editor.Close()
}

func TestPurego_IsClosedDoesNotWaitForReaders(t *testing.T) {
	requireLib(t)
	doc, err := Open(makePDF(t))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer doc.Close()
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
