//go:build cgo

package pdfoxide

import (
	"path/filepath"
	"testing"
)

func fixturePath(name string) string {
	return filepath.Join("..", "tests", "fixtures", name)
}

func TestOpenWithPasswordRejectsAWrongPassword(t *testing.T) {
	doc, err := OpenWithPassword(fixturePath("encrypted_needs_password.pdf"), "totally-wrong-password")
	if err == nil {
		doc.Close()
		t.Fatal("a wrong password returned a document")
	}
}

func TestOpenWithPasswordAcceptsTheEmptyUserPassword(t *testing.T) {
	doc, err := OpenWithPassword(fixturePath("encrypted_cid_truetype.pdf"), "")
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer doc.Close()
	if n, err := doc.PageCount(); err != nil || n < 1 {
		t.Fatalf("page count %d, err %v", n, err)
	}
}

func TestOpenFromBytesRejectsEmptyAndNilInput(t *testing.T) {
	if _, err := OpenFromBytes(nil); err == nil {
		t.Fatal("nil bytes opened")
	}
	if _, err := OpenFromBytes([]byte{}); err == nil {
		t.Fatal("empty bytes opened")
	}
	if _, err := OpenFromBytes([]byte("this is not a pdf")); err == nil {
		t.Fatal("non-PDF bytes opened")
	}
}
