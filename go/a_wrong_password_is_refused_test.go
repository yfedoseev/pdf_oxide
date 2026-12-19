package pdfoxide

// OpenWithPassword refuses a password that opens the document with neither
// its user nor its owner password with ErrInvalidPassword, on both backends,
// instead of returning a document that is still locked.

import (
	"errors"
	"os"
	"testing"
)

func TestAWrongPasswordIsErrInvalidPassword(t *testing.T) {
	if os.Getenv("CGO_ENABLED") == "0" && os.Getenv("PDF_OXIDE_LIB_PATH") == "" {
		t.Skip("PDF_OXIDE_LIB_PATH not set — skipping purego integration test")
	}
	doc, err := OpenWithPassword("../tests/fixtures/password_locked.pdf", "wrong")
	if err == nil {
		doc.Close()
		t.Fatal("a wrong password returned a document")
	}
	if !errors.Is(err, ErrInvalidPassword) {
		t.Fatalf("want ErrInvalidPassword, got %v", err)
	}
	doc, err = OpenWithPassword("../tests/fixtures/password_locked.pdf", "user-secret")
	if err != nil {
		t.Fatalf("the user password: %v", err)
	}
	doc.Close()
}
