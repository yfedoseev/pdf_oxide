package pdfoxide

// A document prepared for signing is signed into its own empty signature
// field by name; a field the document does not have is an error.

import (
	"os"
	"testing"
)

func signIntoFieldInputs(t *testing.T) ([]byte, *Certificate) {
	t.Helper()
	if os.Getenv("CGO_ENABLED") == "0" && os.Getenv("PDF_OXIDE_LIB_PATH") == "" {
		t.Skip("PDF_OXIDE_LIB_PATH not set — skipping purego integration test")
	}
	pdf, err := os.ReadFile("../tests/fixtures/empty_signature_field.pdf")
	if err != nil {
		t.Fatalf("fixture: %v", err)
	}
	p12, err := os.ReadFile("../tests/fixtures/test_signing.p12")
	if err != nil {
		t.Fatalf("fixture: %v", err)
	}
	cert, err := LoadCertificate(p12, "testpass")
	if err != nil {
		t.Fatalf("LoadCertificate: %v", err)
	}
	t.Cleanup(cert.Close)
	return pdf, cert
}

func TestSigningIntoTheNamedFieldRoundTrips(t *testing.T) {
	pdf, cert := signIntoFieldInputs(t)
	signed, err := SignPdfBytesIntoField(pdf, cert, "Approval", "Approved", "")
	if err != nil {
		t.Fatalf("SignPdfBytesIntoField: %v", err)
	}
	doc, err := OpenFromBytes(signed)
	if err != nil {
		t.Fatalf("OpenFromBytes: %v", err)
	}
	defer doc.Close()
	n, err := doc.SignatureCount()
	if err != nil {
		t.Fatalf("SignatureCount: %v", err)
	}
	if n != 1 {
		t.Fatalf("want one signature, got %d", n)
	}
}

func TestSigningIntoAFieldTheDocumentDoesNotHaveIsAnError(t *testing.T) {
	pdf, cert := signIntoFieldInputs(t)
	if _, err := SignPdfBytesIntoField(pdf, cert, "Missing", "", ""); err == nil {
		t.Fatal("signing into a missing field must fail")
	}
}
