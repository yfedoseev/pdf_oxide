package pdfoxide

import (
	"errors"
	"testing"
)

func openSavedText(t *testing.T, text string) *PdfDocument {
	t.Helper()
	doc, err := Open(savedTextPDF(t, text))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { doc.Close() })
	return doc
}

func TestErasingAPageHeaderFooterOrArtifactsSucceeds(t *testing.T) {
	doc := openSavedText(t, "Body text on the only page.")
	for name, erase := range map[string]func(int) error{
		"EraseHeader":    doc.EraseHeader,
		"EraseFooter":    doc.EraseFooter,
		"EraseArtifacts": doc.EraseArtifacts,
	} {
		if err := erase(0); err != nil {
			t.Errorf("%s(0): %v", name, err)
		}
	}
	if _, err := doc.ExtractText(0); err != nil {
		t.Fatalf("ExtractText after erasing: %v", err)
	}
}

func TestErasingOnAClosedDocumentIsRefused(t *testing.T) {
	doc := openSavedText(t, "Body text.")
	doc.Close()
	if err := doc.EraseHeader(0); !errors.Is(err, ErrDocumentClosed) {
		t.Fatalf("expected ErrDocumentClosed, got %v", err)
	}
}

func TestAnUnsignedDocumentHasNoSignaturesToVerify(t *testing.T) {
	doc := openSavedText(t, "Nothing signed here.")
	verdict, err := doc.VerifyAllSignatures()
	if errors.Is(err, ErrUnsupported) {
		t.Skip("library built without signatures")
	}
	if err != nil {
		t.Fatalf("VerifyAllSignatures: %v", err)
	}
	if verdict != SignaturesAbsent {
		t.Fatalf("verdict = %v, want %v", verdict, SignaturesAbsent)
	}
}

func TestSigningWithoutACertificateIsAnInvalidArgument(t *testing.T) {
	doc := openSavedText(t, "To be signed.")
	if err := doc.Sign(nil, "reason", "place"); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

func TestSignatureVerdictCodesMapAndUnknownCodesAreErrors(t *testing.T) {
	for code, want := range map[int]SignatureVerdict{
		-1: SignaturesAbsent, 0: SignaturesInvalid, 1: SignaturesIntact, 2: SignaturesModified,
	} {
		got, err := signatureVerdictFromCode(code)
		if err != nil || got != want {
			t.Errorf("code %d: got (%v, %v), want %v", code, got, err, want)
		}
	}
	if _, err := signatureVerdictFromCode(7); !errors.Is(err, ErrInternal) {
		t.Errorf("unknown code: expected ErrInternal, got %v", err)
	}
}
