package pdfoxide

import (
	"errors"
	"path/filepath"
	"testing"
)

// savedTextPDF writes a one-page document through calls both backends have
// and returns its path.
func savedTextPDF(t *testing.T, text string) string {
	t.Helper()
	creator, err := FromText(text)
	if err != nil {
		t.Fatalf("FromText: %v", err)
	}
	defer creator.Close()
	path := filepath.Join(t.TempDir(), "doc.pdf")
	if err := creator.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	return path
}

func editorForFormData(t *testing.T) *DocumentEditor {
	t.Helper()
	path := savedTextPDF(t, "A page with no fields.")
	editor, err := OpenEditor(path)
	if err != nil {
		t.Fatalf("OpenEditor: %v", err)
	}
	t.Cleanup(func() { editor.Close() })
	return editor
}

func TestAnEditorImportsFDFAndXFDF(t *testing.T) {
	editor := editorForFormData(t)
	fdf := []byte("%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [ << /T (unknown) /V (x) >> ] >> >>\nendobj\n")
	if err := editor.ImportFDF(fdf); err != nil {
		t.Fatalf("ImportFDF: %v", err)
	}
	xfdf := []byte(`<xfdf xmlns="http://ns.adobe.com/xfdf/"><fields><field name="unknown"><value>x</value></field></fields></xfdf>`)
	if err := editor.ImportXFDF(xfdf); err != nil {
		t.Fatalf("ImportXFDF: %v", err)
	}
}

func TestImportingBytesThatAreNotFormDataIsAnError(t *testing.T) {
	editor := editorForFormData(t)
	if err := editor.ImportFDF([]byte("not an fdf")); err == nil {
		t.Fatal("ImportFDF accepted bytes that are not FDF")
	}
	if err := editor.ImportXFDF([]byte("not xml")); err == nil {
		t.Fatal("ImportXFDF accepted bytes that are not XFDF")
	}
	if err := editor.ImportFDF(nil); err == nil {
		t.Fatal("ImportFDF accepted no bytes")
	}
}

func TestImportingFormDataIntoAClosedEditorIsRefused(t *testing.T) {
	editor := editorForFormData(t)
	editor.Close()
	if err := editor.ImportFDF([]byte("%FDF-1.2")); !errors.Is(err, ErrEditorClosed) {
		t.Fatalf("expected ErrEditorClosed, got %v", err)
	}
}
