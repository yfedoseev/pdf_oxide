//go:build cgo

package pdfoxide

import (
	"errors"
	"testing"
)

func TestAnEncryptionPasswordWithANulIsRefused(t *testing.T) {
	b, err := NewDocumentBuilder()
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	page, err := b.LetterPage()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := page.At(72, 700).Text("private text").Done(); err != nil {
		t.Fatal(err)
	}
	if _, err := b.ToBytesEncrypted("\x00secret", "owner"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("a user password starting with a NUL: %v", err)
	}
	if _, err := b.ToBytesEncrypted("user", "ow\x00ner"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("an owner password with a NUL: %v", err)
	}
	// The refused calls did not consume the builder.
	if _, err := b.ToBytesEncrypted("user", "owner"); err != nil {
		t.Errorf("after the refusals: %v", err)
	}
}

func TestPageTextWithANulIsTheChainsError(t *testing.T) {
	ops := map[string]func(*PageBuilder){
		"Text":     func(p *PageBuilder) { p.Text("a\x00b") },
		"ComboBox": func(p *PageBuilder) { p.ComboBox("name", 10, 10, 50, 20, []string{"a", "b\x00c"}, "") },
		"RadioGroup": func(p *PageBuilder) {
			p.RadioGroup("name", []RadioButton{{Value: "a\x00b", W: 10, H: 10}}, "")
		},
		"Table": func(p *PageBuilder) {
			p.Table(TableSpec{Columns: []Column{{Width: 50}}, Rows: [][]string{{"a\x00b"}}})
		},
	}
	for name, op := range ops {
		b, err := NewDocumentBuilder()
		if err != nil {
			t.Fatal(err)
		}
		page, err := b.LetterPage()
		if err != nil {
			t.Fatal(err)
		}
		op(page)
		if _, err := page.Done(); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("%s: %v", name, err)
		}
		b.Close()
	}
}

func TestBytesWithANulStillOpen(t *testing.T) {
	pdf, err := FromText("text")
	if err != nil {
		t.Fatal(err)
	}
	defer pdf.Close()
	data, err := pdf.SaveToBytes()
	if err != nil {
		t.Fatal(err)
	}
	doc, err := OpenFromBytes(append(data, "\n%\x00\n"...))
	if err != nil {
		t.Fatal(err)
	}
	_ = doc.Close()
}
