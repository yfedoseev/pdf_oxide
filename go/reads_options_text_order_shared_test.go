package pdfoxide

import (
	"errors"
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func readSurface(t *testing.T) *PdfDocument {
	t.Helper()
	doc, err := Open(filepath.Join("..", "tests", "fixtures", "read_surface.pdf"))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { _ = doc.Close() })
	return doc
}

func shapeOf(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case map[string]any:
		return "object"
	case []any:
		return "array"
	case float64:
		return "number"
	case string:
		return "string"
	}
	return "other"
}

func checkReads(t *testing.T) {
	doc := readSurface(t)
	documentReads := map[string]func() (any, error){
		"object:EffectiveMetadata":        doc.EffectiveMetadata,
		"array:FileIdentifier":            doc.FileIdentifier,
		"null:OptionalContent":            doc.OptionalContent,
		"array:DocumentAdditionalActions": doc.DocumentAdditionalActions,
		"array:SignatureFieldConstraints": doc.SignatureFieldConstraints,
		"array:PdfExtensions":             doc.PdfExtensions,
		"array:CollectionItems":           doc.CollectionItems,
		"array:AlternatePresentations":    doc.AlternatePresentations,
		"array:RelatedFiles":              doc.RelatedFiles,
		"array:DocumentJavascript":        doc.DocumentJavascript,
		"null:WebCapture":                 doc.WebCapture,
	}
	for key, read := range documentReads {
		want, name, _ := strings.Cut(key, ":")
		v, err := read()
		if err != nil || shapeOf(v) != want {
			t.Errorf("%s = %v, %v; want a %s", name, v, err, want)
		}
	}
	pageReads := map[string]func(int) (any, error){
		"null:PageXMPMetadata":        doc.PageXMPMetadata,
		"null:PageThumbnail":          doc.PageThumbnail,
		"object:PageTransition":       doc.PageTransition,
		"number:PageUserUnit":         doc.PageUserUnit,
		"string:PageTabOrder":         doc.PageTabOrder,
		"number:PageDisplayDuration":  doc.PageDisplayDuration,
		"object:PageLastModified":     doc.PageLastModified,
		"array:PageFontDescriptors":   doc.PageFontDescriptors,
		"array:PageViewports":         doc.PageViewports,
		"null:SeparationInfo":         doc.SeparationInfo,
		"null:PageBoxColorInfo":       doc.PageBoxColorInfo,
		"array:PageAdditionalActions": doc.PageAdditionalActions,
		"array:ThreeD":                doc.ThreeD,
		"array:RichMedia":             doc.RichMedia,
		"array:AssociatedFiles":       doc.AssociatedFiles,
		"array:PieceInfo":             doc.PieceInfo,
	}
	for key, read := range pageReads {
		want, name, _ := strings.Cut(key, ":")
		v, err := read(0)
		if err != nil || shapeOf(v) != want {
			t.Errorf("%s(0) = %v, %v; want a %s", name, v, err, want)
		}
	}
	meta, _ := doc.EffectiveMetadata()
	if meta.(map[string]any)["title"] != "Read surface" {
		t.Errorf("EffectiveMetadata = %v", meta)
	}
	if u, _ := doc.PageUserUnit(0); u != 2.0 {
		t.Errorf("PageUserUnit = %v", u)
	}
	if o, _ := doc.PageTabOrder(0); o != "Structure" {
		t.Errorf("PageTabOrder = %v", o)
	}
	dests, err := doc.NameTree("Dests")
	if err != nil || dests.([]any)[0].(map[string]any)["name"] != "Intro" {
		t.Errorf("NameTree = %v, %v", dests, err)
	}
	if e, err := doc.StructureElementByID("no-such-id"); err != nil || e != nil {
		t.Errorf("StructureElementByID = %v, %v", e, err)
	}
	pieces, _ := doc.PieceInfo(-1)
	if pieces.([]any)[0].(map[string]any)["application"] != "SyntheticApp" {
		t.Errorf("PieceInfo(-1) = %v", pieces)
	}
	if _, err := doc.NameTree("NoSuchTree"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("NameTree(unknown) error = %v, want ErrInvalidArgument", err)
	}
	_ = doc.Close()
	if _, err := doc.PageUserUnit(0); !errors.Is(err, ErrDocumentClosed) {
		t.Errorf("PageUserUnit after Close: %v", err)
	}
}

func checkConversionOptions(t *testing.T) {
	doc := readSurface(t)
	off := ConversionOptions{"include_artifacts": false}
	plain, err := doc.ToPlainTextWithOptions(0, nil)
	if err != nil || !strings.Contains(plain, "Running header") {
		t.Fatalf("ToPlainTextWithOptions(nil) = %q, %v", plain, err)
	}
	calls := map[string]func() (string, error){
		"ToMarkdownWithOptions":     func() (string, error) { return doc.ToMarkdownWithOptions(0, off) },
		"ToHtmlWithOptions":         func() (string, error) { return doc.ToHtmlWithOptions(0, off) },
		"ToPlainTextWithOptions":    func() (string, error) { return doc.ToPlainTextWithOptions(0, off) },
		"ToMarkdownAllWithOptions":  func() (string, error) { return doc.ToMarkdownAllWithOptions(off) },
		"ToHtmlAllWithOptions":      func() (string, error) { return doc.ToHtmlAllWithOptions(off) },
		"ToPlainTextAllWithOptions": func() (string, error) { return doc.ToPlainTextAllWithOptions(off) },
	}
	for name, call := range calls {
		out, err := call()
		if err != nil || strings.Contains(out, "Running header") || !strings.Contains(out, "Ledger") {
			t.Errorf("%s = %q, %v", name, out, err)
		}
	}
	// A negative page is refused, not read as every page.
	for name, call := range map[string]func() (string, error){
		"ToMarkdownWithOptions":  func() (string, error) { return doc.ToMarkdownWithOptions(-1, nil) },
		"ToHtmlWithOptions":      func() (string, error) { return doc.ToHtmlWithOptions(-1, nil) },
		"ToPlainTextWithOptions": func() (string, error) { return doc.ToPlainTextWithOptions(-1, nil) },
	} {
		if out, err := call(); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("%s(-1) = %d bytes, %v; want ErrInvalidArgument", name, len(out), err)
		}
	}
	if _, err := doc.ToHtmlWithOptions(0, ConversionOptions{"include_artefacts": false}); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("unknown option error = %v, want ErrInvalidArgument", err)
	}
}

func checkTextOrderAndMetrics(t *testing.T) {
	doc := readSurface(t)
	elements, err := doc.PageElementsWithReadingOrder(0, ReadingOrderContentStream)
	if err != nil {
		t.Fatalf("PageElementsWithReadingOrder: %v", err)
	}
	var drawn []string
	var last int64 = -1
	for _, e := range elements {
		switch e.Text {
		case "tail", "Title", "Bo", "dy":
			drawn = append(drawn, e.Text)
		}
		if e.Sequence <= last {
			t.Errorf("sequence %d after %d", e.Sequence, last)
		}
		last = e.Sequence
	}
	if strings.Join(drawn, "|") != "tail|Title|Bo|dy" {
		t.Errorf("content-stream spans = %v", drawn)
	}
	chars, err := doc.ExtractCharsWithReadingOrder(0, ReadingOrderContentStream)
	if err != nil {
		t.Fatalf("ExtractCharsWithReadingOrder: %v", err)
	}
	for i := 1; i < len(chars); i++ {
		if chars[i].Sequence < chars[i-1].Sequence {
			t.Fatalf("chars out of drawing order at %d", i)
		}
	}
	if _, err := doc.ExtractCharsWithReadingOrder(0, ReadingOrderColumnAware); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("column order for chars: %v, want ErrInvalidArgument", err)
	}
	all, _ := doc.ExtractChars(0)
	found := false
	for _, c := range all {
		if c.Char == 'L' {
			found = true
			if c.FontAscent == nil || math.Abs(float64(*c.FontAscent)-0.8) > 1e-4 ||
				c.FontDescent == nil || math.Abs(float64(*c.FontDescent)+0.2) > 1e-4 {
				t.Errorf("declared metrics = %v, %v", c.FontAscent, c.FontDescent)
			}
			if c.Ascent <= 0 || c.Descent >= 0 || c.RenderedAdvance <= 0 || !c.HasMatrix {
				t.Errorf("char metrics = %+v", c)
			}
			if c.RenderMode > 7 || c.IsVisible() != (c.RenderMode != 3 && c.RenderMode != 7) {
				t.Errorf("render mode = %d, visible = %v", c.RenderMode, c.IsVisible())
			}
			for _, v := range c.Color {
				if v < 0 || v > 1 {
					t.Errorf("fill colour = %v", c.Color)
				}
			}
			if c.StrokeColor != nil {
				for _, v := range *c.StrokeColor {
					if v < 0 || v > 1 {
						t.Errorf("stroke colour = %v", *c.StrokeColor)
					}
				}
			}
		}
	}
	if !found {
		t.Error("no L among the chars")
	}
}

func checkCharsWithoutToUnicode(t *testing.T) {
	doc, err := Open(filepath.Join("..", "tests", "fixtures", "to_unicode_one_letter_off.pdf"))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = doc.Close() }()
	for _, c := range []struct {
		options CharReadOptions
		want    string
	}{
		{CharReadOptions{}, "tbu"},
		{CharReadOptions{IgnoreToUnicode: true}, "sat"},
		{CharReadOptions{ReadingOrder: ReadingOrderContentStream, IgnoreToUnicode: true}, "sat"},
	} {
		chars, err := doc.ExtractCharsWithOptions(0, c.options)
		if err != nil {
			t.Fatalf("ExtractCharsWithOptions(%+v): %v", c.options, err)
		}
		got := ""
		for _, r := range chars {
			got += string(r.Char)
		}
		if got != c.want {
			t.Errorf("%+v read %q, want %q", c.options, got, c.want)
		}
	}
}
