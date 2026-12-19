//go:build cgo

package pdfoxide

import "testing"

// A search match carries the box of each text run it touches and whether
// those boxes were measured; a PDF/X report lists its warnings and the rules
// it did not check. Surface only: the measuring is tested in Rust.

func twoLineDoc(t *testing.T) *PdfDocument {
	t.Helper()
	creator, err := FromText("One Two\nThree Four")
	if err != nil {
		t.Fatalf("FromText: %v", err)
	}
	defer creator.Close()
	data, err := creator.SaveToBytes()
	if err != nil {
		t.Fatalf("SaveToBytes: %v", err)
	}
	doc, err := OpenFromBytes(data)
	if err != nil {
		t.Fatalf("OpenFromBytes: %v", err)
	}
	return doc
}

func TestSearchMatchCarriesItsRunBoxes(t *testing.T) {
	doc := twoLineDoc(t)
	defer doc.Close()
	hits, err := doc.SearchAll("Two Three", true)
	if err != nil {
		t.Fatalf("SearchAll: %v", err)
	}
	if len(hits) != 1 {
		t.Fatalf("want one match, got %d", len(hits))
	}
	m := hits[0]
	if len(m.SpanBoxes) != 2 {
		t.Fatalf("want a box on each line, got %v", m.SpanBoxes)
	}
	for _, b := range m.SpanBoxes {
		if b.Width <= 0 || b.X < m.X-0.01 || b.X+b.Width > m.X+m.Width+0.01 {
			t.Errorf("box %v is not inside the union %v", b, m)
		}
	}
	if !m.BboxFromGlyphs {
		t.Errorf("the boxes are measured")
	}
}

func TestPdfXReportListsWarningsAndUncheckedRules(t *testing.T) {
	doc := twoLineDoc(t)
	defer doc.Close()
	report, err := doc.ValidatePdfXReport(2)
	if err != nil {
		t.Fatalf("ValidatePdfXReport: %v", err)
	}
	if len(report.UncheckedRules) == 0 {
		t.Errorf("a PDF/X check leaves some rules unchecked")
	}
	for _, r := range report.UncheckedRules {
		if r == "" {
			t.Errorf("an empty rule")
		}
	}
	if report.Warnings == nil {
		t.Errorf("warnings is a list, possibly empty")
	}
}
