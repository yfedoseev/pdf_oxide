//go:build cgo

package pdfoxide

import "testing"

// PDF/A warnings are read through their own accessor: one message per counted
// warning, none of them an error message.
func TestPdfAWarningsAreTheirOwnMessages(t *testing.T) {
	doc := parityOpen(t)
	defer doc.Close()
	res, err := doc.ValidatePdfA(2)
	if err != nil {
		t.Fatalf("ValidatePdfA: %v", err)
	}
	if len(res.Warnings) == 0 {
		t.Fatal("a document with no output intent draws a warning")
	}
	errs := map[string]bool{}
	for _, e := range res.Errors {
		errs[e] = true
	}
	for _, w := range res.Warnings {
		if w == "" || errs[w] {
			t.Errorf("warning %q is empty or an error message", w)
		}
	}
}
