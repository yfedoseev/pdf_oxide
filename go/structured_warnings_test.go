// Structured diagnostics as native records.
//
// The C ABI hands warnings across as a JSON array because JSON is the right
// WIRE format — it is the frozen contract, and fields can be added without
// touching a C signature. It is the wrong API format: returning the string
// would push the parsing burden onto every Go application. These tests pin the
// record surface and, more importantly, pin the property that makes the change
// safe to ship.
//
// The release-safety property is the unknown category. Rust's WarningCategory
// is #[non_exhaustive] and gains variants in minor releases. A binding that
// modelled it as a closed Go constant set would turn a routine minor release
// into a deserialisation failure for every caller of this package. Category is
// a plain string, and TestUnknownWarningCategoryDeserialises is what keeps it
// one.
//
// These exercise parseWarnings directly rather than through a live document, so
// they run without the native library present and can feed payloads no corpus
// file produces — which is the only way to test a category that does not exist
// yet.
package pdfoxide

import "testing"

// The one that matters. A token this binding has never seen must survive the
// round trip untouched, not error and not be coerced to a known value.
func TestUnknownWarningCategoryDeserialises(t *testing.T) {
	raw := `[{"category":"a_category_from_a_future_release",
	           "page":3,
	           "message":"something new happened",
	           "spec_section":"9.9.9"}]`
	got, err := parseWarnings(raw)
	if err != nil {
		t.Fatalf("an unknown category must not be an error, got %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("want 1 warning, got %d", len(got))
	}
	if got[0].Category != "a_category_from_a_future_release" {
		t.Errorf("category must pass through verbatim, got %q", got[0].Category)
	}
}

// Records, not a string. The compiler enforces most of this; the field reads
// are what make it a real assertion rather than a type declaration.
func TestStructuredWarningsReturnsRecords(t *testing.T) {
	raw := `[{"category":"spec_violation",
	           "page":0,
	           "message":"SPEC VIOLATION: No newline after stream keyword",
	           "spec_section":"7.3.8.1"}]`
	got, err := parseWarnings(raw)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("want 1 warning, got %d", len(got))
	}
	w := got[0]
	if w.Category != WarningCategorySpecViolation {
		t.Errorf("category = %q", w.Category)
	}
	if w.Page == nil || *w.Page != 0 {
		t.Errorf("page = %v, want 0", w.Page)
	}
	if w.Message == "" {
		t.Error("message must not be empty")
	}
	if w.SpecSection == nil || *w.SpecSection != "7.3.8.1" {
		t.Errorf("spec_section = %v", w.SpecSection)
	}
}

// A document-scoped warning (xref recovery, trailer parse) carries no page,
// and the spec section is optional everywhere. Both must arrive as nil rather
// than as a zero that reads like page 0 — the distinction is the whole reason
// the field is a pointer.
func TestDocumentScopedWarningHasNoPage(t *testing.T) {
	raw := `[{"category":"xref_recovery",
	           "page":null,
	           "message":"Xref table corrupt; reconstructing",
	           "spec_section":null}]`
	got, err := parseWarnings(raw)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got[0].Page != nil {
		t.Errorf("a document-scoped warning must have no page, got %v", *got[0].Page)
	}
	if got[0].SpecSection != nil {
		t.Errorf("spec_section = %v, want nil", *got[0].SpecSection)
	}
}

// The common case is a clean document. Every shape the ABI can return for
// "nothing to report" must be an empty result and NOT an error, or callers
// learn to ignore the error.
func TestNoWarningsIsNotAnError(t *testing.T) {
	for _, raw := range []string{"", "[]", "null"} {
		got, err := parseWarnings(raw)
		if err != nil {
			t.Errorf("parseWarnings(%q) errored: %v", raw, err)
		}
		if len(got) != 0 {
			t.Errorf("parseWarnings(%q) = %d warnings, want 0", raw, len(got))
		}
	}
}

// Forward compatibility in the other direction: a future release may add
// FIELDS as well as categories. An unrecognised field must be ignored, not
// rejected.
func TestUnknownFieldsAreIgnored(t *testing.T) {
	raw := `[{"category":"font",
	           "page":1,
	           "message":"m",
	           "spec_section":null,
	           "severity":"advisory",
	           "introduced_in":"0.4.0"}]`
	got, err := parseWarnings(raw)
	if err != nil {
		t.Fatalf("unknown fields must be ignored, got %v", err)
	}
	if len(got) != 1 || got[0].Category != "font" {
		t.Fatalf("got %+v", got)
	}
}

// Malformed input is a real error, reported rather than panicked. Without this
// the permissive cases above could be satisfied by a parse that never fails.
func TestMalformedPayloadIsAnError(t *testing.T) {
	if _, err := parseWarnings(`[{"category":`); err == nil {
		t.Fatal("truncated JSON must be an error")
	}
	if _, err := parseWarnings(`{"category":"font"}`); err == nil {
		t.Fatal("an object where an array is expected must be an error")
	}
}

// Several warnings keep their order and their distinct pages: the parse is not
// collapsing or de-duplicating entries.
func TestMultipleWarningsKeepOrderAndPages(t *testing.T) {
	raw := `[{"category":"type3_font","page":0,"message":"a","spec_section":null},
	         {"category":"encryption","page":2,"message":"b","spec_section":null},
	         {"category":"font","page":null,"message":"c","spec_section":null}]`
	got, err := parseWarnings(raw)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("want 3, got %d", len(got))
	}
	if got[0].Message != "a" || got[1].Message != "b" || got[2].Message != "c" {
		t.Errorf("order not preserved: %+v", got)
	}
	if got[1].Page == nil || *got[1].Page != 2 {
		t.Errorf("second warning page = %v, want 2", got[1].Page)
	}
	if got[2].Page != nil {
		t.Errorf("third warning must be document-scoped")
	}
}
