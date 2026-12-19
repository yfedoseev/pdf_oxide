//! A page without annotations gathers no field labels.
//!
//! A form field's value is read beside its label, so the page's text runs
//! were gathered as label boxes before the page's `/Annots` (ISO 32000-1:2008
//! §12.5.2) was looked at, on every page, field or none. A page that has no
//! annotations has no field, and its runs are not gathered.
//!
//! The work is counted, not timed: the runs gathered as label boxes.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// A page of 200 lines of text and no `/Annots`.
fn page() -> Vec<u8> {
    let mut content = String::new();
    for l in 0..200 {
        content
            .push_str(&format!("BT /F1 3 Tf 40 {} Td (line {l} of the page) Tj ET\n", 780 - 3 * l));
    }
    common::sized_page(&content, (612.0, 792.0), "", "", &[])
}

#[test]
fn test_a_page_of_text_without_annotations_gathers_no_label_runs() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let gathered = pdf_oxide::work::count(pdf_oxide::work::Work::WidgetLabelRuns);
    assert!(text.contains("line 199 of the page"), "the page is read");
    assert_eq!(
        gathered, 0,
        "{gathered} runs were gathered as field labels on a page with no fields"
    );
}
