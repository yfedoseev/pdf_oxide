//! A run drawn through a text matrix scaled to a millionth of a point is
//! below any size a reader could see: it is left out of the text and its
//! removal is reported. Invisible text at a real size (a recogniser's layer
//! over a scan) is kept, and a blank run at a microscopic size still parts
//! the words around it.

mod common;

use common::sized_page;
use pdf_oxide::PdfDocument;

fn page(content: &str) -> PdfDocument {
    PdfDocument::from_bytes(sized_page(content, (612.0, 792.0), "", "", &[])).expect("open")
}

const TINY_WARNING: &str = "effective glyph size";

fn page_with_a_tiny_run() -> PdfDocument {
    page(
        "BT /F1 12 Tf 1 0 0 1 60 700 Tm (The garden gate is green) Tj ET\n\
         BT /F1 1 Tf 0.000001 0 0 0.000001 60 690 Tm \
         (QmFzZTY0SGlkZGVuUnVuT2ZTb3VyY2VUZXh0SW5zaWRlVGhlUGFnZQ) Tj ET\n\
         BT /F1 12 Tf 3 Tr 1 0 0 1 60 670 Tm (Hidden layer over a scan) Tj ET\n",
    )
}

#[test]
fn test_a_run_at_a_millionth_of_a_point_is_left_out_and_reported() {
    let doc = page_with_a_tiny_run();
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("The garden gate is green"), "{text:?}");
    assert!(!text.contains("QmFzZTY0"), "{text:?}");
    let longest = text
        .split_whitespace()
        .map(|t| t.chars().count())
        .max()
        .unwrap_or(0);
    assert!(longest < 30, "{text:?}");
    let reports: Vec<String> = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains(TINY_WARNING))
        .map(|w| w.message.clone())
        .collect();
    assert!(reports.iter().any(|m| m.contains("pt")), "{reports:?}");
}

#[test]
fn test_invisible_text_at_a_real_size_is_kept() {
    let text = page_with_a_tiny_run().extract_text(0).expect("text");
    assert!(text.contains("Hidden layer over a scan"), "{text:?}");
}

#[test]
fn test_a_microscopic_space_run_still_parts_the_words_around_it() {
    // Each word its own text object; between them a space drawn at a
    // 0.0002 scale, the words about 2 pt apart.
    let doc = page(
        "BT /F1 8 Tf 1 0 0 1 60 700 Tm (garden) Tj ET\n\
         BT /F1 1 Tf 0.0002 0 0 -0.0002 85 700 Tm ( ) Tj ET\n\
         BT /F1 8 Tf 1 0 0 1 87 700 Tm (gates) Tj ET\n\
         BT /F1 1 Tf 0.0002 0 0 -0.0002 107 700 Tm ( ) Tj ET\n\
         BT /F1 8 Tf 1 0 0 1 109 700 Tm (were) Tj ET\n",
    );
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("garden gates were"), "{text:?}");
    assert!(
        !doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains(TINY_WARNING)),
        "a blank run is no hidden text"
    );
}
