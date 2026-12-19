//! A footnote marker after Chinese, Japanese or Korean text is linked to its
//! definition as one after Latin text is, though the note is only a few
//! ideographs long: a note is weighed in display columns, not in letters. The
//! marker is raised by its own text rise (`Ts`, ISO 32000-1 §9.3.7), as a
//! producer sets one, and stands against the last character of its word.

mod common;

use common::scripts::type0_page_from_stream;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(body: &str, note: &str) -> Vec<u8> {
    let body_width = 11.0 * body.chars().count() as f32;
    let stream = format!(
        "BT /F1 11 Tf 1 0 0 1 72 700 Tm \u{27E8}{body}\u{27E9} Tj ET\n\
         BT /F1 7 Tf 4 Ts 1 0 0 1 {} 700 Tm \u{27E8}3\u{27E9} Tj ET\n\
         0 Ts\n\
         BT /F1 7 Tf 1 0 0 1 72 50 Tm \u{27E8}3\u{27E9} Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 80 50 Tm \u{27E8}{note}\u{27E9} Tj ET\n",
        72.0 + body_width
    );
    type0_page_from_stream(&stream, false)
}

#[test]
fn test_a_footnote_after_cjk_text_is_linked() {
    for (body, note) in [("川の水", "注記"), ("河水清晨", "注释"), ("강물", "각주")]
    {
        let doc = PdfDocument::from_bytes(page(body, note)).unwrap();
        let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
        assert!(md.contains(&format!("{body}[^3]")), "{body}: marker not linked: {md:?}");
        assert!(md.contains(&format!("[^3]: {note}")), "{body}: definition missing: {md:?}");
        let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
        assert!(html.contains("href=\"#fn-3\""), "{body}: html marker not linked: {html:?}");
        assert!(html.contains(note), "{body}: html definition missing: {html:?}");
    }
}
