//! On a page whose text runs down the sheet (text matrix `[0 -1 1 0]`, a
//! slide scanned or exported sideways) each bullet glyph is read with the
//! item it marks, not after the line before it.

mod layout_support;

use layout_support::{in_order, page_from_stream};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A heading and four bulleted items; the lines advance leftwards, as the
/// next line of text turned a quarter turn clockwise does.
fn turned_slide() -> Vec<u8> {
    let mut c = String::new();
    c.push_str("BT /F2 24 Tf 0 -1 1 0 520 740 Tm (Massive Detector Paradigms) Tj ET\n");
    let items = [
        "First item describes the detector",
        "Second item names the readout",
        "Third item lists the limits",
        "Fourth item closes the list",
    ];
    for (i, text) in items.iter().enumerate() {
        let x = 470.0 - 40.0 * i as f32;
        c.push_str(&format!("BT /F1 16 Tf 0 -1 1 0 {x} 740 Tm (\\225) Tj ET\n"));
        c.push_str(&format!("BT /F1 16 Tf 0 -1 1 0 {x} 715 Tm ({text}) Tj ET\n"));
    }
    page_from_stream(&c)
}

#[test]
fn test_bullets_on_a_turned_page_are_read_with_their_items() {
    let doc = PdfDocument::from_bytes(turned_slide()).unwrap();
    let opts = ConversionOptions::default();
    let surfaces = [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ];
    let mut failed = Vec::new();
    for (what, out) in &surfaces {
        let glued = out.contains("Paradigms \u{2022}") || out.contains("Paradigms\u{2022}");
        let ordered = in_order(
            out,
            &[
                "Massive Detector Paradigms",
                "\u{2022} First item",
                "\u{2022} Second item",
                "\u{2022} Third item",
                "\u{2022} Fourth item",
            ],
        )
        .is_ok()
            || in_order(
                out,
                &[
                    "Massive Detector Paradigms",
                    "- First item",
                    "- Second item",
                    "- Third item",
                    "- Fourth item",
                ],
            )
            .is_ok()
            || in_order(
                out,
                &[
                    "Massive Detector Paradigms",
                    "<li>First item",
                    "<li>Second item",
                    "<li>Third item",
                    "<li>Fourth item",
                ],
            )
            .is_ok();
        if glued || !ordered {
            failed.push((*what, out.clone()));
        }
    }
    assert!(failed.is_empty(), "bullets read away from their items: {failed:#?}");
}
