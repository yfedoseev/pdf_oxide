//! Text drawn inside the clip in force is kept. A run whose wide character
//! spacing is taken back by `TJ` kerning has every glyph inside the clip,
//! though its spacing alone would carry it past the edge. Notes set a
//! quarter turn round inside a panel of a drawing, clipped by a path of
//! `m` and `l` under a scaling `cm` in a long one-line stream, are kept.

mod common;

use common::sized_page;
use pdf_oxide::page_read_options::{ClippedText, PageReadOptions};
use pdf_oxide::PdfDocument;

fn doc(content: &str, size: (f64, f64)) -> PdfDocument {
    PdfDocument::from_bytes(sized_page(content, size, "", "", &[])).expect("open")
}

#[test]
fn test_a_run_whose_spacing_kerning_takes_back_stays_inside_its_clip() {
    // The clip's right edge is at 770; the digits start at 750 and draw
    // 15 pt of glyphs. Each 4-unit spacing (24 pt at the 6x matrix) is taken
    // back by a 4000 kern.
    let content = "q 30 40 740 520 re W n \
                   BT 4 Tc 6 0 0 6 750 460 Tm /F1 1 Tf \
                   [(3) 4000 (,) 4000 (1) 4000 (8) 4000 (4)] TJ 0 Tc ET Q";
    let text = doc(content, (800.0, 600.0)).extract_text(0).expect("text");
    assert!(text.contains("3,184"), "{text:?}");
    let kept = doc(content, (800.0, 600.0))
        .with_page_read_options(PageReadOptions::default().with_clipped_text(ClippedText::Keep));
    let spans = kept.extract_spans(0).expect("spans");
    let run = spans
        .iter()
        .find(|s| s.text.contains("3,184"))
        .unwrap_or_else(|| panic!("no run: {spans:?}"));
    assert!(!run.clipped, "every glyph is inside the clip");
}

#[test]
fn test_notes_turned_inside_a_clipped_panel_of_a_long_drawing_are_kept() {
    // A drawing scaled down by `cm`, many strokes in one long line, then a
    // panel clipped by a rectangle of `m` and `l` with two notes set a
    // quarter turn round inside it, and a note past every panel.
    let mut content = String::from(
        "1 1 1 RG .1 0 0 .1 0 0 cm q 200 200 m 7000 200 l 7000 11000 l 200 11000 l 200 200 l W n ",
    );
    let mut i = 0;
    while content.len() < 300_000 {
        content.push_str(&format!(
            "/OC /oc1 BDC {} 4000 m {} 4000 l S EMC ",
            1000 + (i % 300) * 10,
            1030 + (i % 300) * 10
        ));
        i += 1;
    }
    content.push_str(
        "Q q 300 300 m 7600 300 l 7600 11800 l 300 11800 l 300 300 l W n /F1 80 Tf \
         BT 0 0 0 rg 0 -1 1 0 6000 11000 Tm (Gardennotesheading) Tj ET \
         /F1 50 Tf BT 0 -1 1 0 5800 11000 Tm (Planttreesinspring) Tj ET Q \
         q 7700 300 m 7900 300 l 7900 600 l 7700 600 l 7700 300 l W n \
         BT /F1 50 Tf 100 100 Td (Outsidethepanel) Tj ET Q",
    );
    let text = doc(&content, (792.0, 1224.0))
        .extract_text(0)
        .expect("text");
    assert!(
        text.contains("Gardennotesheading") && text.contains("Planttreesinspring"),
        "{text:?}"
    );
    assert!(!text.contains("Outsidethepanel"), "{text:?}");
}
