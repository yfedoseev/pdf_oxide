//! On a page whose text runs down the sheet (text direction (0, -1)), each
//! list item's bullet is read with the item it marks, not at the end of the
//! line before it and not as an item of its own.

mod common;

use common::one_page;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One slide line drawn running down the page: the text matrix is turned a
/// quarter turn clockwise, so a line's `u` axis runs down the sheet and the
/// next line lies one line pitch to the left.
fn run(c: &mut String, size: f32, x: f32, y: f32, text: &str) {
    c.push_str(&format!("BT /F1 {size} Tf 0 -1 1 0 {x} {y} Tm ({text}) Tj ET\n"));
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    run(&mut c, 20.0, 520.0, 740.0, "Massive Detector Paradigms");
    for (k, item) in [
        "first point of the talk about the detector",
        "second point of the talk about the beam",
        "third point of the talk about the data",
    ]
    .iter()
    .enumerate()
    {
        let x = 480.0 - 26.0 * k as f32;
        // The bullet is a run of its own, a little raised on the line, and
        // the item's text begins after it.
        run(&mut c, 14.0, x + 2.0, 740.0, "\\225");
        run(&mut c, 14.0, x, 722.0, item);
    }
    one_page(&c)
}

#[test]
fn test_a_bullet_on_a_rotated_slide_is_read_with_its_item() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    for (surface, out) in [("markdown", &md), ("html", &html)] {
        assert!(
            !out.contains("Paradigms \u{2022}"),
            "{surface}: bullet glued to the title: {out:?}"
        );
        assert!(!out.contains("Paradigms</h1>\u{2022}"), "{surface}: {out:?}");
        for item in ["first point", "second point", "third point"] {
            // The bullet, if written, stands right before its item's words.
            let at = out
                .find(item)
                .unwrap_or_else(|| panic!("{surface}: {item} lost: {out:?}"));
            let before: String = out[..at]
                .chars()
                .rev()
                .take(12)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            assert!(
                before.contains('\u{2022}') || before.contains("- ") || before.contains("<li>"),
                "{surface}: {item:?} is not marked as an item: {before:?} in {out:?}"
            );
        }
    }
}
