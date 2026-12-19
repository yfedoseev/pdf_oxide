//! A blank run between the runs of a line does not split that line.
//!
//! A blank run draws nothing, so it says nothing about where a line lies, yet
//! producers emit one between a line's runs freely — a fraction of a point off
//! the line's baseline and often at another size. A form page printed
//! `Font Size: Auto  Song  Font Size: 12  Kai` as one line whose runs' baselines
//! spread over 3.1 pt, the body text around it at 10.56 pt, and a 10.56 pt
//! space just before the first run. The space, being body size, laid down a
//! row of its own first; `Font Size: Auto` sat 0.03 pt from it and chained to
//! it, the rest of the line formed a second row 3.1 pt higher, and the line
//! came out as `Song Font Size: 12 Kai` / `Font Size: Auto`.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    one_page(
        "BT /F1 10.56 Tf 1 0 0 1 90 420 Tm (Body text sets the dominant size here.) Tj ET \
         BT /F1 10.56 Tf 1 0 0 1 90 400 Tm (A second body line at the same size.) Tj ET \
         BT /F1 10.56 Tf 1 0 0 1 90 340 Tm (A body line below the form row.) Tj ET \
         BT /F1 10.56 Tf 1 0 0 1 90 320 Tm (And one more to settle the size.) Tj ET \
         BT /F1 10.56 Tf 1 0 0 1 89.98 373.74 Tm ( ) Tj ET \
         BT /F1 12 Tf 1 0 0 1 94.69 373.71 Tm (Font Size: Auto) Tj ET \
         BT /F1 12 Tf 1 0 0 1 190 375.40 Tm (Song) Tj ET \
         BT /F1 12 Tf 1 0 0 1 284.26 376.05 Tm (Font Size: 12) Tj ET \
         BT /F1 12 Tf 1 0 0 1 380 376.85 Tm (Kai) Tj ET",
    )
}

#[test]
fn test_a_blank_run_does_not_split_its_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let line = text
        .lines()
        .find(|l| l.contains("Font Size: Auto"))
        .unwrap_or_else(|| panic!("no line: {text:?}"));
    let words = line.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        words.contains("Font Size: Auto Song Font Size: 12 Kai"),
        "the line was split: {text:?}"
    );
}
