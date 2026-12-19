//! A subscript stays beside the glyph it is set against, on every surface.
//!
//! A subscript is a smaller run set where its base glyph's advance ends and a
//! little below its baseline (ISO 32000-1:2008 §9.4.4 advances the text
//! position by each glyph's displacement); it belongs to that line. pdfTeX
//! draws it after the other column's run on the same line, and two orderings
//! lost it:
//!
//! - the reading order's small-region fallback keeps content-stream order,
//!   which emitted the subscript after its whole line — `causes T to fail a
//!   guard. 16` on markdown and HTML;
//! - the text assembler's row sort banded each run's own `y` on a fixed 3 pt
//!   grid, so a baseline one point lower fell into the next band and the
//!   subscript followed every other run on its row, the other column's
//!   included.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Two columns, as pdfTeX sets them. The left column's line reads
/// `causes T16 to fail a guard` with `16` a 6 pt subscript set flush against
/// `T` and 1 pt lower; the producer draws the subscript *after* the right
/// column's run on the same line, so content order does not put it in place.
/// Every run is placed with its own `Tm`.
fn page() -> Vec<u8> {
    one_page(
        "BT /F1 9 Tf 1 0 0 1 54 692 Tm (so this causes T) Tj ET \
         BT /F1 9 Tf 1 0 0 1 128.5 692 Tm (to fail a guard.) Tj ET \
         BT /F1 9 Tf 1 0 0 1 317 692 Tm (imports local and global variables) Tj ET \
         BT /F1 6 Tf 1 0 0 1 119 691 Tm (16) Tj ET \
         BT /F1 9 Tf 1 0 0 1 54 681 Tm (The exit is not yet hot.) Tj ET \
         BT /F1 9 Tf 1 0 0 1 317 681 Tm (by unboxing the values.) Tj ET",
    )
}

fn words(s: &str) -> String {
    let stripped: String = {
        let mut out = String::new();
        let mut in_tag = false;
        for c in s.chars() {
            match c {
                '<' => in_tag = true,
                '>' => {
                    in_tag = false;
                    out.push(' ');
                },
                _ if !in_tag => out.push(c),
                _ => {},
            }
        }
        out
    };
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn assert_subscript_in_place(surface: &str, out: &str) {
    let w = words(out);
    assert!(
        w.contains("causes T16 to fail") || w.contains("causes T 16 to fail"),
        "{surface}: the subscript left its base glyph: {w:?}"
    );
}

#[test]
fn test_subscript_stays_in_place_in_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    assert_subscript_in_place("text", &doc.extract_text(0).expect("text"));
}

#[test]
fn test_subscript_stays_in_place_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    assert_subscript_in_place("markdown", &md);
}

#[test]
fn test_subscript_stays_in_place_in_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &Default::default()).expect("html");
    assert_subscript_in_place("html", &html);
}
