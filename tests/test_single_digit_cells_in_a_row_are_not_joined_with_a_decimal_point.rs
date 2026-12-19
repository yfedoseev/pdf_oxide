//! A row of narrow, evenly spaced cells that hold one digit each — a register
//! map's bit numbers and reset bits — reads as one token per cell on every
//! surface. No `.` that the content stream does not draw is put between two
//! of them (`7 6 5 4` once read `7.6 5.4`, and reset bits `1 0 1 0` read
//! `1.0 1.0`).
//!
//! Each digit is its own text object; a gap of most of an em separates it from
//! the next. ISO 32000-1:2008 §9.10 maps each glyph to its own text; nothing
//! in the content stream draws a full stop.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const XS: [f32; 8] = [467.0, 477.9, 487.1, 496.2, 505.3, 514.4, 523.5, 532.7];

fn page() -> Vec<u8> {
    let mut c = String::from("0.37 0.80 0.89 rg\n");
    for y in [758.0, 744.0, 730.0] {
        c.push_str(&format!("85 {y} 380 13.5 re f\n"));
        for i in 0..8 {
            c.push_str(&format!("{:.3} {y} 9.1 13.5 re f\n", 465.0 + i as f32 * 9.125));
        }
    }
    c.push_str("0 g\n");
    for (y, label, digits) in [
        (762.3, "Bit number", "76543210"),
        (748.3, "ID", "AAAAAAAA"),
        (734.3, "Reset 0xA4", "10100100"),
    ] {
        c.push_str(&format!("BT /F1 7 Tf 87 {y} Td ({label}) Tj ET\n"));
        for (x, d) in XS.iter().zip(digits.chars()) {
            c.push_str(&format!("BT /F1 7 Tf {x} {y} Td ({d}) Tj ET\n"));
        }
    }
    one_page(&c)
}

#[test]
fn test_digits_in_their_own_cells_read_one_per_cell_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let text = doc.extract_text(0).unwrap();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    for (surface, out) in [("text", &text), ("markdown", &md), ("html", &html)] {
        for invented in ["7.6", "5.4", "3.2", "1.0", "0.1", "0.0"] {
            assert!(!out.contains(invented), "{surface} invents {invented:?}: {out}");
        }
    }
    assert!(text.contains("7 6 5 4 3 2 1 0"), "{text}");
    assert!(text.contains("1 0 1 0 0 1 0 0"), "{text}");
    assert!(md.contains("| 7 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |"), "{md}");
}
