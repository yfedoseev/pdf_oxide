//! Two fonts on one page whose `/Widths` arrays name the same two indirect
//! width objects in a different order are different fonts: each must place
//! its glyphs with its own widths.
//!
//! The font identity walk once encoded every repeated reference with one
//! marker, so `[w500 w900 w500]` and `[w500 w900 w900]` hashed alike and the
//! second font was served from the identity cache as the first, drawing its
//! `C` 500 units wide instead of 900.

mod common;

use pdf_oxide::PdfDocument;

/// One page drawing `CA` with `/F1` at y = 700 and with `/F2` at y = 600.
/// Both fonts are the same non-embedded Type1 font with `/FirstChar 65` and
/// three widths given by reference: object 7 is 500, object 8 is 900. `/F1`
/// names `[7 8 7]` (`C` is 500 wide), `/F2` names `[7 8 8]` (`C` is 900 wide).
fn two_fonts_sharing_width_objects() -> Vec<u8> {
    let content = b"BT /F1 10 Tf 72 700 Td (CA) Tj ET\nBT /F2 10 Tf 72 600 Td (CA) Tj ET";
    let font = |widths: &str| {
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /WidthOrderProbe \
             /FirstChar 65 /LastChar 67 /Widths [{widths}] /Encoding /WinAnsiEncoding >>"
        )
    };
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 9];
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, content);
    common::obj(&mut buf, &mut off, 5, &font("7 0 R 8 0 R 7 0 R"));
    common::obj(&mut buf, &mut off, 6, &font("7 0 R 8 0 R 8 0 R"));
    common::obj(&mut buf, &mut off, 7, "500");
    common::obj(&mut buf, &mut off, 8, "900");
    common::write_xref(&mut buf, &off);
    buf
}

/// The baseline x of the `A` drawn on the line at `y`.
fn a_origin_x(chars: &[pdf_oxide::layout::TextChar], y: f32) -> f32 {
    chars
        .iter()
        .find(|c| c.char == 'A' && (c.origin_y - y).abs() < 1.0)
        .unwrap_or_else(|| panic!("no 'A' on the line at y = {y}"))
        .origin_x
}

#[test]
fn test_fonts_sharing_width_objects_in_another_order_keep_their_own_widths() {
    let doc = PdfDocument::from_bytes(two_fonts_sharing_width_objects()).expect("open");
    let chars = doc.extract_chars(0).expect("chars");

    // `C` at 10 pt advances width / 1000 * 10: 5 for /F1, 9 for /F2.
    let first = a_origin_x(&chars, 700.0);
    let second = a_origin_x(&chars, 600.0);
    assert!((first - 77.0).abs() < 0.5, "/F1's C is 500 wide: A at {first}, want 77");
    assert!((second - 81.0).abs() < 0.5, "/F2's C is 900 wide: A at {second}, want 81");
}
