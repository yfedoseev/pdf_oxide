//! The C ABI gives each character's vertical extent, glyph advance and
//! text rendering matrix, as `TextChar` has them in Rust.
//!
//! ISO 32000-1:2008 §9.4.4 (the text rendering matrix) and §9.2.4 (glyph
//! displacement): `ascent` and `descent` bound the glyph above and below the
//! baseline, `rendered_advance` is the displacement to the next glyph and the
//! matrix places the glyph on the page.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::ffi::*;

/// Helvetica; two words set apart by one `TJ` offset, so one space is inserted.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 10 Tf 72 700 Td [(Opening) -2000 (Balance)] TJ ET",
    );
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_character_gives_its_extent_advance_and_matrix() {
    let bytes = page();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    let list = pdf_document_extract_chars(doc, 0, &mut err);
    assert!(!list.is_null(), "extract: {err}");

    let mut code = -1;
    let ascent = pdf_oxide_char_get_ascent(list, 0, &mut code);
    assert_eq!(code, 0);
    let descent = pdf_oxide_char_get_descent(list, 0, &mut code);
    assert_eq!(code, 0);
    let advance = pdf_oxide_char_get_rendered_advance(list, 0, &mut code);
    assert_eq!(code, 0);
    assert!(ascent > 0.0 && ascent < 20.0, "ascent {ascent}");
    assert!(descent < 0.0 && descent > -10.0, "descent {descent}");
    assert!(advance > 0.0 && advance < 20.0, "advance {advance}");

    // The first glyph drawn is the first in the stream.
    let sequence = pdf_oxide_char_get_sequence(list, 0, &mut code);
    assert_eq!(code, 0);
    assert_eq!(sequence, 0);
    let mut matrix = [0.0f32; 6];
    let has = pdf_oxide_char_get_matrix(list, 0, matrix.as_mut_ptr(), &mut code);
    assert_eq!(code, 0);
    assert!(has, "a drawn glyph has a matrix");
    // 10 pt text at (72, 700): the translation is the glyph origin.
    assert!(
        (matrix[4] - 72.0).abs() < 0.01 && (matrix[5] - 700.0).abs() < 0.01,
        "{matrix:?}"
    );

    // An index the list does not have, a negative one and no list report an
    // error and a neutral value.
    let n = pdf_oxide_char_count(list);
    for bad in [n, -1] {
        let mut code = 0;
        assert_eq!(pdf_oxide_char_get_ascent(list, bad, &mut code), 0.0);
        assert_ne!(code, 0);
        code = 0;
        assert!(!pdf_oxide_char_get_matrix(list, bad, matrix.as_mut_ptr(), &mut code));
        assert_ne!(code, 0);
    }
    let mut code = 0;
    assert_eq!(pdf_oxide_char_get_descent(std::ptr::null(), 0, &mut code), 0.0);
    assert_ne!(code, 0);
    code = 0;
    assert!(!pdf_oxide_char_get_matrix(list, 0, std::ptr::null_mut(), &mut code));
    assert_ne!(code, 0);

    pdf_oxide_char_list_free(list);
    pdf_document_free(doc);
}
