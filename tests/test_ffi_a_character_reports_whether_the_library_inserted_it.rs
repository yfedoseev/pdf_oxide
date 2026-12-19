//! The C ABI reports, for each character `extract_chars` returns, whether the
//! library inserted it or the content stream shows it.
//!
//! ISO 32000-1:2008 §9.4.3: a number in a `TJ` array moves the text position;
//! the standard has no word space there. The space `extract_chars` adds at a
//! word gap is the library's, and `pdf_oxide_char_get_synthetic` says so, as
//! `TextChar::synthetic` does in Rust. Every drawn glyph, and every index the
//! list does not have, reports `false`.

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
fn test_a_character_reports_whether_the_library_inserted_it() {
    let bytes = page();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    let list = pdf_document_extract_chars(doc, 0, &mut err);
    assert!(!list.is_null(), "extract: {err}");

    let n = pdf_oxide_char_count(list);
    let mut inserted = Vec::new();
    for i in 0..n {
        let mut code = -1;
        let ch = pdf_oxide_char_get_char(list, i, &mut code);
        let synthetic = pdf_oxide_char_get_synthetic(list, i, &mut code);
        assert_eq!(code, 0, "index {i}");
        if synthetic {
            inserted.push(char::from_u32(ch).unwrap());
        }
    }
    assert_eq!(inserted, vec![' '], "one gap, one inserted space, no drawn glyph");

    // An index the list does not have, a negative one and no list at all report
    // an error and `false`.
    let mut code = 0;
    assert!(!pdf_oxide_char_get_synthetic(list, n, &mut code));
    assert_ne!(code, 0);
    code = 0;
    assert!(!pdf_oxide_char_get_synthetic(list, -1, &mut code));
    assert_ne!(code, 0);
    code = 0;
    assert!(!pdf_oxide_char_get_synthetic(std::ptr::null(), 0, &mut code));
    assert_ne!(code, 0);

    pdf_oxide_char_list_free(list);
    pdf_document_free(doc);
}
