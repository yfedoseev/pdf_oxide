//! The C ABI gives each character's place in the content stream. Sequence 0
//! is the first character drawn and a valid answer: only the error code says
//! whether a call failed.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::ffi::*;

/// The lower line is drawn first, so the list (top to bottom) starts with the
/// character drawn fourth.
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
        b"BT /F1 10 Tf 72 100 Td (Low) Tj ET BT /F1 10 Tf 72 700 Td (High) Tj ET",
    );
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_characters_sequence_is_its_place_in_the_drawing_order() {
    let bytes = page();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    let list = pdf_document_extract_chars(doc, 0, &mut err);
    assert!(!list.is_null(), "extract: {err}");

    let n = pdf_oxide_char_count(list);
    let mut by_sequence = vec![String::new(); n as usize];
    for i in 0..n {
        let mut code = -1;
        let seq = pdf_oxide_char_get_sequence(list, i, &mut code);
        assert_eq!(code, 0, "a valid index succeeds, whatever the value");
        assert!((seq as usize) < by_sequence.len(), "sequence {seq} out of range");
        let mut ch = -1;
        let unicode = pdf_oxide_char_get_char(list, i, &mut ch);
        assert_eq!(ch, 0);
        by_sequence[seq as usize].push(char::from_u32(unicode).unwrap());
    }
    // Sorting by sequence gives the order the stream draws them in.
    assert_eq!(by_sequence.concat(), "LowHigh");

    // An index the list does not have, a negative one and no list give 0 and
    // an error code.
    for bad in [n, -1] {
        let mut code = 0;
        assert_eq!(pdf_oxide_char_get_sequence(list, bad, &mut code), 0);
        assert_ne!(code, 0);
    }
    let mut code = 0;
    assert_eq!(pdf_oxide_char_get_sequence(std::ptr::null(), 0, &mut code), 0);
    assert_ne!(code, 0);

    pdf_oxide_char_list_free(list);
    pdf_document_free(doc);
}
