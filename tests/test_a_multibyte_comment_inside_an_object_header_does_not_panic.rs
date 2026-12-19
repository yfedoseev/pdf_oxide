//! An object header whose line holds a comment of multi-byte (or invalid)
//! UTF-8 is read without a panic, and the object is found.
//!
//! ISO 32000-1:2008 §7.2.3 lets a comment stand wherever white space may, and
//! §7.3.10 puts the `obj` keyword after the object and generation numbers;
//! the file's bytes are not text. Deciding "has the `obj` word come yet?" on a
//! lossily decoded string made byte offsets land inside a character.
//!
//! These are guards: the header is accumulated as bytes, so they pass on the
//! current code and keep it so.

use pdf_oxide::PdfDocument;

/// A one-page file whose second object's header is `2 0 <comment>` followed
/// by a line break and `obj`, with a correct cross-reference table.
fn file_with_header_comment(comment: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 %");
    pdf.extend_from_slice(comment);
    pdf.extend_from_slice(b"\nobj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", offsets.len())
            .as_bytes(),
    );
    pdf
}

fn page_count_of(comment: &[u8]) -> usize {
    let doc = PdfDocument::from_bytes(file_with_header_comment(comment))
        .expect("a header comment does not stop the file from opening");
    doc.page_count().expect("page count")
}

#[test]
fn test_a_two_byte_character_in_a_header_comment_is_read() {
    // `é` is two bytes: the byte three before `obj` is inside it.
    assert_eq!(page_count_of("é".as_bytes()), 1);
}

#[test]
fn test_a_three_and_four_byte_character_in_a_header_comment_is_read() {
    assert_eq!(page_count_of("日本".as_bytes()), 1);
    assert_eq!(page_count_of("😀".as_bytes()), 1);
}

#[test]
fn test_an_invalid_utf8_byte_in_a_header_comment_is_read() {
    assert_eq!(page_count_of(b"\xFF"), 1);
    assert_eq!(page_count_of(b"\xC3\x28\xFF\xFE"), 1);
}
