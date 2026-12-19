//! A small file is opened reading a few kilobytes for its cross-reference
//! table and the tail that points to it.
//!
//! Opening a document reads the `startxref` tail (ISO 32000-1:2008 §7.5.5) and
//! the cross-reference section it points to (§7.5.4). The section was read
//! into a fixed 256 KB block, zeroed before each read, however small the file:
//! on a one-page document of a few hundred bytes that block was most of what
//! opening it allocated. The work is counted, not timed: the bytes reserved to
//! read the section and the tail.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::work::Work;
use pdf_oxide::PdfDocument;

fn reserved_to_open(bytes: Vec<u8>) -> (usize, String) {
    pdf_oxide::work::reset();
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let reserved = pdf_oxide::work::count(Work::XrefBufferBytes);
    (reserved, doc.extract_text(0).expect("text"))
}

#[test]
fn test_a_one_page_file_reserves_a_few_kilobytes_to_read_its_cross_reference_table() {
    let (reserved, text) =
        reserved_to_open(common::one_page("BT /F1 12 Tf 72 700 Td (hello there) Tj ET"));
    assert!(text.contains("hello there"), "the page is read: {text:?}");
    assert!(reserved > 0, "the table is read through the counted buffers");
    assert!(reserved <= 16 * 1024, "{reserved} bytes reserved to open a one-page file");
}

#[test]
fn test_a_file_of_many_objects_reserves_about_its_table_s_size() {
    // 3,000 objects: a table of about 60 KB, read whole.
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
        ),
    ];
    let content = b"BT /F1 12 Tf 72 700 Td (many objects) Tj ET";
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    objects.push((4, 0, stream));
    objects.push((5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()));
    for k in 6..3_000u32 {
        objects.push((k, 0, format!("<< /N {k} >>").into_bytes()));
    }
    let (reserved, text) = reserved_to_open(common::build_pdf_from_objects(&objects));
    assert!(text.contains("many objects"), "the page is read: {text:?}");
    assert!(reserved <= 4 * 60 * 1024, "{reserved} bytes reserved to read a 60 KB table");
}
