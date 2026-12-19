//! An object written over many lines is read through one line buffer.
//!
//! An indirect object's body is read from the file a line at a time up to
//! `endobj` (ISO 32000-1:2008 §7.3.10). Each line was read into a buffer of
//! its own, made and dropped per line, so a dictionary written one entry to a
//! line cost an allocation per entry. The work is counted, not timed: the line
//! buffers made.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::work::Work;
use pdf_oxide::PdfDocument;

/// One page whose resource dictionary is written over `lines` lines.
fn page_with_resources_over(lines: usize) -> Vec<u8> {
    let mut resources = String::from("<<\n/Font << /F1 5 0 R >>\n");
    for k in 0..lines {
        resources.push_str(&format!("/K{k} {k}\n"));
    }
    resources.push_str(">>");
    let content = b"BT /F1 12 Tf 72 700 Td (written over lines) Tj ET";
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources 6 0 R /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (6, 0, resources.into_bytes()),
    ])
}

fn buffers(lines: usize) -> usize {
    let doc = PdfDocument::from_bytes(page_with_resources_over(lines)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("written over lines"), "the page is read: {text:?}");
    pdf_oxide::work::count(Work::ObjectLineBuffers)
}

#[test]
fn test_a_dictionary_of_two_thousand_lines_is_read_through_a_few_line_buffers() {
    let (small, large) = (buffers(10), buffers(2_000));
    assert!(large <= small + 4, "10 lines made {small} line buffers, 2,000 made {large}");
}
