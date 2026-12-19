//! A document holds its bytes once: the reader and `source_bytes()` share
//! one allocation.
//!
//! `PdfDocument::from_bytes` cloned the whole file — `source_bytes`, kept for
//! the editing and signing APIs that re-read the bytes, was a second copy
//! beside the reader's — so opening a very large scanned file peaked at
//! about twice its size resident before a page was read. Peak memory should
//! scale with the file, not with two of it.
//!
//! The pin is on the sharing itself, not on a memory figure the box would
//! make flaky: the bytes `source_bytes()` returns are the allocation the
//! document was given, which the reader reads from.

use pdf_oxide::PdfDocument;
use std::sync::Arc;

fn page() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 1 0 0 1 72 700 Tm (shared) Tj ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_the_reader_and_source_bytes_share_one_allocation() {
    let bytes = Arc::new(page());
    let doc = PdfDocument::from_bytes(Arc::clone(&bytes)).expect("opens");
    let held = doc.source_bytes().expect("the bytes");
    assert_eq!(&**held, &bytes[..], "source_bytes() are the file's bytes");
    assert!(
        Arc::ptr_eq(&held, &bytes),
        "source_bytes() hands back the allocation the document was given, not a copy"
    );
    // The document still reads through them.
    assert!(doc.extract_text(0).expect("text").contains("shared"));
}
