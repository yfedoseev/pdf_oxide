//! A file declaring a PDF version newer than the reader supports opens with
//! that version and a warning; a malformed header opens as 1.4, reported.
//!
//! ISO 32000-1:2008 Annex I.2: a conforming reader shall attempt to read a
//! file whose version is more recent than its own, and should warn that it
//! may not read it successfully. The lenient reader replaced such a version
//! with 1.4 and said nothing to the caller, so the declared version was lost.

use pdf_oxide::PdfDocument;

fn page(header: &str) -> Vec<u8> {
    let mut pdf = format!("{header}\n").into_bytes();
    let mut off = [0usize; 4];
    for (id, body) in [
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>"),
    ] {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for id in 1..=3 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_newer_pdf_version_is_kept_and_reported() {
    let doc = PdfDocument::from_bytes(page("%PDF-3.0")).expect("a newer version opens");
    assert_eq!(doc.version(), (3, 0));
    let warnings = doc.structured_warnings();
    assert_eq!(
        warnings
            .iter()
            .filter(|w| w.spec_section == Some("I.2"))
            .count(),
        1,
        "{warnings:?}"
    );
    assert_eq!(doc.page_count().unwrap(), 1);
}

#[test]
fn test_a_malformed_version_opens_as_1_4_and_is_reported() {
    let doc = PdfDocument::from_bytes(page("%PDF-1.x")).expect("a malformed header opens");
    assert_eq!(doc.version(), (1, 4));
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.message.contains("no readable version")),
        "{warnings:?}"
    );
}
