//! A journal hyphen wrap with a citation in the seam must still join the word.
//!
//! ISO 32000-1:2008 §14.8.2.2.3 treats a hyphen at a line break as a wrap
//! the consumer reconstitutes. `to_markdown` already emits `formulations`.
//! `extract_text` shares `dehyphenate_line_breaks` but a superscript
//! `58,59` sitting between `formu-` and `lations` blocked the join, so
//! v0.3.78's `.text` token `formulations` vanished from HEAD `.text`
//! while HEAD `.md` kept it.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn hyphen_citation_wrap_pdf() -> Vec<u8> {
    // Line 1 ends `formu-`; a small citation run; line 2 begins `lations`.
    let content = b"BT /F1 12 Tf\n\
        1 0 0 1 50 700 Tm (The corresponding mathematical formu-) Tj\n\
        1 0 0 1 400 704 Tm (58,59) Tj\n\
        1 0 0 1 50 684 Tm (lations are as follows) Tj\n\
        ET";
    build_pdf(content)
}

fn build_pdf(content: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    let obj = |pdf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &[u8]| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, &mut off, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut pdf,
        &mut off,
        5,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for id in 1..6 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_extract_text_joins_a_hyphen_wrap_with_a_citation_in_the_seam() {
    let doc = PdfDocument::from_bytes(hyphen_citation_wrap_pdf()).expect("parse");
    let text = doc.extract_text(0).expect("extract_text");
    assert!(
        text.contains("formulations"),
        "extract_text must rejoin formu- + 58,59 + lations, got: {text:?}"
    );
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown");
    assert!(
        md.contains("formulations"),
        "markdown must still carry the joined word, got: {md:?}"
    );
}
