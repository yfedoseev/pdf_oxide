//! A Flate stream recovered only in part is reported.
//!
//! When zlib stops partway through a damaged stream, the decoder keeps the
//! bytes it had and returns them as the stream (a reader shows what survives,
//! and so should extraction). It said so only in a log line, so a caller got
//! a plausible prefix of the page's text as the whole answer, with nothing to
//! tell it from a complete one.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::PdfDocument;
use std::io::Write;

fn page_with_truncated_contents() -> Vec<u8> {
    let mut content = String::new();
    for i in 0..200 {
        content.push_str(&format!(
            "BT /F1 10 Tf 72 {} Td (Line {i} of a page whose stream is cut short) Tj ET\n",
            780 - (i % 70) * 11
        ));
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(content.as_bytes()).unwrap();
    let full = enc.finish().unwrap();
    let cut = &full[..full.len() / 2];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    push(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    push(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    push(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>",
    );
    let mut stream =
        format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", cut.len()).into_bytes();
    stream.extend_from_slice(cut);
    stream.extend_from_slice(b"\nendstream");
    push(&mut pdf, &stream);
    let xref = pdf.len();
    let n = offsets.len() + 1;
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
fn test_partial_recovery_keeps_the_text_and_says_so() {
    let doc = PdfDocument::from_bytes(page_with_truncated_contents()).unwrap();
    let _ = drain_global_warnings();
    let text = doc.extract_text(0).expect("the surviving text");
    assert!(text.contains("Line 0"), "the recovered prefix is lost: {text:?}");
    let reported = doc
        .structured_warnings()
        .into_iter()
        .chain(drain_global_warnings())
        .any(|w| w.category == WarningCategory::ContentSkipped && w.message.contains("Flate"));
    assert!(reported, "the truncated stream was not reported");
}
