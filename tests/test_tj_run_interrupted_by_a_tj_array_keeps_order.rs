//! A `Tj` run interrupted by a `TJ` array keeps its place before the array.
//!
//! Consecutive `Tj` strings are buffered into one run. A `TJ` array built and
//! flushed its own run without first flushing the pending `Tj` run, so that
//! run stayed open across the array, took the next `Tj` as well, and was
//! emitted after it: a footer drawn `4 | ` (Tj), `Version 1.1` (TJ),
//! ` | 2023-08-02` (Tj) read `4 | | 2023-08-02Version 1.1`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 8 Tf 60 40 Td (4 | ) Tj [(Ver) 20 (sion 1.1)] TJ ( | 2023-08-02) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_text_reads_the_footer_in_drawing_order() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert_eq!(squash(&doc.extract_text(0).unwrap()), "4 | Version 1.1 | 2023-08-02");
}

#[test]
fn test_spans_follow_drawing_order_with_their_own_boxes() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let joined: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(squash(&joined), "4 | Version 1.1 | 2023-08-02", "{spans:?}");
    // Each span's box starts where its own text starts: left to right.
    let xs: Vec<f32> = spans.iter().map(|s| s.bbox.x).collect();
    assert!(xs.windows(2).all(|w| w[0] <= w[1]), "{xs:?}");
}

#[test]
fn test_markdown_reads_the_footer_in_drawing_order() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        squash(&md).contains("4 | Version 1.1 | 2023-08-02")
            || squash(&md).contains("4 \\| Version 1.1 \\| 2023-08-02"),
        "{md}"
    );
}
