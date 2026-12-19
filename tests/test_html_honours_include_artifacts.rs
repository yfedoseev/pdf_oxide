//! HTML leaves out artifacts when asked to, as Markdown does.
//!
//! `ConversionOptions::include_artifacts = false` asks for the spec-correct
//! output: content marked `/Artifact` (ISO 32000-1 §14.8.2.2) — running
//! heads, folios — is not part of the document's text. Markdown honoured
//! the option; the HTML converter had no artifact check, so the running
//! head came through whatever was asked.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "/Artifact << /Type /Pagination /Subtype /Header >> BDC \
                   BT /F1 9 Tf 72 760 Td (QUARTERLY REVIEW RUNNING HEAD) Tj ET EMC\n\
                   BT /F1 11 Tf 72 700 Td (The body of the page is ordinary prose.) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn options(include_artifacts: bool) -> ConversionOptions {
    ConversionOptions {
        include_artifacts,
        ..Default::default()
    }
}

#[test]
fn test_html_leaves_out_artifacts_when_asked() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &options(false)).expect("html");
    assert!(html.contains("ordinary prose"), "{html}");
    assert!(!html.contains("RUNNING HEAD"), "the artifact came through:\n{html}");
}

#[test]
fn test_markdown_and_the_default_are_unchanged() {
    // **The controls.** Markdown already left it out; by default both keep it.
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &options(false)).expect("markdown");
    assert!(!md.contains("RUNNING HEAD"), "{md}");
    let html = doc.to_html(0, &options(true)).expect("html");
    assert!(html.contains("RUNNING HEAD"), "{html}");
}
