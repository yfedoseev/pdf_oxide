//! Extraction and rendering stop at the same operator of a content stream that
//! exceeds the operator cap, and the truncation names its page.
//!
//! ISO 32000-1:2008 Annex C lets a reader bound what it will process. The
//! renderer stops a stream at its operator cap; the text parsers counted only
//! the operators that can carry text, never reached the cap, and returned text
//! drawn after the point where the page stopped painting — white labels on a
//! figure came back as text on a page that showed nothing behind them. The
//! warning that reported the truncation carried no page either.
#![cfg(feature = "rendering")]

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// One more no-op path operator than the default cap, around white text on a
/// dark bar: after them when `text_last`, before them otherwise.
fn page(text_last: bool) -> Vec<u8> {
    let filler = "0 0 m\n".repeat(1_000_001);
    let art = "0.2 0.3 0.4 rg 72 600 300 40 re f BT 1 g /F1 12 Tf 80 615 Td (White text) Tj ET\n";
    let content = if text_last {
        format!("{filler}{art}")
    } else {
        format!("{art}{filler}")
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

fn cap_pages(doc: &PdfDocument) -> Vec<Option<usize>> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::OperatorCapExceeded)
        .map(|w| w.page)
        .collect()
}

#[test]
fn test_text_past_the_cap_is_not_extracted() {
    let doc = PdfDocument::from_bytes(page(true)).unwrap();
    assert!(doc.extract_chars(0).unwrap().is_empty());
    let pages = cap_pages(&doc);
    assert!(!pages.is_empty() && pages.iter().all(|&p| p == Some(0)), "{pages:?}");
}

#[test]
fn test_text_before_the_cap_is_extracted() {
    let doc = PdfDocument::from_bytes(page(false)).unwrap();
    let text: String = doc
        .extract_chars(0)
        .unwrap()
        .iter()
        .map(|c| c.char)
        .collect();
    assert_eq!(text.replace(' ', ""), "Whitetext");
}

#[test]
fn test_a_truncated_render_names_its_page() {
    let doc = PdfDocument::from_bytes(page(true)).unwrap();
    render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let pages = cap_pages(&doc);
    assert!(!pages.is_empty() && pages.iter().all(|&p| p == Some(0)), "{pages:?}");
}
