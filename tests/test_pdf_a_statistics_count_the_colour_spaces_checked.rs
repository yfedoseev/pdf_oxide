//! The PDF/A validation statistics say how many colour-space uses it examined; the
//! count was declared and read zero for every document.
//!
//! Hand-built one-page documents (no third-party fixture): one paints with
//! DeviceRGB and DeviceCMYK, the other paints nothing.

use pdf_oxide::compliance::{validate_pdf_a, PdfALevel};
use pdf_oxide::document::PdfDocument;

fn pdf_with_content(content: &str) -> Vec<u8> {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>".to_string(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".to_string(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Resources<<>>/Contents 4 0 R>>"
            .to_string(),
        format!("<</Length {}>>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut out = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for offset in offsets {
        out.push_str(&format!("{offset:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    ));
    out.into_bytes()
}

fn stats_of(content: &str) -> pdf_oxide::compliance::ValidationStats {
    let doc = PdfDocument::from_bytes(pdf_with_content(content)).unwrap();
    validate_pdf_a(&doc, PdfALevel::A2b).unwrap().stats
}

#[test]
fn test_a_page_that_paints_in_two_colour_spaces_counts_them() {
    let stats = stats_of("1 0 0 rg 10 10 50 50 re f 0 0 0 1 k 70 70 20 20 re f");
    assert_eq!(stats.pages_checked, 1);
    assert_eq!(stats.color_spaces_checked, 2, "one DeviceRGB use and one DeviceCMYK use");
}

#[test]
fn test_a_page_that_paints_nothing_checks_no_colour_space() {
    let stats = stats_of("q Q");
    assert_eq!(stats.pages_checked, 1);
    assert_eq!(stats.color_spaces_checked, 0);
}
