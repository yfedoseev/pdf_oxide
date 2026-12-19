//! A page whose fonts cannot be read is reported by the font listing.
//!
//! `extract_embedded_fonts` walks every page's resources and skipped a page
//! it could not load with `continue`: the list came back without that page's
//! fonts, as `Ok`, indistinguishable from a page that has none. The pages that
//! load are still listed; the one that does not is a `ContentSkipped`
//! structured warning with its index.

use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::PdfDocument;

/// Root `/Kids [3 0 R 99 0 R 4 0 R] /Count 3`: object 99 does not exist.
fn tree_with_a_dangling_kid() -> Vec<u8> {
    let page = |text: &str, contents: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >> % {text}"
        )
    };
    let stream = |text: &str| {
        let content = format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET");
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 99 0 R 4 0 R] /Count 3 >>".to_string(),
        page("Alpha", 5),
        page("Beta", 6),
        stream("Alpha page"),
        stream("Beta page"),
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

#[test]
fn test_a_page_the_font_listing_cannot_read_is_reported() {
    let doc = PdfDocument::from_bytes(tree_with_a_dangling_kid()).unwrap();
    let _ = drain_global_warnings();
    doc.extract_embedded_fonts().expect("the readable pages");
    let skipped = doc
        .structured_warnings()
        .into_iter()
        .chain(drain_global_warnings())
        .any(|w| w.category == WarningCategory::ContentSkipped && w.page == Some(1));
    assert!(skipped, "page 1 was left out of the font listing without a warning");
}
