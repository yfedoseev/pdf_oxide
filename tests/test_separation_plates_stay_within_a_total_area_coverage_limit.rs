//! Separation plates can be held to a total area coverage (TAC) limit.
//!
//! A press profile caps the sum of the process inks at a point, typically
//! 300 to 330 per cent. A page that paints `1 1 1 1 k` is 400 per cent there.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{
    limit_total_area_coverage, render_separations, render_separations_within_tac, tac_report,
    total_area_coverage,
};
use pdf_oxide::PdfDocument;

fn page_with(content: &str) -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 40] /Contents 4 0 R /Resources << >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
    PdfDocument::from_bytes(pdf).unwrap()
}

/// Rich black, all four inks: 400 per cent in the left half, a 20 per cent
/// tint of black alone in the right half.
const CONTENT: &str = "1 1 1 1 k 0 0 20 40 re f 0 0 0 0.2 k 20 0 20 40 re f";

#[test]
fn test_total_area_coverage_is_measured_on_the_rendered_plates() {
    let doc = page_with(CONTENT);
    let plates = render_separations(&doc, 0, 72).unwrap();
    let map = total_area_coverage(&plates, false).unwrap();
    let at = |x: usize, y: usize| map.percent[y * map.width as usize + x];
    assert!((at(5, 20) - 400.0).abs() < 1.0, "{}", at(5, 20));
    assert!((at(30, 20) - 20.0).abs() < 1.0, "{}", at(30, 20));
    let report = tac_report(&plates, 300.0, false).unwrap();
    assert!(report.exceeds_limit());
    assert!(report.pixels_over > 0 && report.pixels_over < report.pixels);
}

#[test]
fn test_limiting_brings_the_plates_within_the_limit_and_says_so() {
    let doc = page_with(CONTENT);
    let (plates, before) = render_separations_within_tac(&doc, 0, 72, 300.0).unwrap();
    assert!(before.exceeds_limit());
    let after = tac_report(&plates, 300.0, false).unwrap();
    assert!(!after.exceeds_limit(), "{after:?}");
    assert!(after.max_percent > 290.0, "no more reduced than needed: {after:?}");
    // The black is kept where it was: the 100 per cent in the left half and the
    // 20 per cent tint in the right.
    let black = plates.iter().find(|p| p.ink_name == "Black").unwrap();
    let at = |x: usize, y: usize| black.data[y * black.width as usize + x];
    assert!(at(5, 20) >= 250);
    assert!((i32::from(at(30, 20)) - 51).abs() <= 2);
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("total area coverage")
                && w.category == pdf_oxide::extractors::warnings::WarningCategory::ContentChanged),
        "the change is reported"
    );
}

#[test]
fn test_a_page_within_the_limit_is_returned_unchanged() {
    let doc = page_with("0 0 0 0.5 k 0 0 40 40 re f");
    let plain = render_separations(&doc, 0, 72).unwrap();
    let mut limited = plain.clone();
    limit_total_area_coverage(&mut limited, 300.0).unwrap();
    for (a, b) in plain.iter().zip(&limited) {
        assert_eq!(a.data, b.data);
    }
}
