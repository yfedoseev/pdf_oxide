//! A page naming more inks than any press prints is separated into a
//! bounded number of plates, and the inks left out are reported.
//!
//! With overprint off, painting in one ink erases the painted area on every
//! other plate (§11.7.4), so separating a page costs its paint operators times
//! its inks. A page naming thousands of inks, each painted once, cost millions
//! of plate rasterisations. Annex C limits a `DeviceN` space to 32 colorants
//! and a press prints a handful; spot plates past 256 plates are now left out,
//! each named in a warning, and the process plates are always kept.
#![cfg(feature = "rendering")]

use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::rendering::render_separations;
use pdf_oxide::PdfDocument;

fn page(inks: usize) -> Vec<u8> {
    let tint = "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>";
    let spaces: String = (0..inks)
        .map(|i| format!("/CS{i} [/Separation /Ink{i} /DeviceCMYK {tint}] "))
        .collect();
    let content: String = (0..inks)
        .map(|i| format!("/CS{i} cs 1 scn 0 0 100 100 re f\n"))
        .collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ColorSpace << {spaces}>> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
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
fn test_plates_past_the_limit_are_left_out_and_reported() {
    let doc = PdfDocument::from_bytes(page(300)).expect("open");
    let _ = drain_global_warnings();
    let plates = render_separations(&doc, 0, 72).expect("render");
    assert!(plates.len() <= 256, "{} plates", plates.len());
    let reported = drain_global_warnings()
        .into_iter()
        .chain(doc.structured_warnings())
        .any(|w| w.category == WarningCategory::ContentSkipped && w.message.contains("left out"));
    assert!(reported, "the inks left out were not reported");
    // The process plates are never the ones left out.
    for process in ["Cyan", "Magenta", "Yellow", "Black"] {
        assert!(plates.iter().any(|p| p.ink_name == process), "{process} left out");
    }
}

#[test]
fn test_a_page_of_a_few_inks_keeps_every_plate() {
    let doc = PdfDocument::from_bytes(page(6)).expect("open");
    let plates = render_separations(&doc, 0, 72).expect("render");
    for i in 0..6 {
        assert!(plates.iter().any(|p| p.ink_name == format!("Ink{i}")), "Ink{i} missing");
    }
}
