//! On a separation plate a form is clipped to its `/BBox`, as on the page.
//!
//! ISO 32000-1:2008 Table 95 and §8.10.1: after `/Matrix` is concatenated,
//! the form is clipped to `/BBox`. The plate renderer ran the form's content
//! without the clip, so a form filling past its box inked the plate there.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

/// A 100x100 page drawing a DeviceCMYK form with `/BBox [0 0 10 10]` whose
/// content fills `[0 0 50 50]` with black.
fn page() -> Vec<u8> {
    let content = "/Fm0 Do";
    let form = "0 0 0 1 k 0 0 50 50 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Fm0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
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
    pdf
}

#[test]
fn test_black_plate_has_ink_only_inside_the_bbox() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let plate = render_separation(&doc, 0, "Black", 72).unwrap();
    let w = plate.width as usize;
    let h = plate.height as usize;
    let at = |x: usize, y: usize| plate.data[(h - 1 - y) * w + x];
    assert!(at(5, 5) > 200, "inside the box");
    assert_eq!(at(30, 30), 0, "outside the box, inside the fill");
}
