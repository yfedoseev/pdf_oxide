//! A form whose `/BBox` has no area paints nothing.
//!
//! ISO 32000-1:2008 Table 95: the form's `/BBox` clips it. A box of zero
//! width or height clips everything away; it was treated as no clip, so
//! the form's content painted in full.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page drawing form `/Fm0`, whose stream is `form`, with `form_dict`
/// entries; object 6 is the array `indirect`.
fn page(form: &str, form_dict: &str, indirect: &str) -> Vec<u8> {
    let content = "/Fm0 Do";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /XObject << /Fm0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form {form_dict} /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        indirect.to_string(),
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

/// Whether each point (PDF coordinates, y up) is painted.
fn painted(pdf: Vec<u8>, points: &[(usize, usize)]) -> Vec<bool> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    points
        .iter()
        .map(|&(x, y)| img.data[((h - 1 - y) * w + x) * 4] < 128)
        .collect()
}

#[test]
fn test_zero_width_bbox_hides_the_form() {
    let pdf = page("0 0 0 1 k 20 20 10 10 re f", "/BBox [0 0 0 10]", "null");
    assert_eq!(painted(pdf, &[(25, 25)]), vec![false]);
}

#[test]
fn test_a_bbox_with_area_still_shows_the_form() {
    let pdf = page("0 0 0 1 k 20 20 10 10 re f", "/BBox [0 0 40 40]", "null");
    assert_eq!(painted(pdf, &[(25, 25)]), vec![true]);
}
