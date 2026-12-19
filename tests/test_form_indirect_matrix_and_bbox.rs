//! A form XObject's `/Matrix` and `/BBox` apply when they are indirect.
//!
//! ISO 32000-1:2008 Table 95: `/Matrix` maps form space to user space and is
//! the identity only when absent; `/BBox` clips the form. §7.3.10: either
//! may be an indirect object. Only a direct array was read, so an indirect
//! matrix was taken as the identity and an indirect bounding box clipped
//! nothing.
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
fn test_indirect_matrix_places_the_form() {
    // The unit square, scaled by 20 and moved to (100, 50).
    let pdf = page("0 0 1 1 re f", "/BBox [0 0 1 1] /Matrix 6 0 R", "[20 0 0 20 100 50]");
    assert_eq!(painted(pdf, &[(110, 60), (0, 0)]), vec![true, false]);
}

#[test]
fn test_indirect_bbox_clips_the_form() {
    let pdf = page("0 0 80 80 re f", "/BBox 6 0 R", "[0 0 10 10]");
    assert_eq!(painted(pdf, &[(5, 5), (50, 50)]), vec![true, false]);
}
