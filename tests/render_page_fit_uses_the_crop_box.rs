//! Fitting a page to a pixel box sizes it by the region the render shows.
//!
//! ISO 32000-1:2008 Table 30: the crop box is "the region to which the
//! contents of the page shall be clipped … when displayed or printed". The
//! render draws the crop box, but `render_page_fit` computed its scale from
//! the media box, so a page cropped to half its media box came out at half
//! the requested size.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page_fit, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(boxes: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R {boxes} >>"),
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

fn fitted(boxes: &str, w: u32, h: u32) -> (u32, u32) {
    let doc = PdfDocument::from_bytes(page(boxes)).unwrap();
    let img = render_page_fit(&doc, 0, w, h, &RenderOptions::with_dpi(72)).unwrap();
    (img.width, img.height)
}

#[test]
fn test_fit_scales_the_crop_box_to_the_requested_size() {
    let (w, h) = fitted("/MediaBox [0 0 1000 1000] /CropBox [0 0 500 500]", 1000, 1000);
    assert!(w.abs_diff(1000) <= 1 && h.abs_diff(1000) <= 1, "{w}x{h}");
}

#[test]
fn test_fit_of_a_rotated_cropped_page_uses_the_turned_crop_box() {
    // A 400×200 crop box turned 90° shows 200 wide and 400 high.
    let (w, h) =
        fitted("/MediaBox [0 0 1000 1000] /CropBox [100 100 500 300] /Rotate 90", 200, 400);
    assert!(w.abs_diff(200) <= 1 && h.abs_diff(400) <= 1, "{w}x{h}");
}

#[test]
fn test_fit_without_a_crop_box_uses_the_media_box() {
    let (w, h) = fitted("/MediaBox [0 0 612 792]", 306, 396);
    assert!(w.abs_diff(306) <= 1 && h.abs_diff(396) <= 1, "{w}x{h}");
}
