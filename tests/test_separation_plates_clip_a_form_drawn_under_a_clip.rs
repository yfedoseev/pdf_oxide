//! A Form XObject painted under a clipping path is clipped by it on the
//! separation plates as on the composite page (ISO 32000-1:2008 §8.10.1: the
//! form is painted in the graphics state in effect at `Do`, the clipping path
//! included; §8.5.4). A form that fills the whole page in black, drawn under
//! a 20 x 20 clip, inks the Black plate inside the clip only.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

#[test]
fn test_a_form_under_a_clip_inks_the_plate_inside_the_clip_only() {
    let doc = PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /XObject << /Fm 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("", "q 10 10 20 20 re W n /Fm Do Q")),
        (
            5,
            0,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100]",
                "0 0 0 1 k 0 0 100 100 re f",
            ),
        ),
    ]))
    .unwrap();
    let plate = render_separation(&doc, 0, "Black", 72).unwrap();
    let at = |x: u32, y_from_top: u32| plate.data[(y_from_top * plate.width + x) as usize];
    assert!(at(20, 80) > 240, "inside the clip the plate is inked: {}", at(20, 80));
    assert!(at(60, 40) < 16, "outside the clip the plate is clear: {}", at(60, 40));
}
