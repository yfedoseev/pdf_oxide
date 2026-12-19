//! Nonzero overprint mode does not apply to images or shadings.
//!
//! ISO 32000-1 §8.6.7: nonzero overprint mode "shall apply only to painting
//! operations that use the current colour in the graphics state when the
//! current colour space is DeviceCMYK". It "shall not apply to the painting
//! of images or to any colours that are the result of a computation, such as
//! those in a shading pattern". A DeviceCMYK fill left in the graphics state
//! under `/op true /OPM 1` was composed over a sampled image's and a
//! shading's footprint after they painted, its zero components keeping the
//! backdrop there.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A yellow CMYK backdrop, then `paint` with a CMYK fill whose magenta,
/// yellow and black are zero, under `/op true /OPM 1` when `overprint`.
fn pdf(paint: &str, overprint: bool) -> Vec<u8> {
    let gs = if overprint { "/GS0 gs " } else { "" };
    let content = format!("0 0 1 0 k 0 0 100 100 re f q {gs}1 0 0 0 k {paint} Q");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ExtGState << /GS0 5 0 R >> /XObject << /Im0 6 0 R >> \
         /Shading << /Sh0 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /ExtGState /OP true /op true /OPM 1 >>".to_string(),
        // `RED` stands for the image's three samples, written as bytes below.
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
         /BitsPerComponent 8 /Length 3 >>\nstream\nRED\nendstream"
            .to_string(),
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 1 0] /N 1 >> >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        match o.split_once("RED") {
            // Pure red.
            Some((head, tail)) => {
                out.extend_from_slice(head.as_bytes());
                out.extend_from_slice(&[0xFF, 0x00, 0x00]);
                out.extend_from_slice(tail.as_bytes());
            },
            None => out.extend_from_slice(o.as_bytes()),
        }
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn render(pdf: Vec<u8>) -> image::RgbaImage {
    let doc = PdfDocument::from_bytes(pdf).expect("parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("renders");
    image::load_from_memory(&img.data).expect("PNG").to_rgba8()
}

#[test]
fn test_an_image_paints_alike_under_nonzero_overprint_mode() {
    let paint = "80 0 0 80 10 10 cm /Im0 Do";
    let (with, without) = (render(pdf(paint, true)), render(pdf(paint, false)));
    let centre = |img: &image::RgbaImage| *img.get_pixel(img.width() / 2, img.height() / 2);
    assert!(centre(&without)[0] > 200 && centre(&without)[1] < 60, "{:?}", centre(&without));
    assert_eq!(centre(&with), centre(&without));
}

#[test]
fn test_a_shading_paints_alike_under_nonzero_overprint_mode() {
    let paint = "/Sh0 sh";
    let (with, without) = (render(pdf(paint, true)), render(pdf(paint, false)));
    let centre = |img: &image::RgbaImage| *img.get_pixel(img.width() / 2, img.height() / 2);
    assert_eq!(centre(&with), centre(&without));
}
