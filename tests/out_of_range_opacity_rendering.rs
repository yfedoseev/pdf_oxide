//! A constant-opacity value written slightly outside 0..1 (float rounding in
//! the producer) must render as the nearest valid opacity, never as opaque
//! black.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions, RenderedImage};

fn obj(buf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &str) {
    off[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
}

/// One 200x100 page whose resources hold `gstates` as the ExtGState
/// dictionary body.
fn pdf(gstates: &str, content: &str) -> Vec<u8> {
    let count = 5;
    let mut buf = Vec::new();
    let mut off = vec![0usize; count];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
             /Resources << /ExtGState << {gstates} >> >> >>"
        ),
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    );
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {count}\n0000000000 65535 f \n").as_bytes());
    for o in off.iter().take(count).skip(1) {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

/// RGB of the pixel at user-space (x, y) on a 1 px per unit render.
fn pixel(img: &RenderedImage, x: u32, y_up: u32) -> [u8; 3] {
    let y = img.height - 1 - y_up;
    let i = ((y * img.width + x) * 4) as usize;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

fn render(gstates: &str, content: &str) -> RenderedImage {
    let doc = PdfDocument::from_bytes(pdf(gstates, content)).expect("fixture parses");
    render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("renders")
}

const WHITE: [u8; 3] = [255, 255, 255];

#[test]
fn test_fill_opacity_just_above_one_paints_the_fill_colour() {
    let img = render(
        "/G1 << /ca 1.0000001 /CA 1.0000001 >> /G2 << /ca -0.5 >>",
        "/G1 gs 1 0 0 rg 10 10 80 80 re f /G2 gs 0 0 1 rg 100 10 80 80 re f",
    );
    assert_eq!(pixel(&img, 50, 50), [255, 0, 0], "ca slightly above 1 must stay red");
    assert_eq!(pixel(&img, 140, 50), WHITE, "negative ca clamps to 0 (transparent)");
}

#[test]
fn test_stroke_opacity_outside_range_never_paints_black() {
    let img = render(
        "/G1 << /CA 1.0000001 >> /G2 << /CA -0.0000001 >>",
        "/G1 gs 0 1 0 RG 20 w 0 50 m 90 50 l S /G2 gs 0 0 1 RG 100 50 m 190 50 l S",
    );
    assert_eq!(pixel(&img, 50, 50), [0, 255, 0], "CA slightly above 1 stays green");
    assert_eq!(pixel(&img, 150, 50), WHITE, "CA slightly below 0 is transparent");
}

#[test]
fn test_in_range_half_opacity_is_unchanged() {
    let img = render("/G1 << /ca 0.5 >>", "/G1 gs 1 0 0 rg 10 10 80 80 re f");
    let p = pixel(&img, 50, 50);
    assert_eq!(p[0], 255);
    assert!((120..=136).contains(&p[1]) && (120..=136).contains(&p[2]), "got {p:?}");
}
