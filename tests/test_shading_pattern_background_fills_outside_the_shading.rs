//! A shading pattern's `/Background` colours the part of the filled area the
//! shading does not reach; `sh` ignores it.
//!
//! ISO 32000-1:2008 Table 78, `/Background`: "this colour shall be used,
//! before any painting operation involving the shading, to fill those
//! portions of the area to be painted that lie outside the bounds of the
//! shading object", and "is applied only when the shading is used as part of
//! a shading pattern, not when it is painted directly with the `sh`
//! operator" (Table 77 repeats the second half). A pdfium fixture fills a
//! rectangle with an unextended radial pattern over a dark `/Background`;
//! pdfium and poppler paint the rectangle dark with the circles on top, and
//! we left it white around and inside them.
//!
//! The fixture is built in code: a 200 × 200 page, a radial shading of
//! radius 40 about (100, 100) with `/Extend [false false]`, red at the
//! centre and red at the rim, over a blue `/Background`.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const SHADING: &str = "<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [100 100 0 100 100 40] \
     /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [1 0 0] /N 1 >> \
     /Extend [false false] /Background [0 0 1] >>";

/// A page whose content is `content`, with the shading available both as a
/// pattern `/P1` and as a shading resource `/Sh1`.
fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Pattern << /P1 5 0 R >> /Shading << /Sh1 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /PatternType 2 /Shading 6 0 R >>".to_string(),
        SHADING.to_string(),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn render(content: &str) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(page(content)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

fn at(img: &image::RgbImage, x: u32, y: u32) -> [u8; 3] {
    let p = img.get_pixel(x, 200 - y);
    [p[0], p[1], p[2]]
}

#[test]
fn test_pattern_fill_paints_the_background_where_the_shading_does_not_reach() {
    let img = render("/Pattern cs /P1 scn 50 50 100 100 re f");
    let corner = at(&img, 55, 55);
    assert!(
        corner[2] > 200 && corner[0] < 50,
        "the corner of the fill is /Background blue: {corner:?}"
    );
    let centre = at(&img, 100, 100);
    assert!(
        centre[0] > 200 && centre[2] < 50,
        "inside the circle is the shading's red: {centre:?}"
    );
    let outside = at(&img, 30, 30);
    assert!(
        outside.iter().all(|&c| c > 245),
        "outside the filled path nothing is painted: {outside:?}"
    );
}

#[test]
fn test_sh_ignores_the_background() {
    let img = render("q 50 50 100 100 re W n /Sh1 sh Q");
    let corner = at(&img, 55, 55);
    assert!(
        corner.iter().all(|&c| c > 245),
        "sh leaves the unreached area alone: {corner:?}"
    );
    let centre = at(&img, 100, 100);
    assert!(centre[0] > 200 && centre[2] < 50, "the shading itself is painted: {centre:?}");
}
