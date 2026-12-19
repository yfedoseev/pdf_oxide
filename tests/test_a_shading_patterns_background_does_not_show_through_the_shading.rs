//! A shading pattern's `/Background` does not show through the shading.
//!
//! Table 78: `/Background` fills "those portions of the area to be painted
//! that lie outside the bounds of the shading object". The renderer painted it
//! over the whole area through the coverage mask, then the shading through the
//! same mask. Where coverage is whole the shading hides it; where coverage is
//! partial — every anti-aliased edge, and every sample of a scaled image mask
//! — the two composite in turn, and the background is added under the
//! shading: a CCITT mask painted with a red shading pattern came out a weaker
//! red with a grid of darker lines along its sample edges.
//!
//! The background and the shading are one painting operation over the area
//! (§8.7.4.3) and are now composited together, then through the coverage mask
//! once. The fixture fills a rectangle whose edges fall on half pixels with a
//! radial shading extended in both directions, so the shading reaches every
//! point and the blue `/Background` has nowhere to show.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const SHADING: &str = "<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [100 100 0 100 100 40] \
     /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [1 0 0] /N 1 >> \
     /Extend [true true] /Background [0 0 1] >>";

/// A page whose content is `content`, with the shading available both as a
/// pattern `/P1` and as a shading resource `/Sh1`.
fn page(content: &str, shading: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Pattern << /P1 5 0 R >> /Shading << /Sh1 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /PatternType 2 /Shading 6 0 R >>".to_string(),
        shading.to_string(),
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

fn render(content: &str, shading: &str) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(page(content, shading)).expect("open");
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
fn test_the_background_is_not_added_under_a_partially_covered_shading() {
    let img = render("/Pattern cs /P1 scn 50.5 50.5 99 99 re f", SHADING);
    // Red over white at any coverage keeps green and blue equal; the blue
    // background composited under the shading lifts blue above green.
    let tinted: Vec<_> = img
        .enumerate_pixels()
        .filter(|(_, _, p)| i32::from(p[2]) > i32::from(p[1]) + 4)
        .map(|(x, y, p)| (x, y, p.0))
        .take(5)
        .collect();
    assert!(tinted.is_empty(), "the background shows through at: {tinted:?}");
}

/// **The control.** Where the shading does not reach, the background still
/// fills the area.
#[test]
fn test_the_background_still_fills_where_the_shading_does_not_reach() {
    let unextended = SHADING.replace("/Extend [true true]", "/Extend [false false]");
    let img = render("/Pattern cs /P1 scn 50 50 100 100 re f", &unextended);
    let corner = at(&img, 55, 55);
    assert!(corner[2] > 200 && corner[0] < 50, "the corner is /Background blue: {corner:?}");
}
