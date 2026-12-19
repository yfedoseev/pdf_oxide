//! A Type 3 `d1` glyph shown under a shading-pattern fill is painted with the
//! pattern, as an outline glyph is.
//!
//! ISO 32000-1:2008 §9.6.5: a glyph description that begins with `d1` "shall
//! be painted using the current fill colour", every colour operator inside it
//! ignored; §8.7.4.1 names `Tj` among the operators a shading pattern set as
//! the current colour may paint with. Outline glyphs under a pattern fill
//! already take the gradient; a Type 3 stencil took the graphics state's
//! default black instead — Skia's `ShaderText` fixture in pdfium's corpus
//! draws a `#` that way and we painted it black.
//!
//! The fixture is built in code: a Type 3 font whose one glyph is a `d1`
//! square, shown at 100 pt under a red-to-blue axial pattern, so the left of
//! the square is red and the right blue.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(d: &str) -> Vec<u8> {
    let glyph = format!("1000 0 0 0 1000 1000 {d}\n0 0 1000 1000 re f\n");
    let content = "/Pattern cs /P0 scn BT /T3 100 Tf 0 0 Td (a) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Font << /T3 5 0 R >> /Pattern << /P0 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
         /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /square 6 0 R >> \
         /Encoding << /Type /Encoding /Differences [97 /square] >> \
         /FirstChar 97 /LastChar 97 /Widths [1000] /Resources << >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{glyph}\nendstream", glyph.len()),
        "<< /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceRGB \
         /Coords [0 0 100 0] /Extend [true true] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >> >>"
            .to_string(),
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

fn render(d: &str) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(page(d)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

#[test]
fn test_d1_glyph_is_filled_with_the_pattern() {
    let img = render("d1");
    let left = img.get_pixel(10, 50);
    let right = img.get_pixel(90, 50);
    assert!(
        left[0] > 200 && left[2] < 60,
        "the left of the stencil is the pattern's red: {left:?}"
    );
    assert!(right[2] > 200 && right[0] < 60, "the right is the pattern's blue: {right:?}");
}

#[test]
fn test_d0_glyph_keeps_its_own_colour() {
    // §9.6.5: a d0 glyph sets its own colours. This one sets none, so it
    // paints in the glyph description's initial black — not the pattern.
    let img = render("d0");
    let mid = img.get_pixel(50, 50);
    assert!(mid.0.iter().all(|&c| c < 40), "a d0 glyph paints its own colour: {mid:?}");
}
