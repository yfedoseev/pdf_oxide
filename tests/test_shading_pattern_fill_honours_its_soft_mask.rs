//! A shading-pattern fill must be modulated by the soft mask in force.
//!
//! ISO 32000-1:2008 §11.6.4.3: the current soft mask in the graphics state
//! "shall be used to modify the results of subsequent painting operations". It
//! says *subsequent painting operations*, without exception for how the colour
//! was arrived at, so a fill whose colour comes from a `/PatternType 2` shading
//! pattern is masked exactly like a solid one.
//!
//! The renderer routes a Pattern-space fill to the pattern rasteriser and, on
//! success, took a branch that applied none of the post-paint modulators — soft
//! mask, overprint, CMYK compose — all of which live on the other side of that
//! `if`. A shading-pattern fill therefore ignored its mask entirely.
//!
//! Observed on a test file whose whole page is a tiling
//! pattern whose cell sets a radial luminosity mask and then fills with a
//! constant-orange shading: we paint the orange at full strength everywhere and
//! the mask does nothing.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// 200x200 page. A luminosity soft mask that is BLACK over the left half and
/// WHITE over the right, then one rectangle covering the whole page filled with
/// an axial shading pattern, painted with `paint_op` — `f` or `B` (fill then
/// stroke), which take different routes through the renderer and each carry
/// their own pattern-versus-modulator branch. Luminosity 0 is alpha 0, so the
/// left half must stay paper and the right half must be painted.
fn shading_pattern_under_a_half_mask_pdf_with(paint_op: &[u8]) -> Vec<u8> {
    let mut page = b"q /Gs1 gs /Pattern cs /P1 scn 0 0 200 200 re ".to_vec();
    page.extend_from_slice(paint_op);
    page.extend_from_slice(b" Q");
    let page = page.as_slice();
    // Mask group: black left, white right.
    let mask = b"q 0 g 0 0 100 200 re f 1 g 100 0 100 200 re f Q";

    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offs: Vec<usize> = Vec::new();
    let obj = |pdf: &mut Vec<u8>, offs: &mut Vec<usize>, body: &[u8]| {
        offs.push(pdf.len());
        pdf.extend_from_slice(body);
    };
    obj(&mut pdf, &mut offs, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    obj(
        &mut pdf,
        &mut offs,
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
          /Resources << /Pattern << /P1 6 0 R >> /ExtGState << /Gs1 7 0 R >> >> \
          /Contents 4 0 R >>\nendobj\n",
    );
    let mut o4 = format!("4 0 obj\n<< /Length {} >>\nstream\n", page.len()).into_bytes();
    o4.extend_from_slice(page);
    o4.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o4);

    // Axial shading, solid black at both ends so the assertion does not depend
    // on where along the ramp a sample lands.
    obj(
        &mut pdf,
        &mut offs,
        b"5 0 obj\n<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
          /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [0 0 0] /N 1 >> \
          /Extend [true true] >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"6 0 obj\n<< /Type /Pattern /PatternType 2 /Shading 5 0 R >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"7 0 obj\n<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity \
          /G 8 0 R /BC [0] >> >>\nendobj\n",
    );
    let mut o8 = format!(
        "8 0 obj\n<< /Type /XObject /Subtype /Form /FormType 1 /BBox [0 0 200 200] \
         /Resources << >> /Group << /Type /Group /S /Transparency /CS /DeviceGray >> \
         /Length {} >>\nstream\n",
        mask.len()
    )
    .into_bytes();
    o8.extend_from_slice(mask);
    o8.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o8);

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offs.len() + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f\r\n");
    for off in &offs {
        pdf.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offs.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn render_rgb() -> image::RgbImage {
    render_rgb_with(b"f")
}

fn render_rgb_with(paint_op: &[u8]) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(shading_pattern_under_a_half_mask_pdf_with(paint_op))
        .expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    image::load_from_memory(&img.data)
        .expect("decode render")
        .to_rgb8()
}

#[test]
fn test_masked_out_half_is_not_painted() {
    let px = render_rgb();
    let p = px.get_pixel(40, 100);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        r > 200 && g > 200 && b > 200,
        "luminosity 0 is alpha 0, so this half must stay paper, got ({r},{g},{b}) \
         — a painted value means the shading-pattern fill ignored its soft mask"
    );
}

#[test]
fn test_unmasked_half_is_painted() {
    // Guards the fix from over-correcting into "mask everything away".
    let px = render_rgb();
    let p = px.get_pixel(160, 100);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        r < 90 && g < 90 && b < 90,
        "luminosity 1 is alpha 1, so this half must be fully painted, got ({r},{g},{b})"
    );
}

/// `B` (fill, then stroke) takes a different branch from `f`, with its own
/// pattern-versus-modulator test. It had the same defect, written as
/// `if !fill_by_pattern { …snapshot… }`.
#[test]
fn test_fill_and_stroke_pattern_is_also_masked() {
    let px = render_rgb_with(b"B");
    let p = px.get_pixel(40, 100);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        r > 200 && g > 200 && b > 200,
        "the fill+stroke route must mask its pattern too, got ({r},{g},{b})"
    );
}
