//! `/SA true` (ISO 32000-1 Table 58, §10.6.5) adjusts a stroke wherever the stroke
//! is rasterised, not only in the composite's visible paint:
//!
//! * a separation plate draws the same stroke, so a plate that disagrees with the
//!   composite on a line's thickness misregisters with it;
//! * a fill-and-stroke under transparency (§11.7.4.4) clips the fill away from
//!   the stroke's own coverage, so the clip must be the adjusted stroke, or a
//!   sliver of fill shows through beside it.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, render_separation, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream(content: &str) -> Vec<u8> {
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

fn page(content: &str, resources: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << {resources} >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream(content)),
    ])
}

/// A 1.4 pt horizontal black line at y = 50.3 under `/SA true`: one pixel thick.
#[test]
fn test_a_separation_plate_draws_an_adjusted_stroke_one_pixel_thick() {
    let doc = PdfDocument::from_bytes(page(
        "/On gs 1.4 w 0 0 0 1 K 10 50.3 m 90 50.3 l S",
        "/ExtGState << /On << /SA true >> >>",
    ))
    .unwrap();
    let plate = render_separation(&doc, 0, "Black", 72).unwrap();
    let w = plate.width as usize;
    let ink: f32 = (40..60)
        .map(|row| f32::from(plate.data[row * w + 50]) / 255.0)
        .sum();
    assert!((ink - 1.0).abs() < 0.08, "the plate's line is {ink} pixels thick, want 1.0");
}

/// A half-transparent red square filled and stroked in half-transparent blue, 1.4
/// pt wide under `/SA true`, its left edge on x = 40. The adjusted stroke is the
/// one pixel column 40; the fill is knocked out of exactly that column, so the
/// pixel shows the stroke over the white page and no red.
#[test]
fn test_the_fill_is_knocked_out_of_the_adjusted_stroke_not_the_unadjusted_one() {
    let doc = PdfDocument::from_bytes(page(
        "/On gs 1.4 w 1 0 0 rg 0 0 1 RG 40 20 40 40 re B",
        "/ExtGState << /On << /SA true /ca 0.5 /CA 0.5 >> >>",
    ))
    .unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    let (x, y) = (40usize, 100 - 40); // column 40, mid-height of the left edge
    let px = &img.data[(y * img.width as usize + x) * 4..][..3];
    // Stroke alone over white at half alpha: (127, 127, 255). Any fill leaking
    // beside it lowers green.
    assert!(px[1] >= 120, "the stroke pixel is {px:?}: fill shows through the knockout");
}

/// A dashed horizontal 1.4 pt line at y = 50.3 under `/SA true` is as thick as an
/// undashed one -- one pixel -- inside a dash: the adjustment applies to the line, and
/// the dash only chooses which stretches of it are drawn (§10.6.5 does not exempt a
/// dashed line). Column 50 lies inside the first dash (x 40 to 60).
#[test]
fn test_a_dashed_axis_aligned_line_is_adjusted_like_an_undashed_one() {
    let doc = PdfDocument::from_bytes(page(
        "/On gs 1.4 w [20 10] 0 d 0 G 40 50.3 m 140 50.3 l S",
        "/ExtGState << /On << /SA true >> >>",
    ))
    .unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    let w = img.width as usize;
    let ink: f32 = (44..56)
        .map(|row| f32::from(255 - img.data[(row * w + 50) * 4]) / 255.0)
        .sum();
    assert!((ink - 1.0).abs() < 0.08, "the dashed line is {ink} pixels thick, want 1.0");
    // The gap between dashes is still a gap (x 60 to 70).
    let gap: f32 = (44..56)
        .map(|row| f32::from(255 - img.data[(row * w + 65) * 4]) / 255.0)
        .sum();
    assert!(gap < 0.05, "the gap between dashes holds ink: {gap}");
}
