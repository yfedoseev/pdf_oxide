//! `/SA true` (ISO 32000-1 Table 58, §10.6.5): "the line width and the coordinates
//! of a stroke shall automatically be adjusted as necessary to produce lines of
//! uniform thickness. The thickness shall be as near as possible to the requested
//! line width -- no more than half a pixel different."
//!
//! A 1.4 pt line at 72 dpi is 1.4 pixels thick. Rasterised as it is, its ink
//! covers 1.4 pixels in all but is spread over two or three rows by where the line
//! falls, so lines of one width look different. With adjustment each is one pixel
//! thick (1.4 rounds to 1, within half a pixel of the request), whatever its
//! offset; without it each keeps the 1.4 pixels it asked for.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream(content: &str) -> Vec<u8> {
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// A 200 x 200 pt page. Three horizontal 1.4 pt lines under `/SA true` at y = 170,
/// 150.3 and 130.6, and three under `/SA false` at y = 110, 90.3 and 70.6; and one
/// vertical 1.4 pt line under each, at x = 20.0 and 40.4, from y = 10 to 50.
fn page() -> Vec<u8> {
    let content = "1.4 w 0 G \
        /On gs 40 170 m 190 170 l S 40 150.3 m 190 150.3 l S 40 130.6 m 190 130.6 l S \
        20 10 m 20 50 l S \
        /Off gs 40 110 m 190 110 l S 40 90.3 m 190 90.3 l S 40 70.6 m 190 70.6 l S \
        40.4 10 m 40.4 50 l S";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
              /Resources << /ExtGState << /On << /SA true >> /Off << /SA false >> >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream(content)),
    ])
}

/// The raster of the page: RGBA, row by row, with its width.
fn raster() -> (Vec<u8>, usize) {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    (img.data, img.width as usize)
}

/// How many pixels thick the horizontal line near page height `y` is, from the ink
/// of the column x = 100 over six rows around it.
fn thickness_of_horizontal(r: &(Vec<u8>, usize), y: f32) -> f32 {
    let (data, w) = (&r.0, r.1);
    let row0 = (200.0 - y).floor() as i64 - 3;
    (row0..row0 + 7)
        .map(|row| f32::from(255 - data[(row as usize * w + 100) * 4]) / 255.0)
        .sum()
}

/// The same for a vertical line near page x, from the ink of the row at page y = 30.
fn thickness_of_vertical(r: &(Vec<u8>, usize), x: f32) -> f32 {
    let (data, w) = (&r.0, r.1);
    let row = 200 - 30;
    let col0 = x.floor() as i64 - 3;
    (col0..col0 + 7)
        .map(|col| f32::from(255 - data[(row * w + col as usize) * 4]) / 255.0)
        .sum()
}

#[test]
fn test_lines_under_stroke_adjustment_are_all_one_pixel_thick() {
    let r = raster();
    for y in [170.0, 150.3, 130.6] {
        let t = thickness_of_horizontal(&r, y);
        assert!((t - 1.0).abs() < 0.08, "the line at y = {y} is {t} pixels thick, want 1.0");
    }
    let x = 20.0;
    let t = thickness_of_vertical(&r, x);
    assert!((t - 1.0).abs() < 0.08, "the line at x = {x} is {t} pixels thick, want 1.0");
}

#[test]
fn test_the_same_lines_without_stroke_adjustment_vary_with_where_they_fall() {
    // Guard: unadjusted, a 1.4 pt line is about 1.4 pixels of ink, and how much
    // exactly depends on where it falls on the pixel grid; that unevenness is what
    // adjustment removes.
    let r = raster();
    let thicknesses: Vec<f32> = [110.0, 90.3, 70.6]
        .iter()
        .map(|&y| thickness_of_horizontal(&r, y))
        .collect();
    for t in &thicknesses {
        assert!((1.1..=1.7).contains(t), "an unadjusted 1.4 pt line is {t} pixels thick");
    }
    let (lo, hi) = thicknesses
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &t| (lo.min(t), hi.max(t)));
    assert!(hi - lo > 0.1, "unadjusted lines differ with their offset: {thicknesses:?}");
    let v = thickness_of_vertical(&r, 40.4);
    assert!((1.1..=1.7).contains(&v), "the unadjusted vertical line is {v} pixels thick");
}
