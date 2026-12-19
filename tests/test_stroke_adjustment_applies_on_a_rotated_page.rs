//! `/SA true` (ISO 32000-1 Table 58, §10.6.5) adjusts an axis-aligned stroke to a
//! uniform thickness whatever the page's `/Rotate`: under a quarter turn
//! (§8.3.2.3, Table 30) a horizontal line in user space is a vertical one in
//! device space, still axis-aligned, and is adjusted the same way.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200 x 200 pt page turned by `rotate`, with three horizontal 1.4 pt lines under
/// `/SA true` at y = 170, 150.3 and 130.6 (x 40..190).
fn page(rotate: i32) -> Vec<u8> {
    let content = "1.4 w 0 G /On gs 40 170 m 190 170 l S 40 150.3 m 190 150.3 l S \
                   40 130.6 m 190 130.6 l S";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Rotate {rotate} \
                 /Contents 4 0 R /Resources << /ExtGState << /On << /SA true >> >> >> >>"
            )
            .into_bytes(),
        ),
        (
            4,
            0,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        ),
    ])
}

/// The ink, in pixels, across the line that user y = `y` becomes under a
/// clockwise quarter turn: the device column x = y, read along device row 100.
fn thickness_turned(data: &[u8], w: usize, y: f32) -> f32 {
    let col0 = y.floor() as usize - 3;
    (col0..col0 + 7)
        .map(|col| f32::from(255 - data[(100 * w + col) * 4]) / 255.0)
        .sum()
}

#[test]
fn test_lines_under_stroke_adjustment_on_a_quarter_turned_page_are_one_pixel_thick() {
    let doc = PdfDocument::from_bytes(page(90)).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    for y in [170.0, 150.3, 130.6] {
        let t = thickness_turned(&img.data, img.width as usize, y);
        assert!((t - 1.0).abs() < 0.08, "the line at user y = {y} is {t} pixels thick, want 1.0");
    }
}
