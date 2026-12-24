//! `/XStep` and `/YStep` may be much smaller than a tiling pattern's cell
//! (§8.7.3.1), so that every pixel is painted by thousands of tiles.
#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page of 400 x 400 points filled with a pattern whose cell of `cell`
/// points is laid every `step` points, and is red.
fn rendered(cell: u32, step: f32) -> (Vec<u8>, Vec<String>) {
    let stream = |dict: String, data: String| {
        format!("<< {dict} /Length {} >>\nstream\n{data}\nendstream", data.len()).into_bytes()
    };
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] /Contents 4 0 R \
          /Resources << /Pattern << /P 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream(String::new(), "/Pattern cs /P scn 0 0 400 400 re f".into())),
        (
            5,
            0,
            stream(
                format!(
                    "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 {cell} {cell}] \
                 /XStep {step} /YStep {step} /Resources << >>"
                ),
                format!("1 0 0 rg 0 0 {cell} {cell} re f"),
            ),
        ),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let image = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let warnings = doc.take_structured_warnings();
    (image.data, warnings.into_iter().map(|w| w.message).collect())
}

#[test]
fn test_tiles_that_overlap_without_end_are_replaced_by_their_average_colour() {
    let (pixels, warnings) = rendered(390, 1.0);
    let middle = &pixels[4 * (200 * 400 + 200)..][..4];
    assert_eq!(middle, [255, 0, 0, 255]);
    // The tiles that reach the page start 390 points before it, 400 after its
    // start, and at each point between: 791 each way.
    let told = "tiling pattern 'P': its 625681 tiles take the render past 4294967296 painted \
                pixels; the shape is filled with the pattern's average colour";
    assert_eq!(warnings, [told]);
}

#[test]
fn test_tiles_that_overlap_a_little_are_painted() {
    let (pixels, warnings) = rendered(40, 20.0);
    assert_eq!(&pixels[4 * (200 * 400 + 200)..][..4], [255, 0, 0, 255]);
    assert!(warnings.is_empty(), "{warnings:?}");
}
