//! An image drawn turned or sheared, at fewer device pixels than it has
//! samples, is averaged down to the pixels it covers before it is painted.
//!
//! An upright image drawn smaller than its samples was resampled to its
//! device size by area-averaging before the blit; one drawn a quarter turn
//! round, sheared or mirrored went to the rasteriser at full size, which
//! samples it once per device pixel. Fine detail then aliases: alternate
//! columns of black and white read as whole black or whole white pixels
//! instead of grey. ISO 32000-1 §8.9.5 maps every image to the unit square,
//! so the device extent is known before the blit.

#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use std::io::Write;

fn deflate(data: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// A 72 x 72 pt page drawing a `side` x `side` grey image of alternate
/// black and white columns under `cm`.
fn page(side: u32, cm: &str) -> Vec<u8> {
    let samples: Vec<u8> = (0..side * side)
        .map(|i| if (i % side).is_multiple_of(2) { 0 } else { 255 })
        .collect();
    let content = format!("q {cm} cm /Im0 Do Q");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] \
              /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            stream_body(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {side} /Height {side} \
                     /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
                ),
                &deflate(&samples),
            ),
        ),
    ])
}

/// The grey levels of the rendered page's central 40 x 40 pixels at 72 dpi.
fn centre_levels(pdf: Vec<u8>) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72)).unwrap();
    let rgba = image::load_from_memory(&img.data).unwrap().to_luma8();
    let mut out = Vec::new();
    for y in 16..56 {
        for x in 16..56 {
            out.push(rgba.get_pixel(x, y)[0]);
        }
    }
    out
}

/// How many of `levels` are near-black or near-white: an alias of the
/// columns. An average of three columns is a third or two thirds grey.
fn aliased(levels: &[u8]) -> usize {
    levels.iter().filter(|&&v| !(40..=215).contains(&v)).count()
}

#[test]
fn test_a_quarter_turned_image_is_averaged_not_point_sampled() {
    // 216 samples across 72 device pixels: three columns per pixel.
    let turned = centre_levels(page(216, "0 72 -72 0 72 0"));
    assert_eq!(aliased(&turned), 0, "{:?}", &turned[..40]);
}

#[test]
fn test_a_sheared_image_is_averaged_not_point_sampled() {
    let sheared = centre_levels(page(216, "72 0 8 72 -4 0"));
    assert_eq!(aliased(&sheared), 0, "{:?}", &sheared[..40]);
}

#[test]
fn test_an_upright_image_is_averaged_as_before() {
    let upright = centre_levels(page(216, "72 0 0 72 0 0"));
    assert_eq!(aliased(&upright), 0, "{:?}", &upright[..40]);
}

#[test]
fn test_a_turned_image_at_or_below_its_footprint_is_painted_as_before() {
    // 36 samples over 72 pixels: each column covers two pixels, nothing is
    // averaged away and the columns stay black and white.
    let enlarged = centre_levels(page(36, "0 72 -72 0 72 0"));
    assert!(aliased(&enlarged) > enlarged.len() / 2, "{:?}", &enlarged[..40]);
}
