//! A black-and-white scan stored with an Indexed colour space is extracted and
//! drawn like the same scan in DeviceGray, also when its samples as RGB would
//! be over the limit for one image.
//!
//! One page, 100 × 100 pt, filled by a 1-bit image just over that limit; its
//! upper half is black.
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use std::io::Write as _;

const WIDTH: usize = 16_000;
const HEIGHT: usize = 5_600;

fn scan(space: &str) -> PdfDocument {
    let half = WIDTH / 8 * HEIGHT / 2;
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(&vec![0x00; half]).unwrap();
    encoder.write_all(&vec![0xFF; half]).unwrap();
    let entries = format!(
        "/Type /XObject /Subtype /Image /Width {WIDTH} /Height {HEIGHT} /BitsPerComponent 1 \
         /ColorSpace {space} /Filter /FlateDecode"
    );
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                /Resources << /XObject << /Scan 5 0 R >> >> >>";
    let objects = [
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.as_bytes().to_vec()),
        (4, 0, stream_body("", b"100 0 0 100 0 0 cm /Scan Do")),
        (5, 0, stream_body(&entries, &encoder.finish().unwrap())),
    ];
    PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap()
}

#[test]
fn test_a_large_indexed_scan_is_extracted_and_drawn_like_a_gray_one() {
    let options = RenderOptions::with_dpi(72).as_raw();
    let gray = render_page(&scan("/DeviceGray"), 0, &options).unwrap();
    let indexed = scan("[/Indexed /DeviceGray 1 <00FF>]");
    let drawn = render_page(&indexed, 0, &options).unwrap();
    assert_eq!(drawn.data[..3], [0, 0, 0], "the black half is on the page");
    assert!(drawn.data == gray.data);
    assert_eq!(indexed.extract_images(0).unwrap().len(), 1);
    assert!(indexed.structured_warnings().is_empty(), "{:?}", indexed.structured_warnings());
}
