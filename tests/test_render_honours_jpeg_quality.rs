//! A page rendered to JPEG is encoded at the quality asked for.
//!
//! `RenderOptions::as_jpeg(quality)` set `jpeg_quality`, but whole-page
//! renders encoded with the JPEG codec's default and never read it; only
//! region renders honoured it. `--quality 10` and `--quality 95` gave the same
//! bytes.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

#[test]
fn test_lower_quality_gives_a_smaller_jpeg() {
    let doc = PdfDocument::open("tests/fixtures/simple.pdf").unwrap();
    let low = render_page(&doc, 0, &RenderOptions::with_dpi(96).as_jpeg(10)).unwrap();
    let high = render_page(&doc, 0, &RenderOptions::with_dpi(96).as_jpeg(95)).unwrap();
    assert!(
        low.data.len() < high.data.len(),
        "quality 10 is {} bytes, quality 95 is {}",
        low.data.len(),
        high.data.len()
    );
}
