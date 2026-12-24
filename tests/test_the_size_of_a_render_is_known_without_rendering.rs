//! `RenderOptions::max_output_pixels` makes an image smaller instead of
//! refusing it. The size and scale it comes out at can be asked for.
#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::{
    render_output_size, render_output_size_fit, render_page, render_page_fit, OutputSize,
    RenderOptions,
};
use pdf_oxide::PdfDocument;

/// A document of one page with `entries` in its dictionary.
fn page(entries: &str) -> PdfDocument {
    let page = format!("<< /Type /Page /Parent 2 0 R {entries} >>");
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.into_bytes()),
    ]);
    PdfDocument::from_bytes(pdf).unwrap()
}

fn options(dpi: u32, max_output_pixels: u64) -> RenderOptions {
    let mut options = RenderOptions::with_dpi(dpi).as_raw();
    options.max_output_pixels = max_output_pixels;
    options
}

fn assert_size(size: OutputSize, width: u32, height: u32, scale: f32) {
    assert_eq!((size.width, size.height), (width, height));
    assert!((size.scale - scale).abs() < 0.001, "scale {}, expected {scale}", size.scale);
}

#[test]
fn test_a_page_within_the_budget_has_the_scale_of_its_resolution() {
    let doc = page("/MediaBox [0 0 200 100]");
    let size = render_output_size(&doc, 0, &options(144, 1_000_000)).unwrap();
    assert_size(size, 400, 200, 2.0);
}

#[test]
fn test_a_page_over_the_budget_reports_the_scale_it_was_reduced_to() {
    let doc = page("/MediaBox [0 0 2000 2000]");
    let default = RenderOptions::with_dpi(150);
    assert_size(render_output_size(&doc, 0, &default).unwrap(), 4000, 4000, 2.0);
    let unlimited = render_output_size(&doc, 0, &options(150, u64::MAX)).unwrap();
    assert_size(unlimited, 4167, 4167, 150.0 / 72.0);
}

#[test]
fn test_the_scale_includes_the_pages_user_unit() {
    let doc = page("/MediaBox [0 0 100 50] /UserUnit 2");
    assert_size(render_output_size(&doc, 0, &options(72, 1_000_000)).unwrap(), 200, 100, 2.0);
}

#[test]
fn test_the_size_told_is_the_size_rendered() {
    let doc = page("/MediaBox [0 0 311 173] /Rotate 90");
    for limit in [1_000, 20_000, 1_000_000] {
        let options = options(100, limit);
        let told = render_output_size(&doc, 0, &options).unwrap();
        let image = render_page(&doc, 0, &options).unwrap();
        assert_eq!((told.width, told.height), (image.width, image.height), "limit {limit}");

        let told = render_output_size_fit(&doc, 0, 300, 200, &options).unwrap();
        let image = render_page_fit(&doc, 0, 300, 200, &options).unwrap();
        assert_eq!((told.width, told.height), (image.width, image.height), "fit, limit {limit}");
    }
}
