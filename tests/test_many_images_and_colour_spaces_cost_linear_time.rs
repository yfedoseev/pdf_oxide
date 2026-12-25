//! A page that paints many images and lists as many colour spaces in its
//! resources, as some drawing programs export thin lines, costs time and
//! memory in proportion to its size.
//!
//! Each image is painted once. Keeping a copy of the page's colour spaces for
//! each one took 10 GB for 4,000 images; copying them is also what the time
//! went into, which is what this measures.
#![cfg(feature = "rendering")]

mod common;

use common::cost::{assert_linear, thread_cpu};
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use std::fmt::Write as _;
use std::time::Duration;

fn page_of_images(count: u32) -> Vec<u8> {
    let (mut spaces, mut images, mut content) = (String::new(), String::new(), String::new());
    let mut objects = Vec::new();
    for i in 0..count {
        let (space, image) = (5 + 2 * i, 6 + 2 * i);
        write!(spaces, "/C{i} {space} 0 R ").unwrap();
        write!(images, "/I{i} {image} 0 R ").unwrap();
        writeln!(content, "q 3 0 0 3 {} {} cm /I{i} Do Q", i % 190 * 3, i / 190 * 3).unwrap();
        let palette = "336699".repeat(16);
        objects.push((space, 0, format!("[/Indexed /DeviceRGB 15 <{palette}>]").into_bytes()));
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 4 /BitsPerComponent 8 \
             /ColorSpace {space} 0 R"
        );
        objects.push((image, 0, stream_body(&entries, &[0, 5, 15, 10])));
    }
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 4 0 R \
         /Resources << /ColorSpace << {spaces} >> /XObject << {images} >> >> >>"
    );
    objects.push((1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()));
    objects.push((2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()));
    objects.push((3, 0, page.into_bytes()));
    objects.push((4, 0, stream_body("", content.as_bytes())));
    build_pdf_from_objects(&objects)
}

fn render_cost(pdf: &[u8]) -> Duration {
    let document = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
    let start = thread_cpu();
    render_page(&document, 0, &RenderOptions::with_dpi(36)).unwrap();
    thread_cpu() - start
}

#[test]
fn test_images_do_not_each_copy_the_colour_spaces_of_the_page() {
    let (small, large) = (page_of_images(100), page_of_images(1_600));
    assert_linear(16, || render_cost(&small), || render_cost(&large));
}
