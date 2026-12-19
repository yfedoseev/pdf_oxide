//! A page whose own `/Group` says `/K true` is a knockout group (ISO 32000-1
//! §11.6.6: of a page group, only `/I` is read differently from a transparency
//! group XObject; `/K` means the same): two overlapping half-transparent squares
//! show the later one alone in the overlap, and without `/K` they accumulate.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// The red channel of the pixel at column `x`, row `y` of a 100 x 100 pt page
/// rendered at 72 dpi.
fn red_at(pdf: Vec<u8>, x: u32, y: u32) -> u8 {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    img.data[((y * img.width + x) * 4) as usize]
}

/// A page whose own group has `group` as its extra entries, showing two
/// overlapping black squares at alpha 0.5: the first at (10..60), the second at
/// (40..90), the overlap being x 40..60.
fn group_page(group: &str) -> Vec<u8> {
    let content = "/GS gs 0 g 10 10 50 50 re f 40 40 50 50 re f";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Group << /S /Transparency /CS /DeviceRGB {group} >> \
                 /Resources << /ExtGState << /GS << /ca 0.5 >> >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", content)),
    ])
}

#[test]
fn test_a_page_group_with_k_true_shows_the_later_square_alone_in_the_overlap() {
    // Overlap x 40..60, y 40..60 (page y up): pixel (50, 50) from the top is
    // inside both squares.
    let knocked_out = red_at(group_page("/K true"), 50, 50);
    let accumulated = red_at(group_page(""), 50, 50);
    assert!(
        (120..=135).contains(&knocked_out) && (55..=72).contains(&accumulated),
        "/K true {knocked_out} (want the later square alone, ~128); without {accumulated} (want both, ~64)"
    );
}
