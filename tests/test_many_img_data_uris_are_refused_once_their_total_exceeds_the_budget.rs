//! A document whose `<img>` data URIs decode to more pixels in total than a
//! conversion accepts fails loudly, though every image is small enough alone.
//!
//! The decoder caps one image; nothing capped the sum, so a page of a few
//! dozen large images each under the cap decoded them all in turn. The sizes
//! come from the image headers, so the refusal costs no decoding.

use pdf_oxide::api::Pdf;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// A grey PNG of `side` x `side` pixels: a few hundred bytes, however large.
fn png(side: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let img = image::GrayImage::from_pixel(side, side, image::Luma([200]));
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode");
    out
}

fn page_with_images(png: &[u8], count: usize) -> String {
    use base64::Engine as _;
    let uri = base64::engine::general_purpose::STANDARD.encode(png);
    let tag = format!("<img src=\"data:image/png;base64,{uri}\" width=\"10\" height=\"10\">");
    format!("<p>{}</p>", tag.repeat(count))
}

#[test]
fn test_images_within_the_total_budget_convert() {
    // 4 x (2048 x 2048) = 16.7 million pixels, far inside the budget.
    let html = page_with_images(&png(2048), 4);
    Pdf::from_html_css(&html, "", DEJAVU.to_vec()).expect("a few images convert");
}

#[test]
fn test_many_images_each_under_the_cap_are_refused_in_total() {
    // 20 x (4096 x 4096) = 335 million pixels: over the 2^28 budget, while
    // each image alone is 16.7 million pixels.
    let html = page_with_images(&png(4096), 20);
    let err = Pdf::from_html_css(&html, "", DEJAVU.to_vec())
        .err()
        .expect("the total is over the budget");
    let message = err.to_string();
    assert!(
        message.contains("more than the") && message.contains("pixels"),
        "message: {message}"
    );
}
