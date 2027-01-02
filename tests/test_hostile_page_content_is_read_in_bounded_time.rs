//! Content made to cost far more than its size: the work on a page grows with
//! what the page has, not with its square, and what the renderer cannot carry is
//! left out instead of failing in it (ISO 32000-1:2008 Annex C).

mod common;

use std::sync::mpsc;
use std::time::Duration;

use common::one_page;
use pdf_oxide::PdfDocument;

/// What `work` gives, unless it takes too long.
fn in_time<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, result) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = done.send(work());
    });
    result
        .recv_timeout(Duration::from_secs(60))
        .expect("finished in time")
}

/// Tens of thousands of copies of one tiny label, side by side: each is compared
/// with the ones that could be the same label drawn twice, not with all.
#[test]
fn test_very_many_tiny_labels_are_kept_apart() {
    const SIDE: usize = 180;
    // 0.05 pt from one label to the next, which is 0.011 pt wide.
    let row = format!("[{}] TJ 0 0.05 Td ", "(ab) -3888 ".repeat(SIDE));
    let content = format!("BT /F1 0.01 Tf 96 96 Td {}ET", row.repeat(SIDE));
    let spans = in_time(move || {
        let document = PdfDocument::from_bytes(one_page(&content)).expect("open");
        document.extract_spans(0).expect("spans")
    });
    let letters: usize = spans
        .iter()
        .map(|span| span.text.chars().filter(|c| !c.is_whitespace()).count())
        .sum();
    assert_eq!(letters, 2 * SIDE * SIDE);
}

/// A label stroked and then filled is one label, wherever it stands in the grid
/// the labels are looked up in and however large it is.
#[test]
fn test_a_label_drawn_twice_is_read_once_at_every_size() {
    for size in [0.5, 7.0, 12.0, 90.0] {
        for step in 0..8 {
            let x = 20.0 + size * 0.37 * step as f32;
            let content = format!(
                "BT /F1 {size} Tf 1 Tr 1 0 0 1 {x} 300 Tm (Label) Tj \
                 0 Tr 1 0 0 1 {} 300 Tm (Label) Tj ET",
                x + size * 0.05
            );
            let document = PdfDocument::from_bytes(one_page(&content)).expect("open");
            assert_eq!(document.extract_text(0).expect("text"), "Label", "{size} at {x}");
        }
    }
}

/// The data of a `/DCTDecode` image is a JPEG: other data is refused, not decoded
/// as what it seems to be (ISO 32000-1:2008, 7.4.8).
#[test]
fn test_data_of_another_format_is_no_jpeg() {
    use pdf_oxide::extractors::images::{ColorSpace, ImageData, PdfImage};
    let decoded = |format| {
        let mut data = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(4, 4, image::Rgb([128, 128, 128]))
            .write_to(&mut data, format)
            .expect("encode");
        let data = ImageData::Jpeg(data.into_inner());
        PdfImage::new(4, 4, ColorSpace::DeviceRGB, 8, data)
            .to_dynamic_image()
            .map(|image| (image.width(), image.height()))
            .map_err(|error| error.to_string())
    };
    assert_eq!(decoded(image::ImageFormat::Jpeg), Ok((4, 4)));
    for (format, first_bytes) in [
        (image::ImageFormat::Png, "8950"),
        (image::ImageFormat::Tiff, "4949"),
    ] {
        let refused = format!(
            "Stream decoding error: Failed to decode JPEG: Format error decoding Jpeg: \
             Error parsing image. Illegal start bytes:{first_bytes}"
        );
        assert_eq!(decoded(format), Err(refused), "{format:?}");
    }
}

/// A matrix whose large terms cancel puts a corner elsewhere in the numbers the
/// rasterizer has than in exact ones: such a path is not handed to it.
#[cfg(feature = "rendering")]
#[test]
fn test_a_path_whose_place_is_lost_in_rounding_is_left_out() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let corners = "395000000 -368666660 m 395000030 -368666660 l \
                   395000030 -368666720 l 395000000 -368666720 l";
    for paint in ["f", "S", "W n 0 0 200 150 re f"] {
        let content = format!(
            "1 0 0 rg q 1 4200000 0 4500000 -395000000 20500000 cm {corners} {paint} Q \
             0 0 1 rg 0 0 10 10 re f"
        );
        for dpi in [72, 96, 150, 300] {
            let document = PdfDocument::from_bytes(one_page(&content)).expect("open");
            render_page(&document, 0, &RenderOptions::with_dpi(dpi)).expect("render");
        }
    }
}
