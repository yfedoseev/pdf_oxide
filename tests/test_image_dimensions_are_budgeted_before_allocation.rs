//! An image's declared dimensions cannot size an unbounded buffer.
//!
//! `/Width` and `/Height` are two integers in a dictionary (ISO 32000-1:2008
//! Table 89). Several decode paths multiplied them together and allocated the
//! product before a single sample was read, so a few hundred bytes of file
//! could ask for tens of gigabytes. An allocation that size does not return an
//! error in Rust: the allocator aborts the process.
//!
//! The spec sets no ceiling on either value; Annex C (`docs/spec/pdf.md`) leaves
//! implementation limits to the implementation. The crate already had one,
//! 256 MiB, written out twice as a local constant (the sub-byte unpacker and the
//! Indexed expander). Each path below now asks the same shared budget before it
//! allocates, and refuses loudly when the product is over it.
//!
//! The dimensions used here are chosen so the product is far past any machine's
//! memory (300,000 × 300,000 is 9 × 10^10 samples). Before the budget, each
//! test aborted the test process; after it, each returns an error.

use pdf_oxide::decoders::CcittParams;
use pdf_oxide::extractors::{ColorSpace, ImageData, PdfImage, PixelFormat};

/// Far past any real image and any machine: 9 × 10^10 samples.
const HUGE: u32 = 300_000;

/// A tiny but valid baseline JPEG, `w` × `h` grey.
fn tiny_jpeg(w: u32, h: u32) -> Vec<u8> {
    let img = image::GrayImage::from_pixel(w, h, image::Luma([128]));
    let mut out = Vec::new();
    image::DynamicImage::ImageLuma8(img)
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Jpeg)
        .expect("encode fixture JPEG");
    out
}

/// Packed 1-bit DeviceGray samples were unpacked into a buffer of
/// `/Width` × `/Height` bytes whatever the data held. This is the path the
/// 256 MiB refusal in the sub-byte unpacker falls back to, so the refusal and
/// its fallback must share one cap.
#[test]
fn test_packed_one_bit_gray_is_not_unpacked_past_the_budget() {
    let img = PdfImage::new(
        HUGE,
        HUGE,
        ColorSpace::DeviceGray,
        1,
        ImageData::Raw {
            pixels: vec![0xAA; 64],
            format: PixelFormat::Grayscale,
        },
    );
    let err = img
        .to_dynamic_image()
        .expect_err("a 9e10-sample unpack must be refused, not attempted");
    assert!(
        err.to_string().contains("300000"),
        "the refusal must name the declared size: {err}"
    );
}

/// A CCITT image with no `/Rows` decodes to as many rows as the data holds,
/// but the grey conversion reserved `/Width` × `/Height` bytes up front.
#[test]
fn test_ccitt_grey_conversion_is_not_sized_by_the_dictionary_alone() {
    let params = CcittParams {
        k: -1,
        columns: 64,
        rows: None,
        ..CcittParams::default()
    };
    let img = PdfImage::with_ccitt_params(
        HUGE,
        HUGE,
        ColorSpace::DeviceGray,
        1,
        ImageData::Raw {
            pixels: vec![0x00; 8],
            format: PixelFormat::Grayscale,
        },
        params,
    );
    assert!(
        img.to_dynamic_image().is_err(),
        "a 9e10-sample grey buffer must be refused, not reserved"
    );
}

/// A codestream smaller than its dictionary is padded out to the dictionary's
/// sample grid (§8.9.5). The padding canvas is `/Width` × `/Height` RGBA — four
/// bytes a sample — taken from the dictionary, not from the codestream.
#[test]
fn test_padding_to_the_sample_grid_is_budgeted() {
    let img =
        PdfImage::new(HUGE, HUGE, ColorSpace::DeviceGray, 8, ImageData::Jpeg(tiny_jpeg(8, 8)));
    assert!(
        img.to_dynamic_image().is_err(),
        "a 3.6e11-byte padding canvas must be refused, not allocated"
    );
}

/// The PNG writer multiplied `width * height` in `u32`, which overflows at
/// 65,536 × 65,536: a panic in a debug build, a wrong length compared in a
/// release one.
#[test]
fn test_png_encoding_does_not_overflow_the_sample_count() {
    let img = PdfImage::new(
        70_000,
        70_000,
        ColorSpace::DeviceGray,
        8,
        ImageData::Raw {
            pixels: vec![0x80; 16],
            format: PixelFormat::Grayscale,
        },
    );
    assert!(
        img.to_png_bytes().is_err(),
        "16 samples cannot be a 70,000 x 70,000 image; the mismatch must be an error"
    );
}

/// **The control.** An ordinary image on every path above still decodes: the
/// budget refuses the impossible, not the large.
#[test]
fn test_an_ordinary_image_is_not_refused() {
    let gray = PdfImage::new(
        16,
        16,
        ColorSpace::DeviceGray,
        1,
        ImageData::Raw {
            pixels: vec![0xAA; 32],
            format: PixelFormat::Grayscale,
        },
    );
    assert!(gray.to_dynamic_image().is_ok());

    let jpeg = PdfImage::new(16, 16, ColorSpace::DeviceGray, 8, ImageData::Jpeg(tiny_jpeg(8, 8)));
    let padded = jpeg
        .to_dynamic_image()
        .expect("padding a small image is fine");
    assert_eq!((padded.width(), padded.height()), (16, 16));

    let raw = PdfImage::new(
        16,
        16,
        ColorSpace::DeviceGray,
        8,
        ImageData::Raw {
            pixels: vec![0x80; 256],
            format: PixelFormat::Grayscale,
        },
    );
    assert!(raw.to_png_bytes().is_ok());
}
