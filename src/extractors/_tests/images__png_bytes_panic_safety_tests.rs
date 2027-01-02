use super::*;

/// A raw RGB buffer longer than width×height×3 (e.g. a 16-bit-per-component
/// image whose samples were not collapsed to 8-bit) must NOT panic the PNG
/// encoder — it must surface a recoverable `Error` that crosses the FFI
/// boundary so Python/other callers can catch it. Regression for the
/// `assertion left == right failed: Invalid buffer length` panic.
#[test]
fn to_png_bytes_rejects_oversized_rgb_buffer_without_panicking() {
    let (w, h) = (4u32, 2u32);
    // Twice the bytes a 4x2 RGB image needs (mimics undownsampled 16-bit).
    let pixels = vec![0u8; (w * h * 3 * 2) as usize];
    let img = PdfImage::new(
        w,
        h,
        ColorSpace::DeviceRGB,
        8,
        ImageData::Raw {
            pixels,
            format: PixelFormat::RGB,
        },
    );
    let result = img.to_png_bytes();
    assert!(
        result.is_err(),
        "oversized RGB buffer must yield a recoverable Err, not a panic"
    );
}

/// A correctly sized 8-bit RGB buffer (the shape produced after 16-bit
/// samples are downsampled at parse time) encodes to a valid PNG.
#[test]
fn to_png_bytes_encodes_correctly_sized_rgb() {
    let (w, h) = (4u32, 2u32);
    let pixels = vec![128u8; (w * h * 3) as usize];
    let img = PdfImage::new(
        w,
        h,
        ColorSpace::DeviceRGB,
        8,
        ImageData::Raw {
            pixels,
            format: PixelFormat::RGB,
        },
    );
    let png = img.to_png_bytes().expect("correctly sized RGB must encode");
    assert!(png.starts_with(&[0x89, b'P', b'N', b'G']), "valid PNG signature");
}

/// The 16→8 reduction rounds `v*255/65535` to nearest and hits the endpoints
/// exactly, rather than flooring via a high-byte drop (WS1.8b). The floor
/// form `v >> 8` would map 0xFF80 → 0xFF (255) here too, but biases the
/// mid-range and interior values downward; these anchors pin the rounding.
#[test]
fn reduce_16_to_8_rounds_to_nearest() {
    assert_eq!(reduce_16_to_8(0x00, 0x00), 0, "black stays black");
    assert_eq!(reduce_16_to_8(0xFF, 0xFF), 255, "white stays white");
    // 0x0080 = 128: 128*255/65535 = 0.498 → rounds to 0; high-byte drop also 0.
    assert_eq!(reduce_16_to_8(0x00, 0x80), 0);
    // 0x0100 = 256: 256*255/65535 = 0.996 → rounds to 1 (floor >> 8 = 1 too).
    assert_eq!(reduce_16_to_8(0x01, 0x00), 1);
    // 0x8080 = 32896: 32896*255/65535 = 127.998 → 128; floor >>8 = 0x80 = 128.
    assert_eq!(reduce_16_to_8(0x80, 0x80), 128);
    // 0xFF7F = 65407: 65407*255/65535 = 254.5 → rounds up to 255; >>8 = 255.
    assert_eq!(reduce_16_to_8(0xFF, 0x7F), 255);
    // Monotonic and full-range: every high-byte value round-trips near itself.
    for hi in 0u8..=255 {
        let out = reduce_16_to_8(hi, hi);
        assert!(
            out >= hi.saturating_sub(1) && out <= hi.saturating_add(1),
            "reduction stays within 1 LSB of the high byte for hi={hi}"
        );
    }
}

/// JPEG data has a size of its own (§7.4.8), and is brought to the one the dictionary states.
#[test]
fn test_a_jpeg_of_another_size_than_stated_is_written_in_the_stated_one() {
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
        .encode(&[128; 8 * 4 * 3], 8, 4, image::ExtendedColorType::Rgb8)
        .expect("jpeg");
    let image = PdfImage::new(5, 9, ColorSpace::DeviceRGB, 8, ImageData::Jpeg(jpeg));
    let png = image.to_png_bytes().expect("png");
    let written = image::load_from_memory(&png).expect("a PNG").to_rgb8();
    assert_eq!(written.dimensions(), (5, 9));
}

/// A JPEG image is encoded in the size its data is decoded to, also when it is stated to
/// have none.
#[test]
fn test_a_jpeg_stated_to_have_no_size_is_an_error_or_a_whole_picture() {
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
        .encode(&[128; 8 * 4 * 3], 8, 4, image::ExtendedColorType::Rgb8)
        .expect("jpeg");
    for (width, height) in [(0, 4), (8, 0), (0, 0)] {
        let data = ImageData::Jpeg(jpeg.clone());
        let image = PdfImage::new(width, height, ColorSpace::DeviceRGB, 8, data);
        let png = image.to_png_bytes().expect("png");
        let written = image::load_from_memory(&png).expect("a PNG").to_rgb8();
        assert_eq!(written.dimensions(), (8, 4), "{width} x {height}");
    }
}
