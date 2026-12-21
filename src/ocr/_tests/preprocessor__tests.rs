use super::*;
use image::ImageBuffer;

fn create_test_image(width: u32, height: u32) -> DynamicImage {
    let img =
        ImageBuffer::from_fn(width, height, |x, y| Rgb([(x % 256) as u8, (y % 256) as u8, 128u8]));
    DynamicImage::ImageRgb8(img)
}

#[test]
fn test_preprocess_for_detection_max_side() {
    let img = create_test_image(800, 600);
    let strategy = DetResizeStrategy::MaxSide { max_side: 640 };
    let (tensor, ratio) = preprocess_for_detection(&img, &strategy).unwrap();

    // Check shape: [1, 3, H, W]
    assert_eq!(tensor.shape()[0], 1);
    assert_eq!(tensor.shape()[1], 3);

    // Height and width should be padded to multiple of 32
    assert!(tensor.shape()[2] % 32 == 0);
    assert!(tensor.shape()[3] % 32 == 0);

    // Ratio should be < 1 since we're downscaling
    assert!(ratio <= 1.0);
}

#[test]
fn test_preprocess_for_detection_small_image_max_side() {
    let img = create_test_image(100, 100);
    let strategy = DetResizeStrategy::MaxSide { max_side: 640 };
    let (tensor, ratio) = preprocess_for_detection(&img, &strategy).unwrap();

    // Small image should not be scaled up, ratio = 1.0
    assert!((ratio - 1.0).abs() < f32::EPSILON);

    // Should still be padded to multiple of 32
    assert!(tensor.shape()[2] % 32 == 0);
    assert!(tensor.shape()[3] % 32 == 0);
}

#[test]
fn test_preprocess_for_detection_min_side_upscale() {
    let img = create_test_image(30, 20);
    let strategy = DetResizeStrategy::MinSide {
        min_side: 64,
        max_side_limit: 4000,
    };
    let (tensor, ratio) = preprocess_for_detection(&img, &strategy).unwrap();

    // Small image should be scaled UP so min side >= 64
    assert!(ratio > 1.0);
    assert!(tensor.shape()[2] % 32 == 0);
    assert!(tensor.shape()[3] % 32 == 0);
}

/// Automatic OCR's document-scan sizing keeps an image at its own pixel
/// size: a one-line image (900×170) is not enlarged, a full A4 page at
/// 300 dpi (2480×3508) keeps its resolution, and only a side past 4000 px
/// is scaled down to it.
#[test]
fn test_document_scan_sizing_keeps_an_image_at_its_own_size() {
    let strategy = crate::ocr::OcrConfig::document_scan().det_resize_strategy;
    let (tensor, ratio) =
        preprocess_for_detection(&create_test_image(900, 170), &strategy).unwrap();
    assert!((ratio - 1.0).abs() < f32::EPSILON, "a one-line image was scaled by {ratio}");
    assert_eq!(tensor.shape(), &[1, 3, 192, 928]);
    // A line under 64 px tall is enlarged until it is 64 px tall.
    let (_, ratio) = preprocess_for_detection(&create_test_image(900, 40), &strategy).unwrap();
    assert!((ratio - 1.6).abs() < 1e-6, "a 40 px line was scaled by {ratio}");
    let (_, ratio) = preprocess_for_detection(&create_test_image(2480, 3508), &strategy).unwrap();
    assert!((ratio - 1.0).abs() < f32::EPSILON, "an A4 page scan was scaled by {ratio}");
    let (tensor, ratio) =
        preprocess_for_detection(&create_test_image(2480, 5000), &strategy).unwrap();
    assert!((ratio - 0.8).abs() < 1e-6, "a 5000 px side was scaled by {ratio}");
    assert!(tensor.shape()[2] <= 4000 + 31);
}

#[test]
fn test_preprocess_for_detection_min_side_passthrough() {
    let img = create_test_image(2480, 3508);
    let strategy = DetResizeStrategy::MinSide {
        min_side: 64,
        max_side_limit: 4000,
    };
    let (tensor, ratio) = preprocess_for_detection(&img, &strategy).unwrap();

    // Large image should pass through at original resolution (ratio = 1.0)
    assert!((ratio - 1.0).abs() < f32::EPSILON);
    assert!(tensor.shape()[2] % 32 == 0);
    assert!(tensor.shape()[3] % 32 == 0);
    // Should be close to original dimensions (padded to 32)
    assert!(tensor.shape()[2] >= 3508);
    assert!(tensor.shape()[3] >= 2480);
}

#[test]
fn test_preprocess_for_recognition() {
    let img = create_test_image(200, 50);
    let tensor = preprocess_for_recognition(&img, 48).unwrap();

    // Check shape
    assert_eq!(tensor.shape()[0], 1);
    assert_eq!(tensor.shape()[1], 3);
    assert_eq!(tensor.shape()[2], 48); // Target height

    // Width should be padded to multiple of 4
    assert!(tensor.shape()[3].is_multiple_of(4));
}

#[test]
fn test_normalize_values_detection() {
    let img = create_test_image(64, 64);
    let strategy = DetResizeStrategy::MaxSide { max_side: 640 };
    let (tensor, _) = preprocess_for_detection(&img, &strategy).unwrap();

    // Check that values are in reasonable range for ImageNet normalization
    let min_val = tensor.iter().cloned().fold(f32::MAX, f32::min);
    let max_val = tensor.iter().cloned().fold(f32::MIN, f32::max);

    // ImageNet normalization typically produces values in [-3, 3] range
    assert!(min_val >= -5.0);
    assert!(max_val <= 5.0);
}

/// A crop's width is PDF-controlled: a 4000x10 strip scales to 19200 px
/// at height 48, and a 65535x1 one to 3.1 M px (a 1.8 GB tensor).
/// Recognition caps the width the way it fixes the height.
#[test]
fn test_recognition_width_is_capped() {
    let tensor = preprocess_for_recognition(&create_test_image(4000, 10), 48).unwrap();
    assert_eq!(tensor.shape()[2], 48);
    assert!(tensor.shape()[3] <= 3200, "width {}", tensor.shape()[3]);
}

#[test]
fn test_normalize_values_recognition() {
    let img = create_test_image(200, 50);
    let tensor = preprocess_for_recognition(&img, 48).unwrap();

    // Check that values are in [-1, 1] range (symmetric normalization)
    for val in tensor.iter() {
        assert!(*val >= -1.0 && *val <= 1.0, "Value {} out of range", val);
    }
}

#[test]
fn test_crop_text_region() {
    let img = create_test_image(100, 100);
    let polygon = [[10.0, 10.0], [50.0, 10.0], [50.0, 30.0], [10.0, 30.0]];

    let crop = crop_text_region(&img, &polygon).unwrap();
    let (w, h) = crop.dimensions();

    assert_eq!(w, 40); // 50 - 10
    assert_eq!(h, 20); // 30 - 10
}

#[test]
fn test_crop_text_region_clamped() {
    let img = create_test_image(100, 100);
    // Polygon extends beyond image bounds
    let polygon = [
        [-10.0, -10.0],
        [150.0, -10.0],
        [150.0, 150.0],
        [-10.0, 150.0],
    ];

    let crop = crop_text_region(&img, &polygon).unwrap();
    let (w, h) = crop.dimensions();

    // Should be clamped to image size
    assert!(w <= 100);
    assert!(h <= 100);
}
