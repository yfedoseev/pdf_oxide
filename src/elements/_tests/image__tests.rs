use super::*;

#[test]
fn test_image_content_creation() {
    let image = ImageContent::new(
        Rect::new(0.0, 0.0, 100.0, 100.0),
        ImageFormat::Jpeg,
        vec![0u8; 1000],
        800,
        600,
    );

    assert_eq!(image.width, 800);
    assert_eq!(image.height, 600);
    assert_eq!(image.format, ImageFormat::Jpeg);
}

#[test]
fn test_aspect_ratio() {
    let image =
        ImageContent::new(Rect::new(0.0, 0.0, 100.0, 100.0), ImageFormat::Png, vec![], 1920, 1080);

    let ratio = image.aspect_ratio();
    assert!((ratio - (1920.0 / 1080.0)).abs() < 0.001);
}

#[test]
fn test_color_space_components() {
    assert_eq!(ColorSpace::Gray.components(), 1);
    assert_eq!(ColorSpace::RGB.components(), 3);
    assert_eq!(ColorSpace::CMYK.components(), 4);
}

#[test]
fn test_image_format_extension() {
    assert_eq!(ImageFormat::Jpeg.extension(), "jpg");
    assert_eq!(ImageFormat::Png.extension(), "png");
    assert_eq!(ImageFormat::Jpeg2000.extension(), "jp2");
}

// DPI tests (v0.3.1)

#[test]
fn test_dpi_calculation_high_res() {
    // 600 pixels in 2 inches (144 points) = 300 DPI
    let image = ImageContent::new(
        Rect::new(0.0, 0.0, 144.0, 144.0), // 2 inches x 2 inches
        ImageFormat::Jpeg,
        vec![],
        600,
        600,
    );

    let (h, v) = image.resolution().unwrap();
    assert!((h - 300.0).abs() < 1.0);
    assert!((v - 300.0).abs() < 1.0);
    assert!(image.is_high_resolution());
    assert!(!image.is_low_resolution());
}

#[test]
fn test_dpi_calculation_low_res() {
    // 100 pixels in 1 inch (72 points) = ~100 DPI
    let image = ImageContent::new(
        Rect::new(0.0, 0.0, 72.0, 72.0), // 1 inch x 1 inch
        ImageFormat::Png,
        vec![],
        100,
        100,
    );

    let (h, v) = image.resolution().unwrap();
    assert!((h - 100.0).abs() < 1.0);
    assert!((v - 100.0).abs() < 1.0);
    assert!(!image.is_high_resolution());
    assert!(image.is_low_resolution());
}

#[test]
fn test_dpi_calculation_medium_res() {
    // 200 pixels in 1 inch = 200 DPI (medium)
    let image =
        ImageContent::new(Rect::new(0.0, 0.0, 72.0, 72.0), ImageFormat::Png, vec![], 200, 200);

    let (h, v) = image.resolution().unwrap();
    assert!((h - 200.0).abs() < 1.0);
    assert!((v - 200.0).abs() < 1.0);
    assert!(image.is_medium_resolution());
}

#[test]
fn test_dpi_asymmetric() {
    // Different DPI in horizontal and vertical
    // 300 pixels in 1 inch (horizontal) = 300 DPI
    // 100 pixels in 1 inch (vertical) = 100 DPI
    let image =
        ImageContent::new(Rect::new(0.0, 0.0, 72.0, 72.0), ImageFormat::Png, vec![], 300, 100);

    let (h, v) = image.resolution().unwrap();
    assert!((h - 300.0).abs() < 1.0);
    assert!((v - 100.0).abs() < 1.0);

    // Low resolution because vertical is < 150
    assert!(image.is_low_resolution());
    // Not high resolution because both need to be >= 300
    assert!(!image.is_high_resolution());
}

#[test]
fn test_dpi_zero_dimensions() {
    // Zero bbox should result in no DPI
    let image = ImageContent::default();
    assert!(image.resolution().is_none());
}

#[test]
fn test_dpi_getters() {
    let image =
        ImageContent::new(Rect::new(0.0, 0.0, 72.0, 72.0), ImageFormat::Png, vec![], 300, 300);

    assert!(image.get_horizontal_dpi().is_some());
    assert!(image.get_vertical_dpi().is_some());
    assert!((image.get_horizontal_dpi().unwrap() - 300.0).abs() < 1.0);
}
