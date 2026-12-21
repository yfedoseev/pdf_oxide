use super::*;

#[test]
fn test_path_rasterizer_new() {
    let rasterizer = PathRasterizer::new();
    // Just verify it can be created
    assert_eq!(rasterizer.pdf_line_cap_to_skia(0), LineCap::Butt);
}

#[test]
fn test_line_cap_conversion() {
    let rasterizer = PathRasterizer::new();
    assert_eq!(rasterizer.pdf_line_cap_to_skia(0), LineCap::Butt);
    assert_eq!(rasterizer.pdf_line_cap_to_skia(1), LineCap::Round);
    assert_eq!(rasterizer.pdf_line_cap_to_skia(2), LineCap::Square);
    assert_eq!(rasterizer.pdf_line_cap_to_skia(99), LineCap::Butt); // Unknown defaults to Butt
}

#[test]
fn test_line_join_conversion() {
    let rasterizer = PathRasterizer::new();
    assert_eq!(rasterizer.pdf_line_join_to_skia(0), LineJoin::Miter);
    assert_eq!(rasterizer.pdf_line_join_to_skia(1), LineJoin::Round);
    assert_eq!(rasterizer.pdf_line_join_to_skia(2), LineJoin::Bevel);
}
