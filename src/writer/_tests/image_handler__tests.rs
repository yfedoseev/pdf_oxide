use super::*;

#[test]
fn test_color_space_components() {
    assert_eq!(ColorSpace::DeviceGray.components(), 1);
    assert_eq!(ColorSpace::DeviceRGB.components(), 3);
    assert_eq!(ColorSpace::DeviceCMYK.components(), 4);
}

#[test]
fn test_color_space_pdf_name() {
    assert_eq!(ColorSpace::DeviceGray.pdf_name(), "DeviceGray");
    assert_eq!(ColorSpace::DeviceRGB.pdf_name(), "DeviceRGB");
    assert_eq!(ColorSpace::DeviceCMYK.pdf_name(), "DeviceCMYK");
}

#[test]
fn test_image_aspect_ratio() {
    let image = ImageData::new(200, 100, ColorSpace::DeviceRGB, vec![]);
    assert!((image.aspect_ratio() - 2.0).abs() < 0.001);
}

#[test]
fn test_image_fit_to_box() {
    let image = ImageData::new(200, 100, ColorSpace::DeviceRGB, vec![]);

    // Fit wide image to square box
    let (w, h) = image.fit_to_box(100.0, 100.0);
    assert!((w - 100.0).abs() < 0.001);
    assert!((h - 50.0).abs() < 0.001);

    // Fit wide image to tall box
    let (w, h) = image.fit_to_box(100.0, 200.0);
    assert!((w - 100.0).abs() < 0.001);
    assert!((h - 50.0).abs() < 0.001);
}

#[test]
fn test_image_placement_transform() {
    let placement = ImagePlacement::new(100.0, 200.0, 50.0, 75.0);
    let (a, b, c, d, e, f) = placement.transform_matrix();

    assert!((a - 50.0).abs() < 0.001);
    assert!((d - 75.0).abs() < 0.001);
    assert!((e - 100.0).abs() < 0.001);
    assert!((f - 200.0).abs() < 0.001);
}

#[test]
fn test_image_manager() {
    let mut manager = ImageManager::new();
    assert!(manager.is_empty());

    let image = ImageData::new(100, 100, ColorSpace::DeviceRGB, vec![0; 30000]);
    let id = manager.register("test", image);

    assert!(!manager.is_empty());
    assert_eq!(manager.len(), 1);
    assert!(manager.get("test").is_some());
    assert_eq!(manager.resource_id("test"), Some(id.as_str()));
}

#[test]
fn test_xobject_dict_jpeg() {
    let mut image = ImageData::new(100, 50, ColorSpace::DeviceRGB, vec![0xFF, 0xD8]);
    image.format = ImageFormat::Jpeg;

    let dict = image.build_xobject_dict();

    assert_eq!(dict.get("Type"), Some(&Object::Name("XObject".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Image".to_string())));
    assert_eq!(dict.get("Width"), Some(&Object::Integer(100)));
    assert_eq!(dict.get("Height"), Some(&Object::Integer(50)));
    assert_eq!(dict.get("Filter"), Some(&Object::Name("DCTDecode".to_string())));
}

#[test]
fn test_invalid_jpeg_header() {
    let result = parse_jpeg_header(&[0x00, 0x00]);
    assert!(matches!(result, Err(ImageError::InvalidData(_))));
}

// ── an earlier report regression tests ────────────────────────────────────────

/// Build a minimal PNG in memory using the `image` crate so we can round-
/// trip through `from_png()` without touching the filesystem.
fn make_png_bytes(width: u32, height: u32, pixels_rgb: &[u8]) -> Vec<u8> {
    use image::RgbImage;
    let img =
        RgbImage::from_raw(width, height, pixels_rgb.to_vec()).expect("pixel buffer size mismatch");
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("failed to encode PNG");
    buf
}

#[test]
fn test_from_png_compressed_stream_has_filter_bytes() {
    // 2×2 RGB PNG: red, green, blue, yellow.
    let pixels: &[u8] = &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
    let png = make_png_bytes(2, 2, pixels);

    let image_data = ImageData::from_png(&png).expect("from_png failed");
    assert_eq!(image_data.width, 2);
    assert_eq!(image_data.height, 2);
    assert_eq!(image_data.color_space, ColorSpace::DeviceRGB);

    // Decompress the stored stream and check per-row filter bytes.
    use flate2::read::ZlibDecoder;
    use std::io::Read;
    let mut dec = ZlibDecoder::new(&image_data.data[..]);
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw).expect("decompression failed");

    // Layout: 2 rows × (1 filter byte + 2 pixels × 3 channels) = 14 bytes.
    assert_eq!(raw.len(), 2 * (1 + 2 * 3), "decompressed length mismatch");

    assert_eq!(raw[0], 0x00, "row 0 filter byte must be 0 (None)");
    assert_eq!(raw[7], 0x00, "row 1 filter byte must be 0 (None)");

    // Pixel values must be preserved after stripping filter bytes.
    assert_eq!(&raw[1..7], &[255, 0, 0, 0, 255, 0], "row 0 RGB pixels");
    assert_eq!(&raw[8..14], &[0, 0, 255, 255, 255, 0], "row 1 RGB pixels");
}

#[test]
fn test_from_png_xobject_dict_predictor_matches_filter_bytes() {
    let png = make_png_bytes(3, 2, &[0u8; 3 * 2 * 3]);
    let image_data = ImageData::from_png(&png).expect("from_png failed");
    let dict = image_data.build_xobject_dict();

    // Must use FlateDecode (not DCT).
    assert_eq!(dict["Filter"], Object::Name("FlateDecode".to_string()));

    // DecodeParms must have Predictor=15 (PNG adaptive), matching the
    // per-row filter bytes we now inject in compress_image_data().
    let parms = match dict.get("DecodeParms") {
        Some(Object::Dictionary(d)) => d,
        _ => panic!("DecodeParms missing or wrong type"),
    };
    assert_eq!(parms["Predictor"], Object::Integer(15));
    assert_eq!(parms["Columns"], Object::Integer(3));
    assert_eq!(parms["Colors"], Object::Integer(3)); // DeviceRGB
}

#[test]
fn test_from_png_grayscale_filter_bytes() {
    // Grayscale PNG: 2 pixels wide, 1 row.
    use image::GrayImage;
    let img = GrayImage::from_raw(2, 1, vec![100u8, 200]).unwrap();
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .unwrap();

    let image_data = ImageData::from_png(&buf).expect("grayscale from_png failed");
    assert_eq!(image_data.color_space, ColorSpace::DeviceGray);

    use flate2::read::ZlibDecoder;
    use std::io::Read;
    let mut dec = ZlibDecoder::new(&image_data.data[..]);
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw).unwrap();

    // 1 row × (1 filter byte + 2 gray pixels) = 3 bytes.
    assert_eq!(raw.len(), 3);
    assert_eq!(raw[0], 0x00, "filter byte must be None");
    assert_eq!(&raw[1..], &[100, 200], "gray pixel values");
}

/// A header cut off anywhere is refused, also just before its last byte, the
/// number of components.
#[test]
fn test_a_jpeg_cut_off_in_its_frame_header_is_refused() {
    let header = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x02, 0x00, 0x03, 0x01,
    ];
    assert_eq!(parse_jpeg_header(&header).expect("whole"), (3, 2, ColorSpace::DeviceGray));
    for end in 0..header.len() {
        let refused = parse_jpeg_header(&header[..end]);
        assert!(matches!(refused, Err(ImageError::InvalidData(_))), "{end}: {refused:?}");
    }
}
