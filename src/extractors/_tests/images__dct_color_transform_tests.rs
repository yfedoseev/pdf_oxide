use super::*;

fn jpeg(pixel: &[u8], color: jpeg_encoder::ColorType) -> Vec<u8> {
    let pixels: Vec<u8> = pixel
        .iter()
        .copied()
        .cycle()
        .take(8 * 8 * pixel.len())
        .collect();
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 100)
        .encode(&pixels, 8, 8, color)
        .expect("encode");
    out
}

#[test]
fn test_zero_decodes_three_components_unconverted() {
    let stream = jpeg(&[200, 40, 90], jpeg_encoder::ColorType::Ycbcr);
    let DctSamples::Rgb(pixels) = apply_dct_color_transform(stream, Some(0), (8, 8)) else {
        panic!("expected unconverted samples");
    };
    assert!(pixels[..3]
        .iter()
        .zip([200u8, 40, 90])
        .all(|(a, b)| a.abs_diff(b) < 3));
}

#[test]
fn test_default_and_one_leave_three_components_to_the_decoder() {
    for ct in [None, Some(1)] {
        let stream = jpeg(&[200, 40, 90], jpeg_encoder::ColorType::Ycbcr);
        assert!(matches!(apply_dct_color_transform(stream, ct, (8, 8)), DctSamples::Jpeg(_)));
    }
}

#[test]
fn test_one_marks_four_components_as_ycck() {
    let mut stream = jpeg(&[255, 0, 0, 0], jpeg_encoder::ColorType::Cmyk);
    let app14 = stream
        .windows(2)
        .position(|w| w == [0xFF, 0xEE])
        .expect("marker");
    let len = u16::from_be_bytes([stream[app14 + 2], stream[app14 + 3]]) as usize;
    stream.drain(app14..app14 + 2 + len);
    let DctSamples::Jpeg(marked) = apply_dct_color_transform(stream, Some(1), (8, 8)) else {
        panic!("expected a JPEG");
    };
    assert_eq!(scan_app14_color_transform(&marked), Some(2));
}

#[test]
fn test_an_existing_marker_wins() {
    let stream = jpeg(&[255, 0, 0, 0], jpeg_encoder::ColorType::Cmyk);
    let DctSamples::Jpeg(out) = apply_dct_color_transform(stream.clone(), Some(1), (8, 8)) else {
        panic!("expected a JPEG");
    };
    assert_eq!(out, stream);
}
