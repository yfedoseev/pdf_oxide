#[test]
fn test_an_unknown_png_row_tag_is_read_as_none() {
    let params = DecodeParams {
        predictor: 12,
        columns: 3,
        colors: 1,
        bits_per_component: 8,
    };
    let encoded = [9u8, 10, 20, 30, 2, 1, 1, 1];
    assert_eq!(decode_predictor(&encoded, &params).unwrap(), vec![10, 20, 30, 11, 21, 31]);
}
use super::*;

#[test]
fn test_no_predictor() {
    let data = b"Hello, World!";
    let params = DecodeParams {
        predictor: 1,
        ..Default::default()
    };

    let result = decode_predictor(data, &params).unwrap();
    assert_eq!(result, data);
}

#[test]
fn test_png_up_predictor() {
    // Create test data: 2 rows of 5 bytes each
    // Row 0: [10, 20, 30, 40, 50] (no prediction, stays same)
    // Row 1: each byte encoded as difference from above
    let params = DecodeParams {
        predictor: 12, // PNG Up
        columns: 5,
        colors: 1,
        bits_per_component: 8,
    };

    // Encoded data: predictor tag (2 for Up) + encoded bytes
    let encoded = vec![
        2, 10, 20, 30, 40, 50, // Row 0: tag + [10, 20, 30, 40, 50]
        2, 5, 5, 5, 5, 5, // Row 1: tag + [5, 5, 5, 5, 5] = [15, 25, 35, 45, 55] decoded
    ];

    let result = decode_predictor(&encoded, &params).unwrap();

    // Expected output (without predictor tags):
    // Row 0: [10, 20, 30, 40, 50]
    // Row 1: [15, 25, 35, 45, 55]
    assert_eq!(result, vec![10, 20, 30, 40, 50, 15, 25, 35, 45, 55]);
}

/// §7.4.4.4: PNG Sub at 16 bits per component and three colours steps
/// back six bytes, a whole pixel.
#[test]
fn test_png_sub_steps_back_one_pixel_of_16_bit_components() {
    let params = DecodeParams {
        predictor: 11,
        columns: 2,
        colors: 3,
        bits_per_component: 16,
    };
    let pixels = [1u8, 2, 3, 4, 5, 6, 11, 22, 33, 44, 55, 66];
    let mut encoded = vec![1u8];
    for i in 0..pixels.len() {
        let left = if i >= 6 { pixels[i - 6] } else { 0 };
        encoded.push(pixels[i].wrapping_sub(left));
    }
    assert_eq!(decode_predictor(&encoded, &params).unwrap(), pixels);
}

/// Sub-byte pixels: three 4-bit colours are 12 bits, so the predictor
/// steps back ceil(12 / 8) = 2 bytes.
#[test]
fn test_png_sub_steps_back_two_bytes_for_12_bit_pixels() {
    let params = DecodeParams {
        predictor: 11,
        columns: 4,
        colors: 3,
        bits_per_component: 4,
    };
    let row = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC];
    let mut encoded = vec![1u8];
    for i in 0..row.len() {
        let left = if i >= 2 { row[i - 2] } else { 0 };
        encoded.push(row[i].wrapping_sub(left));
    }
    assert_eq!(decode_predictor(&encoded, &params).unwrap(), row);
}

/// TIFF Predictor 2 adds 16-bit components with their carry.
#[test]
fn test_tiff_predictor_adds_16_bit_components_with_carry() {
    let params = DecodeParams {
        predictor: 2,
        columns: 2,
        colors: 1,
        bits_per_component: 16,
    };
    // 0x00FF then 0x0101: the difference 0x0002 carries into the high byte.
    let encoded = [0x00u8, 0xFF, 0x00, 0x02];
    assert_eq!(decode_predictor(&encoded, &params).unwrap(), [0x00, 0xFF, 0x01, 0x01]);
}

/// TIFF Predictor 2 adds 4-bit components modulo 16, component by
/// component, two to a byte.
#[test]
fn test_tiff_predictor_adds_4_bit_components() {
    let params = DecodeParams {
        predictor: 2,
        columns: 4,
        colors: 1,
        bits_per_component: 4,
    };
    // Samples 3, 5, 15, 2 stored as differences 3, 2, 10, 3 (mod 16).
    let encoded = [0x32u8, 0xA3];
    assert_eq!(decode_predictor(&encoded, &params).unwrap(), [0x35, 0xF2]);
}

/// TIFF Predictor 2 at one bit per component: each bit is the XOR of the
/// stored bit and the one before it in the same colour.
#[test]
fn test_tiff_predictor_adds_1_bit_components() {
    let params = DecodeParams {
        predictor: 2,
        columns: 8,
        colors: 1,
        bits_per_component: 1,
    };
    // Samples 1 1 1 0 0 0 1 1 are stored as differences 1 0 0 1 0 0 1 0.
    assert_eq!(decode_predictor(&[0b1001_0010], &params).unwrap(), [0b1110_0011]);
}

/// Table 8 allows 1, 2, 4, 8 and 16 bits per component; another value is
/// refused rather than decoded as whole bytes.
#[test]
fn test_tiff_predictor_refuses_other_bit_depths() {
    let params = DecodeParams {
        predictor: 2,
        columns: 2,
        colors: 1,
        bits_per_component: 12,
    };
    assert!(decode_predictor(&[0, 1, 2], &params).is_err());
}

#[test]
fn test_bytes_per_row_calculation() {
    let params = DecodeParams {
        predictor: 12, // PNG
        columns: 5,
        colors: 1,
        bits_per_component: 8,
    };

    assert_eq!(params.bytes_per_row(), 6); // 5 pixels + 1 predictor tag
    assert_eq!(params.pixel_bytes_per_row(), 5);
}

#[test]
fn test_decode_params_default() {
    let params = DecodeParams::default();
    assert_eq!(params.predictor, 1);
    assert_eq!(params.columns, 1);
    assert_eq!(params.colors, 1);
    assert_eq!(params.bits_per_component, 8);
}

#[test]
fn negative_k_values_select_group_4() {
    let params = CcittParams {
        k: -2,
        ..Default::default()
    };
    assert!(params.is_group_4());
    assert!(!params.is_group_3());
}

/// A producer may declare `/Predictor 12` and still write tag 0 (None)
/// on every row. The per-row tag is authoritative for decoding, so
/// rows must be copied verbatim even when the declared /Predictor
/// nominally says Up.
#[test]
fn test_png_predictor_12_respects_per_row_tag_none() {
    let params = DecodeParams {
        predictor: 12,
        columns: 5,
        colors: 1,
        bits_per_component: 8,
    };
    let encoded = vec![
        0, 10, 20, 30, 40, 50, // Row 0: tag=None, raw bytes
        0, 11, 21, 31, 41, 51, // Row 1: tag=None, raw bytes (NOT diffs vs above)
    ];
    let result = decode_predictor(&encoded, &params).unwrap();
    assert_eq!(result, vec![10, 20, 30, 40, 50, 11, 21, 31, 41, 51]);
}

/// Mixed per-row tags (None on row 0, Up on row 1) under a single
/// declared /Predictor 12 must still decode correctly. The PDF spec
/// allows the encoder to pick a different PNG filter per row.
#[test]
fn test_png_predictor_12_mixed_per_row_tags() {
    let params = DecodeParams {
        predictor: 12,
        columns: 5,
        colors: 1,
        bits_per_component: 8,
    };
    let encoded = vec![
        0, 10, 20, 30, 40, 50, // Row 0: None
        2, 5, 5, 5, 5, 5, // Row 1: Up → [15, 25, 35, 45, 55]
    ];
    let result = decode_predictor(&encoded, &params).unwrap();
    assert_eq!(result, vec![10, 20, 30, 40, 50, 15, 25, 35, 45, 55]);
}

/// 4-bit-per-component indexed image row decodes by byte; predictor
/// framing operates at byte granularity regardless of sub-byte sample
/// packing. Two 710-pixel 4bpc rows → 355 bytes each + 1 tag byte.
#[test]
fn test_png_predictor_12_4bpc_tag_none() {
    let params = DecodeParams {
        predictor: 12,
        columns: 710,
        colors: 1,
        bits_per_component: 4,
    };
    assert_eq!(params.pixel_bytes_per_row(), 355);
    assert_eq!(params.bytes_per_row(), 356);

    let mut encoded = Vec::with_capacity(356 * 2);
    encoded.push(0); // Row 0 tag: None
    encoded.extend(std::iter::repeat_n(0xFFu8, 355));
    encoded.push(0); // Row 1 tag: None (not Up)
    encoded.extend(std::iter::repeat_n(0xFFu8, 355));

    let result = decode_predictor(&encoded, &params).unwrap();
    // Both rows are pure 0xFF; an Up-cascade on row 1 would wrap to
    // 0xFE (0xFF + 0xFF). The per-row tag=None must suppress that.
    assert_eq!(result.len(), 710);
    assert!(result.iter().all(|&b| b == 0xFF));
}
