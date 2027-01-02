use super::*;

/// Table 89 /SMaskInData: the component after the colour ones is kept as
/// an opacity channel when asked, dropped otherwise.
#[cfg(feature = "jpeg2000")]
#[test]
fn test_split_jpx_channels_keeps_the_opacity_channel_on_request() {
    let grey_alpha = vec![10, 200, 20, 100];
    assert_eq!(
        split_jpx_channels(grey_alpha.clone(), 2, 1, true),
        (vec![10, 20], Some(vec![200, 100]))
    );
    assert_eq!(split_jpx_channels(grey_alpha, 2, 1, false), (vec![10, 20], None));
    let rgb = vec![1, 2, 3, 4, 5, 6];
    assert_eq!(split_jpx_channels(rgb.clone(), 3, 3, true), (rgb, None));
}

/// A JPEG's samples come back one byte per component, before any
/// colour conversion, so /Decode and a colour key can address them.
#[test]
fn test_dct_samples_returns_the_unconverted_samples() {
    let mut jpeg = Vec::new();
    jpeg_encoder::Encoder::new(&mut jpeg, 100)
        .encode(&[30u8; 16 * 16], 16, 16, jpeg_encoder::ColorType::Luma)
        .unwrap();
    let (samples, w, h) = dct_samples(&jpeg, 1).unwrap();
    assert_eq!((w, h, samples.len()), (16, 16, 256));
    assert!(samples.iter().all(|&v| v.abs_diff(30) <= 2), "{:?}", &samples[..4]);
    assert!(dct_samples(&jpeg, 2).is_err());
    assert!(dct_samples(b"not a jpeg", 1).is_err());
}

/// §8.9.5.2: /Decode [1 0] at 1 bpc swaps a two-entry palette; the
/// default and a malformed array leave it alone.
#[test]
fn test_palette_under_decode_remaps_the_entries() {
    let palette = [0u8, 0, 0, 255, 255, 255];
    use crate::object::Object;
    let num = |v: &[i64]| Object::Array(v.iter().map(|&x| Object::Integer(x)).collect());
    let swapped = palette_under_decode(&palette, PixelFormat::RGB, 1, Some(&num(&[1, 0])));
    assert_eq!(swapped, Some(vec![255, 255, 255, 0, 0, 0]));
    assert_eq!(palette_under_decode(&palette, PixelFormat::RGB, 1, Some(&num(&[0, 1]))), None);
    assert_eq!(palette_under_decode(&palette, PixelFormat::RGB, 1, Some(&num(&[0]))), None);
    assert_eq!(palette_under_decode(&palette, PixelFormat::RGB, 1, None), None);
    // At 8 bpc, [255 0] reverses the index order; an index past the
    // palette holds to its last entry.
    let reversed = palette_under_decode(&palette, PixelFormat::RGB, 8, Some(&num(&[255, 0])));
    let reversed = reversed.unwrap();
    assert_eq!(&reversed[..3], &[255, 255, 255]);
    assert_eq!(&reversed[255 * 3..], &[0, 0, 0]);
}

/// Data short of the declared samples is padded with zeros; data long
/// enough, and a declared size past the decode limit, are left alone.
#[test]
fn test_pad_short_samples_pads_to_the_declared_rows() {
    assert_eq!(pad_short_samples(vec![7; 8], 4, 4, 1, 8), [vec![7; 8], vec![0; 8]].concat());
    // 1 bpc, 10 wide: two bytes a row.
    assert_eq!(pad_short_samples(vec![1], 10, 2, 1, 1), vec![1, 0, 0, 0]);
    assert_eq!(pad_short_samples(vec![9; 20], 4, 4, 1, 8), vec![9; 20]);
    assert_eq!(pad_short_samples(vec![], u32::MAX, u32::MAX, 4, 8), Vec::<u8>::new());
    assert_eq!(pad_short_samples(vec![5; 3], 8, 8, 1, 12), vec![5; 3]);
    // A few bytes cannot claim a buffer more than 1024 times their size.
    assert_eq!(pad_short_samples(vec![1; 2], 4096, 4096, 1, 8), vec![1; 2]);
}

#[test]
fn expand_indexed_rgb_8bpc() {
    // 2x2 image, 4 palette entries, each RGB
    let palette = vec![
        0, 0, 0, // index 0 black
        255, 0, 0, // index 1 red
        0, 255, 0, // index 2 green
        0, 0, 255, // index 3 blue
    ];
    let raw = vec![0, 1, 2, 3];
    let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 2, 2, 8).unwrap();
    assert_eq!(out, vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
}

#[test]
fn expand_indexed_gray_base_to_rgb() {
    // Base color space is Grayscale, palette is 1 byte per entry
    let palette = vec![10, 128, 255];
    let raw = vec![0, 1, 2];
    let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::Grayscale, 3, 1, 8).unwrap();
    assert_eq!(out, vec![10, 10, 10, 128, 128, 128, 255, 255, 255]);
}

#[test]
fn expand_indexed_out_of_range_index_clamps_to_the_last_entry() {
    // ISO 32000-1:2008 §8.6.6.3 (`docs/spec/pdf.md`:11053-11054): an index
    // "outside the range 0 to hival … shall be adjusted to the nearest
    // value within that range". Adjusted, not zeroed — black is a colour
    // the file never named, and emitting it darkens the image.
    //
    // This previously asserted `[0, 0, 0]` for the out-of-range sample,
    // which pinned behaviour rather than a decision: the comment read only
    // "→ zeroed" and cited nothing.
    let palette = vec![10, 20, 30, 40, 50, 60];
    let raw = vec![0, 5];
    let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 2, 1, 8).unwrap();
    assert_eq!(out, vec![10, 20, 30, 40, 50, 60]);
}

#[test]
fn resolve_indexed_palette_truncates_to_hival() {
    use crate::object::Object;
    // [/Indexed /DeviceRGB 1 <inline palette>] — hival = 1, so 2 entries * 3 = 6 bytes.
    // Provide an oversized 12-byte palette; the extra 6 bytes must be dropped so
    // that indices > hival cannot pick up stray lookup data.
    let cs = Object::Array(vec![
        Object::Name("Indexed".to_string()),
        Object::Name("DeviceRGB".to_string()),
        Object::Integer(1),
        Object::String(vec![
            10, 20, 30, // entry 0
            40, 50, 60, // entry 1
            70, 80, 90, // stray — beyond hival
            100, 110, 120,
        ]),
    ]);
    let ir = resolve_indexed_palette(None, &cs).unwrap().unwrap();
    assert_eq!(ir.base_fmt, PixelFormat::RGB);
    assert_eq!(ir.palette, vec![10, 20, 30, 40, 50, 60]);
    assert!(ir.base_profile.is_none(), "DeviceRGB base has no ICC profile");
    let (fmt, palette) = (ir.base_fmt, ir.palette);

    // Index 2 (> hival) must now be treated as out-of-range → black pixel.
    let raw = vec![0, 1, 2];
    let out = expand_indexed_to_rgb(&raw, &palette, fmt, 3, 1, 8).unwrap();
    // Truncated to hival = 1 (two entries), so index 2 clamps to entry 1
    // per §8.6.6.3 rather than being zeroed.
    assert_eq!(out, vec![10, 20, 30, 40, 50, 60, 40, 50, 60]);
}

#[test]
fn expand_indexed_cmyk_base_matches_cmyk_to_rgb() {
    // Palette has a single CMYK entry; expansion must match the shared helper.
    let palette = vec![64, 128, 192, 32];
    let raw = vec![0];
    let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::CMYK, 1, 1, 8).unwrap();
    let expected = cmyk_pixel_to_rgb(64, 128, 192, 32);
    assert_eq!(out, expected.to_vec());
}

#[test]
fn cmyk_pixel_uses_process_inks_not_additive() {
    // DeviceCMYK images convert via the process-ink corners (matching the
    // text/vector paths), NOT the naive additive `1 - min(1, C+K)`. 100% K is
    // the K ink #231F20 (not #000000); process cyan is #00ADEF (not #00FFFF).
    assert_eq!(cmyk_pixel_to_rgb(0, 0, 0, 255), [0x23, 0x1F, 0x20]);
    assert_eq!(cmyk_pixel_to_rgb(255, 0, 0, 0), [0x00, 0xAD, 0xEF]);
    // No ink at all is the paper.
    assert_eq!(cmyk_pixel_to_rgb(0, 0, 0, 0), [255, 255, 255]);
}

#[test]
fn expand_indexed_1bpc_with_row_padding() {
    // 2-entry palette, 5x2 image at 1 bpc. 5 bits → 1 byte per row (3 bits padding).
    // Row 0 indices: 0,1,0,1,0 → top nibble 01010xxx = 0x50
    // Row 1 indices: 1,1,0,0,1 → top nibble 11001xxx = 0xC8
    let palette = vec![10, 20, 30, 200, 210, 220];
    let raw = vec![0x50, 0xC8];
    let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 5, 2, 1).unwrap();
    assert_eq!(
        out,
        vec![
            10, 20, 30, 200, 210, 220, 10, 20, 30, 200, 210, 220, 10, 20, 30, // row 0
            200, 210, 220, 200, 210, 220, 10, 20, 30, 10, 20, 30, 200, 210, 220, // row 1
        ]
    );
}

#[test]
fn expand_indexed_2bpc_with_row_padding() {
    // 4-entry palette, 3x1 image at 2 bpc. 6 bits → 1 byte per row (2 bits padding).
    // indices 0,1,2 → 00 01 10 xx → 0x18
    let palette = vec![
        0, 0, 0, // 0
        10, 20, 30, // 1
        40, 50, 60, // 2
        70, 80, 90, // 3
    ];
    let raw = vec![0x18];
    let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 3, 1, 2).unwrap();
    assert_eq!(out, vec![0, 0, 0, 10, 20, 30, 40, 50, 60]);
}

#[test]
fn expand_indexed_4bpc_packs_two_per_byte() {
    // 4x1 image, 4bpc: 2 indices per byte, high nibble first
    let palette = vec![
        0, 0, 0, // 0
        10, 20, 30, // 1
        40, 50, 60, // 2
        70, 80, 90, // 3
    ];
    // indices: 0,1,2,3 → packed: 0x01, 0x23
    let raw = vec![0x01, 0x23];
    let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 4, 1, 4).unwrap();
    assert_eq!(out, vec![0, 0, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);
}

// ---- DoS / hardening guards for an earlier report ----

#[test]
fn expand_indexed_rejects_overflow_dimensions() {
    // Dimensions that overflow usize when computing w * h * 3. Previously
    // Vec::with_capacity(w*h*3) would panic or reserve absurd amounts.
    let palette = vec![0, 0, 0, 255, 0, 0];
    let raw = vec![0, 1];
    let huge = u32::MAX / 2;
    let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, huge, huge, 8);
    assert!(result.is_err(), "overflow dimensions must be rejected");
    let err = result.unwrap_err().to_string();
    assert_eq!(
        err,
        "Image error: Indexed image: a 2147483647x2147483647 image of 3-byte samples is over the \
         268435456-byte decode limit"
    );
}

#[test]
fn expand_indexed_rejects_truncated_stream() {
    // 10x10 8bpc image requires 100 index bytes. Supplying 10 used to
    // silently zero-pad the remaining rows; now it's an error.
    let palette = vec![10, 20, 30, 40, 50, 60];
    let raw = vec![0; 10];
    let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 10, 10, 8);
    assert!(result.is_err(), "truncated stream must be rejected");
    let err = result.unwrap_err().to_string();
    assert!(err.contains("truncated"), "expected truncated error, got: {err}");
}

#[test]
fn expand_indexed_rejects_output_over_cap() {
    // 12 000 × 12 000 × 3 = 432 MB is over the 256 MB limit, and an empty
    // stream does not back it. The limit is asked before `raw.len()` is.
    let palette = vec![255, 0, 0];
    let raw: Vec<u8> = Vec::new();
    let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 12_000, 12_000, 8);
    assert!(result.is_err(), "oversized output must be rejected");
    let err = result.unwrap_err().to_string();
    assert_eq!(
        err,
        "Image error: Indexed image: a 12000x12000 image of 3-byte samples is over the \
         268435456-byte decode limit"
    );
}

/// What a large image is expanded to: grays stay one sample a pixel, so a
/// black-and-white scan has the limit of a DeviceGray image; colours over the
/// limit need a stream in proportion to them.
#[test]
fn test_an_indexed_image_over_the_limit_is_gray_or_backed_by_its_stream() {
    let gray = IndexedPalette::new(&[0, 255], PixelFormat::Grayscale, None);
    let gray_in_rgb = IndexedPalette::new(&[9, 9, 9, 200, 200, 200], PixelFormat::RGB, None);
    let colour = IndexedPalette::new(&[0, 0, 255, 255, 255, 255], PixelFormat::RGB, None);
    // An A1 sheet at 400 dpi, and the largest square RGB leaves under the limit.
    let (a1, small) = ((13_248, 9_344), (9_459, 9_459));
    let format = |palette, size, coded| indexed_output(palette, size, coded).map(|(f, _)| f);

    for palette in [&gray, &gray_in_rgb] {
        assert_eq!(format(palette, small, 0).unwrap(), PixelFormat::RGB);
        assert_eq!(format(palette, a1, 0).unwrap(), PixelFormat::Grayscale);
        assert!(format(palette, (20_000, 20_000), 0).is_err());
    }
    let in_proportion = 13_248 * 9_344 * 3 / crate::limits::JPEG_MAX_SAMPLES_PER_BYTE;
    assert!(format(&colour, a1, in_proportion - 1).is_err());
    assert_eq!(format(&colour, a1, in_proportion).unwrap(), PixelFormat::RGB);
    assert!(format(&colour, (60_000, 60_000), usize::MAX).is_err());
}

/// An index past the table takes its last entry (ISO 32000-1:2008 §8.6.6.3),
/// and every depth reads its rows from the first bit of a byte.
#[test]
fn test_indices_of_every_depth_are_looked_up_in_the_table() {
    let table = [1, 1, 1, 2, 2, 2, 3, 3, 3];
    for (bpc, raw) in [
        (1, vec![0b0100_0000, 0b1000_0000]),
        (2, vec![0b0001_1100, 0b0100_0000]),
        (4, vec![0x01, 0x20, 0x10, 0x00]),
        (8, vec![0, 1, 9, 1, 0, 0]),
    ] {
        let out = expand_indexed_to_rgb(&raw, &table, PixelFormat::RGB, 3, 2, bpc).unwrap();
        let first: Vec<u8> = out.iter().step_by(3).copied().collect();
        let expected = if bpc == 1 {
            [1, 2, 1, 2, 1, 1]
        } else {
            [1, 2, 3, 2, 1, 1]
        };
        assert_eq!(first, expected, "{bpc} bits");
    }
}

// ---- an earlier report: bpc validation per ISO 32000-2 §8.9.5.1 ----

#[test]
fn expand_indexed_rejects_bpc_zero() {
    // bpc = 0 used to be coerced to 1 by `bpc.max(1)`, silently
    // accepting a malformed PDF. Now it must be rejected.
    let palette = vec![0, 0, 0, 255, 0, 0];
    let raw = vec![0xFF];
    let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 1, 1, 0);
    assert!(result.is_err(), "bpc=0 must be rejected");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("BitsPerComponent") || err.contains("bpc"),
        "expected bpc error, got: {err}"
    );
}

#[test]
fn expand_indexed_rejects_unsupported_bpc() {
    // 3, 5, 6, 7, 9, 12, 16, … are all invalid for Indexed. Previously
    // the `_ => 0` arm in `read_index` silently mapped every pixel to
    // palette entry 0, returning a solid-color image. Now they're
    // rejected up front.
    let palette = vec![0, 0, 0, 255, 0, 0];
    let raw = vec![0xFF];
    for bpc in [3u8, 5, 6, 7, 9, 12, 16] {
        let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 1, 1, bpc);
        assert!(result.is_err(), "bpc={bpc} must be rejected");
    }
}

#[test]
fn expand_indexed_accepts_all_spec_bpc_values() {
    // Sanity: 1, 2, 4, 8 must still all work.
    let palette = vec![0, 0, 0, 255, 0, 0, 10, 20, 30, 40, 50, 60];
    let raw = vec![0xFF];
    for bpc in [1u8, 2, 4, 8] {
        let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 1, 1, bpc);
        assert!(result.is_ok(), "bpc={bpc} must be accepted, got {result:?}");
    }
}

// Regression test for an earlier report. Per ISO 32000-1 §8.6.6.3, the lookup element of
// `[/Indexed base hival lookup]` must be either a byte string or a stream.
// Historical behaviour when it was neither: `resolve_indexed_palette` returned
// `Ok(None)` and `extract_image_from_xobject` silently fell back to treating
// the raw 1-byte/pixel index stream as 3-byte/pixel RGB, producing the
// misleading "Invalid RGB image dimensions" error. The fix returns an
// explicit `Error::Image("Unable to resolve Indexed color space palette")`.
#[test]
fn resolve_indexed_palette_array_lookup_returns_none() {
    use crate::object::Object;
    let cs = Object::Array(vec![
        Object::Name("Indexed".to_string()),
        Object::Name("DeviceRGB".to_string()),
        Object::Integer(1),
        // Lookup as Array-of-Array (not String or Stream) — unresolvable.
        Object::Array(vec![
            Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
            Object::Array(vec![
                Object::Integer(255),
                Object::Integer(255),
                Object::Integer(255),
            ]),
        ]),
    ]);
    assert!(resolve_indexed_palette(None, &cs).unwrap().is_none());
}

#[test]
fn extract_image_errors_when_indexed_lookup_is_array() {
    use crate::object::Object;
    use std::collections::HashMap;

    let mut dict = HashMap::new();
    dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
    dict.insert("Width".to_string(), Object::Integer(2));
    dict.insert("Height".to_string(), Object::Integer(1));
    dict.insert("BitsPerComponent".to_string(), Object::Integer(8));
    dict.insert(
        "ColorSpace".to_string(),
        Object::Array(vec![
            Object::Name("Indexed".to_string()),
            Object::Name("DeviceRGB".to_string()),
            Object::Integer(1),
            Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
        ]),
    );
    let xobject = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(&[0, 1]),
    };

    let err = extract_image_from_xobject(None, &xobject, None, None)
        .expect_err("Indexed with Array lookup must error");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("Unable to resolve Indexed color space palette"),
        "error message should identify palette-resolution failure, got: {msg}"
    );
    assert!(
        !msg.contains("Invalid RGB image dimensions"),
        "must not fall through to misleading RGB-dimension error, got: {msg}"
    );
}

// Lab→XYZ→sRGB conversion tests

#[test]
fn lab_pixel_mid_gray() {
    // Lab(50, 0, 0) = perceptual mid-gray → sRGB ~(119, 119, 119).
    // Byte encoding: L=128, a=128, b=128.
    let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
    let [r, g, b] = super::lab_star_to_rgb(128.0 / 255.0 * 100.0, 0.0, 0.0, d65, [0.0; 3]);
    for (label, v, expected) in [("R", r, 119), ("G", g, 119), ("B", b, 119)] {
        let diff = (v as i32 - expected).abs();
        assert!(diff <= 3, "Lab(50,0,0) {label}: expected ~{expected}, got {v} (Δ={diff})");
    }
}

#[test]
fn lab_pixel_white() {
    // Lab(100, 0, 0) = white → sRGB ~(255, 255, 255).
    // Byte encoding: L=255, a=128, b=128.
    let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
    let [r, g, b] = super::lab_star_to_rgb(100.0, 0.0, 0.0, d65, [0.0; 3]);
    for (label, v) in [("R", r), ("G", g), ("B", b)] {
        assert!(v >= 250, "Lab(100,0,0) {label}: expected ~255, got {v}");
    }
}

#[test]
fn lab_pixel_black() {
    // Lab(0, 0, 0) = black → sRGB ~(0, 0, 0).
    // Byte encoding: L=0, a=128, b=128.
    let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
    let [r, g, b] = super::lab_star_to_rgb(0.0, 0.0, 0.0, d65, [0.0; 3]);
    for (label, v) in [("R", r), ("G", g), ("B", b)] {
        assert!(v <= 5, "Lab(0,0,0) {label}: expected ~0, got {v}");
    }
}

#[test]
fn lab_pixel_red_tint() {
    // Lab(50, 80, 0) has a strong red-magenta tint.
    // Byte encoding: L=128, a=208 (128+80), b=128.
    let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
    let [r, g, b] = super::lab_star_to_rgb(128.0 / 255.0 * 100.0, 80.0, 0.0, d65, [0.0; 3]);
    assert!(r > g + 50, "Lab(50,80,0) should have R >> G: R={r}, G={g}");
    assert!(r > b, "Lab(50,80,0) should have R > B: R={r}, B={b}");
}

/// §8.9.5.2: an image's `/Decode` maps a Lab sample; without one,
/// Table 90's default (L* 0–100, a* and b* over the space's range).
#[test]
fn test_lab_sample_follows_the_image_decode() {
    let d65 = [0.9505, 1.0, 1.089];
    let mut lab = super::LabParams {
        decode: None,
        white: d65,
        black: [0.0; 3],
        range: [-100.0, 100.0, -100.0, 100.0],
    };
    let black = super::lab_sample_to_rgb(0, 128, 128, &lab);
    assert!(black.iter().all(|&c| c < 5), "{black:?}");
    lab.decode = Some([100.0, 0.0, -100.0, 100.0, -100.0, 100.0]);
    let white = super::lab_sample_to_rgb(0, 128, 128, &lab);
    assert!(white.iter().all(|&c| c > 250), "{white:?}");
}

#[test]
fn lab_palette_round_trip() {
    // 3-entry Lab palette → RGB palette should have 9 bytes.
    let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
    let palette: Vec<u8> = vec![
        0, 128, 128, // black
        128, 128, 128, // mid-gray
        255, 128, 128, // white
    ];
    let lab = super::LabParams {
        decode: None,
        white: d65,
        black: [0.0; 3],
        range: [-100.0, 100.0, -100.0, 100.0],
    };
    let rgb = super::lab_palette_to_rgb(&palette, &lab);
    assert_eq!(rgb.len(), 9, "3 Lab entries → 9 RGB bytes");
    // Black entry: all near 0
    assert!(rgb[0] <= 5 && rgb[1] <= 5 && rgb[2] <= 5);
    // White entry: all near 255
    assert!(rgb[6] >= 250 && rgb[7] >= 250 && rgb[8] >= 250);
}

/// Table 65: a Lab `/WhitePoint` is `[Xw 1 Zw]` with Xw and Zw positive. One
/// that breaks that names no white, and the default D65 white is used, as
/// a Lab fill uses it.
#[test]
fn test_a_lab_white_point_that_is_not_a_white_takes_the_default() {
    use crate::object::Object;
    let lab = |white: [f64; 3]| {
        Object::Array(vec![
            Object::Name("Lab".to_string()),
            Object::Dictionary(std::collections::HashMap::from([(
                "WhitePoint".to_string(),
                Object::Array(white.iter().map(|&v| Object::Real(v)).collect()),
            )])),
        ])
    };
    let d65 = LabParams::from_color_space(&lab([0.9505, 1.0, 1.089])).white;
    assert_eq!(LabParams::from_color_space(&lab([0.9505, 0.5, 1.089])).white, d65);
    assert_eq!(LabParams::from_color_space(&lab([-0.9, 1.0, 1.089])).white, d65);
    assert_ne!(LabParams::from_color_space(&lab([0.9642, 1.0, 0.8249])).white, d65);
}

#[test]
fn extract_lab_whitepoint_d65() {
    use crate::object::Object;
    let cs = Object::Array(vec![
        Object::Name("Lab".to_string()),
        Object::Dictionary({
            let mut d = std::collections::HashMap::new();
            d.insert(
                "WhitePoint".to_string(),
                Object::Array(vec![
                    Object::Real(0.9505),
                    Object::Real(1.0),
                    Object::Real(1.0890),
                ]),
            );
            d
        }),
    ]);
    let wp = LabParams::from_color_space(&cs).white;
    assert!((wp[0] - 0.9505).abs() < 1e-6);
    assert!((wp[1] - 1.0).abs() < 1e-6);
    assert!((wp[2] - 1.0890).abs() < 1e-6);
}

#[test]
fn extract_lab_whitepoint_missing_falls_back_to_d65() {
    use crate::object::Object;
    let cs = Object::Name("Lab".to_string());
    let wp = LabParams::from_color_space(&cs).white;
    assert!((wp[0] - 0.9505).abs() < 1e-6);
}

/// §8.6.6.3: hival is at most 255. Of a table longer than that no more is taken where
/// hival is no such number, and no less of one it does not describe.
#[test]
fn test_a_palette_has_no_more_entries_than_an_index_can_name() {
    use crate::object::Object;
    let entries = |hival: Object, stated: usize| {
        let table = Object::String(vec![7; stated * 3]);
        let space = Object::Array(vec![
            Object::Name("Indexed".into()),
            Object::Name("DeviceRGB".into()),
            hival,
            table,
        ]);
        let read = resolve_indexed_palette(None, &space).expect("read");
        read.expect("a palette").palette.len() / 3
    };
    for hival in [
        Object::Integer(256),
        Object::Integer(-1),
        Object::Null,
        Object::Real(255.0),
    ] {
        assert_eq!(entries(hival.clone(), 1_000), 256, "{hival:?}");
        assert_eq!(entries(hival.clone(), 9), 9, "{hival:?}");
    }
    assert_eq!(entries(Object::Integer(1), 1_000), 2);
}
