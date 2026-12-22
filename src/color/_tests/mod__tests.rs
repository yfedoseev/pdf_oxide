use super::*;

/// Tables 63–65: the black point goes to zero, the white point stays.
#[test]
fn black_point_maps_to_zero_and_white_stays_white() {
    let white = D65_WHITE;
    let black = white.map(|w| w * 0.2);
    let (x, y, z) = compensate_black_point((black[0], black[1], black[2]), black, white);
    assert!(x.abs() < 1e-6 && y.abs() < 1e-6 && z.abs() < 1e-6);
    let (x, y, z) = compensate_black_point((white[0], white[1], white[2]), black, white);
    assert!((x - white[0]).abs() < 1e-6 && (y - 1.0).abs() < 1e-6 && (z - white[2]).abs() < 1e-6);
    let (_, y, _) = compensate_black_point((0.0, 0.5, 0.0), black, white);
    assert!((y - 0.375).abs() < 1e-6);
}

#[test]
fn black_point_not_below_the_white_is_ignored() {
    let v = (0.3, 0.5, 0.2);
    assert_eq!(compensate_black_point(v, [0.0; 3], D65_WHITE), v);
    assert_eq!(compensate_black_point(v, [1.0, 0.1, 0.1], D65_WHITE), v);
}

#[test]
fn black_point_is_read_from_the_dictionary() {
    use crate::object::Object;
    let dict = std::collections::HashMap::from([(
        "BlackPoint".to_string(),
        Object::Array(vec![Object::Real(0.1), Object::Integer(0), Object::Real(0.2)]),
    )]);
    assert_eq!(black_point(Some(&dict)), [0.1, 0.0, 0.2]);
    assert_eq!(CalGray::from_dict(Some(&dict)).black, [0.1, 0.0, 0.2]);
    assert_eq!(CalRgb::from_dict(Some(&dict)).black, [0.1, 0.0, 0.2]);
    let negative = std::collections::HashMap::from([(
        "BlackPoint".to_string(),
        Object::Array(vec![Object::Real(-0.1), Object::Integer(0), Object::Integer(0)]),
    )]);
    assert_eq!(black_point(Some(&negative)), [0.0; 3]);
    assert_eq!(black_point(None), [0.0; 3]);
}

/// Table 64 defaults, and §8.6.5.3's gamma then matrix.
#[test]
fn cal_rgb_reads_its_parameters_with_defaults() {
    let d = CalRgb::from_dict(None);
    assert_eq!(d.gamma, [1.0; 3]);
    assert_eq!(d.to_xyz(0.5, 0.25, 1.0), (0.5, 0.25, 1.0));
    let dict = std::collections::HashMap::from([(
        "Gamma".to_string(),
        crate::object::Object::Array(vec![crate::object::Object::Integer(2); 3]),
    )]);
    let c = CalRgb::from_dict(Some(&dict));
    assert_eq!(c.to_xyz(0.5, 0.5, 0.5), (0.25, 0.25, 0.25));
}

/// §8.6.5.2: CalGray's gamma, and its white mapped to D65's white.
#[test]
fn cal_gray_applies_gamma_and_maps_white_to_d65() {
    let dict = std::collections::HashMap::from([
        ("Gamma".to_string(), crate::object::Object::Integer(2)),
        (
            "WhitePoint".to_string(),
            crate::object::Object::Array(vec![
                crate::object::Object::Real(0.9642),
                crate::object::Object::Integer(1),
                crate::object::Object::Real(0.82491),
            ]),
        ),
    ]);
    let c = CalGray::from_dict(Some(&dict));
    let (_, y, _) = c.to_xyz(0.5);
    assert!((y - 0.25).abs() < 2e-3, "{y}");
    let (x, y, z) = c.to_xyz(1.0);
    for (got, want) in [x, y, z].iter().zip(D65_WHITE) {
        assert!((got - want).abs() < 2e-3);
    }
}

/// A space's white point is carried to D65: D50 white becomes D65 white,
/// and D65 is left alone.
#[test]
fn adapt_to_d65_carries_the_white_point() {
    let d50 = [0.9642, 1.0, 0.82491];
    let (x, y, z) = adapt_to_d65((d50[0], d50[1], d50[2]), d50);
    for (got, want) in [x, y, z].iter().zip(D65_WHITE) {
        assert!((got - want).abs() < 2e-3, "{:?}", (x, y, z));
    }
    let (x, y, z) = adapt_to_d65((0.3, 0.4, 0.5), D65_WHITE);
    assert!((x - 0.3).abs() < 1e-3 && (y - 0.4).abs() < 1e-3 && (z - 0.5).abs() < 1e-3);
}

#[test]
fn cmyk_black_is_recognised_as_document_black() {
    // 0 0 0 1 k does not convert to (0,0,0): it lands on the measured
    // 000K process-ink corner. A converter testing for exact zero stamps
    // that dark grey into its output instead of leaving the run's colour
    // unset for the destination theme.
    let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 1.0);
    assert!(
        r > 0.0 || g > 0.0 || b > 0.0,
        "precondition: CMYK black is not exact RGB black, else this rule is moot"
    );
    assert!(
        is_document_black(r, g, b),
        "CMYK black {r},{g},{b} should count as the document's black"
    );
}

#[test]
fn rgb_black_is_recognised_as_document_black() {
    assert!(is_document_black(0.0, 0.0, 0.0));
}

#[test]
fn test_deliberate_dark_grey_is_not_document_black() {
    // The rule recognises the conversion's own output, not "anything
    // dark" — an author's dark grey must keep its colour.
    assert!(!is_document_black(0.2, 0.2, 0.2));
    assert!(!is_document_black(0.35, 0.35, 0.35));
}

#[test]
fn ordinary_colours_are_not_document_black() {
    assert!(!is_document_black(1.0, 0.0, 0.0));
    assert!(!is_document_black(1.0, 1.0, 1.0));
    assert!(!is_document_black(0.0, 0.0, 1.0));
}

#[test]
fn rgb_to_cmyk_round_trips_in_gamut_and_stays_in_range() {
    let q = |v: f32| (v * 255.0).round() as i32;
    // Any colour reachable by a K=0 CMY mix must round-trip
    // RGB -> CMYK -> RGB to within a couple of 8-bit steps.
    for &(c0, m0, y0) in &[
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.2, 0.0),
        (0.3, 0.3, 0.3),
        (0.8, 0.4, 0.1),
        (1.0, 1.0, 1.0),
    ] {
        let (r, g, b) = cmyk_to_rgb(c0, m0, y0, 0.0);
        let (c, m, y, k) = rgb_to_cmyk(r, g, b);
        assert_eq!(k, 0.0, "separation uses K=0");
        let (rr, gg, bb) = cmyk_to_rgb(c, m, y, k);
        for (got, want) in [(rr, r), (gg, g), (bb, b)] {
            assert!(
                (q(got) - q(want)).abs() <= 3,
                "in-gamut round-trip off: cmy ({c0},{m0},{y0}) rgb ({r},{g},{b}) -> ({rr},{gg},{bb})"
            );
        }
    }
    // Out-of-gamut sRGB primary blue cannot be reproduced by any process CMY
    // mix; it must map to a valid in-range CMYK (nearest in-gamut), not diverge.
    let (c, m, y, k) = rgb_to_cmyk(0.0, 0.0, 1.0);
    for v in [c, m, y, k] {
        assert!((0.0..=1.0).contains(&v), "out-of-gamut CMYK stays in range");
    }
}

#[test]
fn cmyk_uses_process_inks_not_the_naive_complement() {
    let q = |v: f32| (v * 255.0).round() as u8;
    let rgb = |c, m, y, k| {
        let (r, g, b) = cmyk_to_rgb(c, m, y, k);
        [q(r), q(g), q(b)]
    };
    // K ink is #231F20, NOT #000000 - the case that matters most, since print
    // PDFs set body text with `0 0 0 1 k`.
    assert_eq!(rgb(0.0, 0.0, 0.0, 1.0), [35, 31, 32]);
    // Process cyan / magenta / yellow.
    assert_eq!(rgb(1.0, 0.0, 0.0, 0.0), [0, 173, 239]);
    assert_eq!(rgb(0.0, 1.0, 0.0, 0.0), [236, 0, 140]);
    assert_eq!(rgb(0.0, 0.0, 1.0, 0.0), [255, 242, 0]);
    // Paper and registration are still the extremes.
    assert_eq!(rgb(0.0, 0.0, 0.0, 0.0), [255, 255, 255]);
    assert_eq!(rgb(1.0, 1.0, 1.0, 1.0), [0, 0, 0]);
    // An interior mix interpolates.
    assert_eq!(rgb(0.669, 0.0, 0.381, 0.0), [84, 197, 172]);
}

/// Minimal valid ICC header — just enough to satisfy `parse`.
/// Bytes 0-3: size; 4-7: CMM; 8-11: version (4.2.0.0); 12-15: devClass;
/// 16-19: colour space; 20-23: PCS; … 36-39: 'acsp'. Remaining bytes
/// unused for this test.
fn minimal_header(cs: &[u8; 4], n_bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; n_bytes.max(128)];
    v[8..12].copy_from_slice(&0x04200000u32.to_be_bytes());
    v[12..16].copy_from_slice(b"prtr");
    v[16..20].copy_from_slice(cs);
    v[20..24].copy_from_slice(b"Lab ");
    v[36..40].copy_from_slice(b"acsp");
    v
}

#[test]
fn header_parse_requires_acsp_signature() {
    let mut bytes = minimal_header(b"CMYK", 128);
    bytes[36..40].copy_from_slice(b"xxxx");
    assert!(IccHeader::parse(&bytes).is_none());
}

#[test]
fn header_parse_rejects_short_input() {
    let bytes = vec![0u8; 127];
    assert!(IccHeader::parse(&bytes).is_none());
}

#[test]
fn header_identifies_cmyk_as_4_components() {
    let bytes = minimal_header(b"CMYK", 128);
    let h = IccHeader::parse(&bytes).expect("valid header");
    assert_eq!(h.input_components(), Some(4));
    assert_eq!(&h.color_space, b"CMYK");
    assert_eq!(&h.device_class, b"prtr");
}

#[test]
fn profile_parse_rejects_n_mismatch() {
    // Header advertises CMYK (4 components) but dictionary declares N=3.
    // PDF §8.6.5.5 requires these to agree.
    let bytes = minimal_header(b"CMYK", 128);
    assert!(IccProfile::parse(bytes, 3).is_none());
}

#[test]
fn profile_parse_accepts_matching_n() {
    let bytes = minimal_header(b"CMYK", 128);
    let p = IccProfile::parse(bytes, 4).expect("should parse");
    assert_eq!(p.n_components(), 4);
}

#[test]
fn intent_default_is_relative_colorimetric() {
    assert_eq!(RenderingIntent::default(), RenderingIntent::RelativeColorimetric);
}

#[test]
fn intent_from_pdf_name_falls_back_to_relative_colorimetric() {
    // §8.6.5.8: unrecognized names fall through.
    assert_eq!(
        RenderingIntent::from_pdf_name("WhateverNotReal"),
        RenderingIntent::RelativeColorimetric,
    );
    assert_eq!(RenderingIntent::from_pdf_name("Perceptual"), RenderingIntent::Perceptual,);
    assert_eq!(RenderingIntent::from_pdf_name("Saturation"), RenderingIntent::Saturation,);
    assert_eq!(
        RenderingIntent::from_pdf_name("AbsoluteColorimetric"),
        RenderingIntent::AbsoluteColorimetric,
    );
}

#[test]
fn phase1_transform_preserves_srgb_white() {
    let bytes = minimal_header(b"CMYK", 128);
    let p = Arc::new(IccProfile::parse(bytes, 4).unwrap());
    let t = Transform::new_srgb_target(p, RenderingIntent::RelativeColorimetric);
    // CMYK(0,0,0,0) → sRGB white under any sensible transform.
    assert_eq!(t.convert_cmyk_pixel(0, 0, 0, 0), [255, 255, 255]);
    // CMYK(255,255,255,255) → sRGB black under the process-ink fallback.
    assert_eq!(t.convert_cmyk_pixel(255, 255, 255, 255), [0, 0, 0]);
}

/// Converting one colour through a CMYK profile's lookup table
/// evaluates the profile at the eight grid colours around it at most,
/// not at every colour of a table built in advance.
#[cfg(all(feature = "icc-qcms", not(feature = "icc-lcms2")))]
#[test]
fn test_one_cmyk_colour_evaluates_the_profile_at_eight_colours_at_most() {
    let bytes = crate::color::space::tests::constant_cmyk_profile();
    let p = Arc::new(IccProfile::parse(bytes, 4).unwrap());
    let t = Transform::new_srgb_target(p, RenderingIntent::RelativeColorimetric);
    let _ = t.convert_cmyk_pixel(40, 90, 200, 70);
    let evaluations = t.cmyk_profile_evaluations().expect("the CMM tells");
    assert!((1..=8).contains(&evaluations), "{evaluations} profile evaluations");
}

/// An image's run of one CMYK colour is interpolated once, not once per
/// pixel: a scan or a chart has long runs, and the run costs one copy
/// per pixel instead of a conversion.
#[cfg(all(feature = "icc-qcms", not(feature = "icc-lcms2")))]
#[test]
fn test_a_run_of_one_cmyk_colour_is_converted_once() {
    let bytes = crate::color::space::tests::constant_cmyk_profile();
    let p = Arc::new(IccProfile::parse(bytes, 4).unwrap());
    let t = Transform::new_srgb_target(p, RenderingIntent::RelativeColorimetric);
    let mut buffer = [40u8, 90, 200, 70].repeat(10_000);
    buffer.extend_from_slice(&[0, 0, 0, 0]);
    crate::color::cmyk_grid::CONVERSIONS.with(|n| n.set(0));
    let out = t.convert_cmyk_buffer(&buffer);
    assert_eq!(out.len(), 10_001 * 3);
    assert_eq!(out[..3], out[3..6]);
    assert_eq!(crate::color::cmyk_grid::CONVERSIONS.with(std::cell::Cell::get), 2);
}

#[test]
fn active_backend_retarget_capability_matches_feature() {
    let cap = active_backend_supports_cmyk_retarget();
    // Little CMS, or the library's own transform under qcms.
    #[cfg(any(feature = "icc-lcms2", feature = "icc-qcms"))]
    assert!(cap, "an ICC build must report retarget capable");
    #[cfg(not(any(feature = "icc-lcms2", feature = "icc-qcms")))]
    assert!(!cap, "a build without ICC must report retarget uncapable");
    assert_eq!(cap, active_backend_supports_srgb_to_cmyk());
}
