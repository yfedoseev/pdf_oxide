//! CMYK to CMYK and sRGB to CMYK through ICC printer profiles, built from
//! the library's own reading of the profiles, with no C colour engine.
//!
//! A build without Little CMS (the default, and every WebAssembly or
//! ahead-of-time build) had no transform into a CMYK profile: retargeting a
//! process colour to the output intent and mirroring an RGB paint onto the
//! CMYK plates fell back to the additive approximation of ISO 32000-1
//! §10.3.5. The transforms now read the profile's `A2Bn` and `B2An` tables
//! by rendering intent and compensate black points (ISO 18619).
//!
//! The profiles are two synthetic printers of different ink strength and
//! black (`tests/common/press_profiles.rs`). Where Little CMS is linked the
//! library's own transforms are compared with it on a grid
//! (`test_press_colour_transforms_match_the_c_colour_engine.rs`).

mod common;

use common::press_profiles;

use pdf_oxide::color::backend::TransformFlags;
use pdf_oxide::color::{CmykRetargetTransform, IccProfile, RenderingIntent, SrgbToCmykTransform};
use std::sync::Arc;

fn profile(bytes: Vec<u8>) -> Arc<IccProfile> {
    Arc::new(IccProfile::parse(bytes, 4).expect("a CMYK profile"))
}

/// A strong press with a deep black, and a weak one whose black is grey.
fn presses() -> (Arc<IccProfile>, Arc<IccProfile>) {
    (
        profile(press_profiles::printer(0.95, 0.02, 0.15)),
        profile(press_profiles::printer(0.85, 0.12, 0.15)),
    )
}

fn flags(bpc: bool) -> TransformFlags {
    TransformFlags {
        black_point_compensation: bpc,
    }
}

fn close(a: [f32; 4], b: [f32; 4], levels: f32) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() * 255.0 <= levels)
}

#[test]
fn test_a_cmyk_to_cmyk_transform_is_built_without_a_c_cmm() {
    let (strong, weak) = presses();
    // Without black-point compensation, which would lighten the mid tones
    // to fit the strong press's black into the weak one's.
    let t = CmykRetargetTransform::new_with_flags(
        strong,
        weak,
        RenderingIntent::RelativeColorimetric,
        flags(false),
    )
    .expect("a CMYK to CMYK transform");
    // Paper stays paper, within the table's interpolation at its white end.
    assert!(
        close(t.retarget_pixel([0.0; 4]), [0.0; 4], 3.0),
        "{:?}",
        t.retarget_pixel([0.0; 4])
    );
    // A mid colour lands where the destination prints the same colour.
    let src = [0.3f32, 0.5, 0.2, 0.1];
    let out = t.retarget_pixel(src);
    let want = press_profiles::print(src.map(f64::from), 0.95, 0.02, 0.0);
    let got = press_profiles::print(out.map(f64::from), 0.85, 0.12, 0.0);
    let de = (0..3)
        .map(|i| (want[i] - got[i]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(de < 2.0, "ΔE {de}: {want:?} printed as {got:?} from {out:?}");
}

#[test]
fn test_retargeting_to_the_same_profile_keeps_the_colour() {
    let (strong, _) = presses();
    let t =
        CmykRetargetTransform::new(strong.clone(), strong, RenderingIntent::RelativeColorimetric)
            .unwrap();
    for c in [
        [0.2f32, 0.4, 0.6, 0.0],
        [0.0, 0.0, 0.0, 0.5],
        [0.7, 0.1, 0.3, 0.2],
    ] {
        let out = t.retarget_pixel(c);
        let a = press_profiles::print(c.map(f64::from), 0.95, 0.02, 0.0);
        let b = press_profiles::print(out.map(f64::from), 0.95, 0.02, 0.0);
        let de = (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt();
        assert!(de < 1.5, "{c:?} -> {out:?}: ΔE {de}");
    }
}

#[test]
fn test_the_intent_chooses_the_profile_tables() {
    // The destination's perceptual tables press lightness further than the
    // source's, so the perceptual round trip moves the colour where the
    // colorimetric one does not.
    let strong = profile(press_profiles::printer(0.95, 0.02, 0.15));
    let weak = profile(press_profiles::printer(0.85, 0.12, 0.35));
    let colour = [0.2f32, 0.2, 0.2, 0.6];
    let perceptual = CmykRetargetTransform::new_with_flags(
        strong.clone(),
        weak.clone(),
        RenderingIntent::Perceptual,
        flags(false),
    )
    .unwrap()
    .retarget_pixel(colour);
    let relative = CmykRetargetTransform::new_with_flags(
        strong.clone(),
        weak.clone(),
        RenderingIntent::RelativeColorimetric,
        flags(false),
    )
    .unwrap()
    .retarget_pixel(colour);
    // Saturation has no tables of its own and reads the perceptual ones.
    let saturation = CmykRetargetTransform::new_with_flags(
        strong,
        weak,
        RenderingIntent::Saturation,
        flags(false),
    )
    .unwrap()
    .retarget_pixel(colour);
    assert!(!close(perceptual, relative, 2.0), "{perceptual:?} {relative:?}");
    assert!(close(perceptual, saturation, 0.0), "{perceptual:?} {saturation:?}");
}

#[test]
fn test_black_point_compensation_lifts_shadows_into_the_weaker_press() {
    let (strong, weak) = presses();
    let without = CmykRetargetTransform::new_with_flags(
        strong.clone(),
        weak.clone(),
        RenderingIntent::RelativeColorimetric,
        flags(false),
    )
    .unwrap();
    let with = CmykRetargetTransform::new_with_flags(
        strong,
        weak,
        RenderingIntent::RelativeColorimetric,
        flags(true),
    )
    .unwrap();
    // Two shadows the strong press tells apart: the weak one clips both to
    // its black without compensation and keeps them apart with it.
    let (a, b) = ([0.0f32, 0.0, 0.0, 0.95], [0.0f32, 0.0, 0.0, 1.0]);
    let l = |c: [f32; 4]| press_profiles::print(c.map(f64::from), 0.85, 0.12, 0.0)[0];
    let apart_without = (l(without.retarget_pixel(a)) - l(without.retarget_pixel(b))).abs();
    let apart_with = (l(with.retarget_pixel(a)) - l(with.retarget_pixel(b))).abs();
    assert!(apart_with > apart_without + 0.5, "{apart_with} vs {apart_without}");
    // White is where it was.
    assert!(close(with.retarget_pixel([0.0; 4]), [0.0; 4], 3.0));
}

#[test]
fn test_an_srgb_to_cmyk_transform_is_built_without_a_c_cmm() {
    let (_, weak) = presses();
    let t = SrgbToCmykTransform::new(weak, RenderingIntent::RelativeColorimetric)
        .expect("an sRGB to CMYK transform");
    let white = t.convert_pixel([1.0; 3]);
    assert!(close(white, [0.0; 4], 3.0), "{white:?}");
    let black = t.convert_pixel([0.0; 3]);
    assert!(black[3] > 0.3, "black carries black ink: {black:?}");
}

#[test]
fn test_a_profile_without_output_tables_gives_no_transform() {
    let (strong, _) = presses();
    let mut bytes = press_profiles::printer(0.9, 0.05, 0.1);
    // Rename the B2A tags so the profile cannot be written to.
    for w in 0..bytes.len() - 4 {
        if &bytes[w..w + 3] == b"B2A" && w < 300 {
            bytes[w] = b'X';
        }
    }
    let input_only = profile(bytes);
    assert!(CmykRetargetTransform::new(
        strong,
        input_only.clone(),
        RenderingIntent::RelativeColorimetric
    )
    .is_none());
    assert!(SrgbToCmykTransform::new(input_only, RenderingIntent::RelativeColorimetric).is_none());
}

#[test]
fn test_an_intent_without_tables_of_its_own_compensates_no_black() {
    // The printers have no saturation tables: saturation converts through
    // the perceptual ones and, with no saturation black to start from or
    // map to, black-point compensation leaves it as it is.
    let (strong, weak) = presses();
    let sat = RenderingIntent::Saturation;
    let plain = SrgbToCmykTransform::new_with_flags(weak.clone(), sat, flags(false)).unwrap();
    let bpc = SrgbToCmykTransform::new_with_flags(weak.clone(), sat, flags(true)).unwrap();
    let retarget_plain =
        CmykRetargetTransform::new_with_flags(strong.clone(), weak.clone(), sat, flags(false))
            .unwrap();
    let retarget_bpc =
        CmykRetargetTransform::new_with_flags(strong, weak, sat, flags(true)).unwrap();
    for v in [0.0f32, 0.1, 0.3, 0.6, 1.0] {
        let rgb = [v, v * 0.5, 0.2];
        assert_eq!(plain.convert_pixel(rgb), bpc.convert_pixel(rgb), "{rgb:?}");
        let cmyk = [v, 0.4, v * 0.5, v];
        assert_eq!(
            retarget_plain.retarget_pixel(cmyk),
            retarget_bpc.retarget_pixel(cmyk),
            "{cmyk:?}"
        );
    }
}
