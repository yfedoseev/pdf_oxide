use super::*;

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
fn lum_matches_bt601_weights() {
    let l = lum((1.0, 0.0, 0.0));
    assert!(approx(l, 0.30));
    let l = lum((0.0, 1.0, 0.0));
    assert!(approx(l, 0.59));
    let l = lum((0.0, 0.0, 1.0));
    assert!(approx(l, 0.11));
}

#[test]
fn sat_of_grey_is_zero() {
    assert!(approx(sat((0.5, 0.5, 0.5)), 0.0));
}

#[test]
fn sat_of_pure_red_is_one() {
    assert!(approx(sat((1.0, 0.0, 0.0)), 1.0));
}

#[test]
fn luminosity_blend_grey_source_over_red_preserves_red_hue() {
    // Source = mid-grey (Y = 0.5), Dest = red (Y = 0.30).
    // SetLum(Cb, Lum(Cs)) = SetLum((1, 0, 0), 0.5).
    // Shift d = 0.5 - 0.30 = 0.20; shifted = (1.2, 0.20, 0.20).
    // ClipColor: x = 1.2 > 1.0 → scale toward luminance.
    //   denom = 1.2 - 0.5 = 0.7
    //   r = 0.5 + (1.2 - 0.5) * (1.0 - 0.5) / 0.7 = 0.5 + 0.5 = 1.0
    //   g = 0.5 + (0.20 - 0.5) * 0.5 / 0.7 ≈ 0.286
    //   b = 0.286
    // Result is red-dominant (R=1.0 >> G≈0.286, B≈0.286).
    let mut dest = [255u8, 0, 0, 255];
    let source = [128u8, 128, 128, 255];
    compose_in_place(&mut dest, &source, NonSeparableBlend::Luminosity);
    assert!(
        dest[0] > dest[1] + 60 && dest[0] > dest[2] + 60,
        "Luminosity grey-over-red should preserve red hue; got {:?}",
        dest
    );
}

#[test]
fn hue_blend_red_source_over_blue_yields_red() {
    // Source = red (H=0°, S=1, L=0.30), Dest = blue (H=240°, S=1, L=0.11).
    // Hue: SetLum(SetSat(Cs, Sat(Cb)), Lum(Cb)).
    //   Sat(Cb=blue) = 1.0
    //   SetSat(red, 1.0) = red (already at saturation 1)
    //   SetLum(red, 0.11) = shift d = 0.11 - 0.30 = -0.19
    //     shifted = (0.81, -0.19, -0.19)
    //     ClipColor: n = -0.19 < 0 → scale.
    //       denom = 0.11 - (-0.19) = 0.30
    //       r = 0.11 + (0.81 - 0.11) * 0.11 / 0.30 ≈ 0.11 + 0.257 = 0.367
    //       g = 0.11 + (-0.19 - 0.11) * 0.11 / 0.30 ≈ 0.11 - 0.110 = 0.0
    //       b = 0.0
    // Result: red-dominant.
    let mut dest = [0u8, 0, 255, 255];
    let source = [255u8, 0, 0, 255];
    compose_in_place(&mut dest, &source, NonSeparableBlend::Hue);
    assert!(
        dest[0] > 50 && dest[1] < 30 && dest[2] < 30,
        "Hue red-over-blue should yield red-dominant; got {:?}",
        dest
    );
}

#[test]
fn saturation_blend_grey_source_desaturates_dest() {
    // Source = grey (Sat = 0), Dest = red.
    // SetLum(SetSat(Cb, 0), Lum(Cb)) = SetLum((0, 0, 0), 0.30)
    //   = (0.30, 0.30, 0.30) → grey.
    let mut dest = [255u8, 0, 0, 255];
    let source = [128u8, 128, 128, 255];
    compose_in_place(&mut dest, &source, NonSeparableBlend::Saturation);
    // Channels should be near-equal (desaturated).
    let max_diff = (dest[0] as i32 - dest[1] as i32)
        .abs()
        .max((dest[0] as i32 - dest[2] as i32).abs())
        .max((dest[1] as i32 - dest[2] as i32).abs());
    assert!(max_diff < 30, "Saturation grey-over-red should desaturate; got {:?}", dest);
}

// ============================================================
// Partial-alpha byte-exact probes — §11.3.4 + §11.3.5
// ============================================================
//
// tiny_skia's `Pixmap::data` is premultiplied RGBA; the §11.3.5
// non-separable formulas + the §11.3.4 compositing equation
// operate on STRAIGHT colour. The probes below pin the byte-exact
// result for each of the four non-separable modes at a partial
// source and partial backdrop alpha. They fail when the function
// reads premultiplied bytes as if they were straight colour
// (the bug before the un-premultiply/re-premultiply fix landed)
// or when the compositing reduces to the αb = 1 special case.
//
// Fixture inputs (all stored as premultiplied bytes):
//   - Backdrop: red at αb_byte = 128 → straight Cb = (1, 0, 0),
//     stored as (128, 0, 0, 128).
//   - Source:   blue at αs_byte = 179 → straight Cs = (0, 0, 1),
//     stored as (0, 0, 179, 179).
//
// Output α: αo = αs + αb·(1−αs) ≈ 0.852 → byte 217 (shared by
// every mode at these inputs).
//
// Expected straight-colour blend results B(Cb, Cs):
//   - Hue        = SetLum(SetSat(Cs, Sat(Cb)), Lum(Cb))
//   - Saturation = SetLum(SetSat(Cb, Sat(Cs)), Lum(Cb))
//   - Color      = SetLum(Cs, Lum(Cb))
//   - Luminosity = SetLum(Cb, Lum(Cs))
// The hand-derived expected bytes below are reproduced from the
// §11.3.5 + §11.3.4 walk in this test's module docstring; see
// also the bug write-up for the per-channel arithmetic.

/// Backdrop pixel — straight red at α≈0.502, premultiplied.
const PA_BACKDROP: [u8; 4] = [128, 0, 0, 128];
/// Source pixel — straight blue at α≈0.702, premultiplied.
const PA_SOURCE: [u8; 4] = [0, 0, 179, 179];

#[test]
fn hue_blend_partial_alpha_is_byte_exact() {
    // Hue B = (0.2135, 0.2135, 1.0); composite per §11.3.4 with
    // αs=179/255, αb=128/255 and re-premultiply → (57, 19, 179, 217).
    let mut dest = PA_BACKDROP;
    compose_in_place(&mut dest, &PA_SOURCE, NonSeparableBlend::Hue);
    assert_eq!(
        dest,
        [57, 19, 179, 217],
        "Hue blend partial-alpha: §11.3.4 + §11.3.5 produce \
             byte-exact (57, 19, 179, 217); got {:?}",
        dest
    );
}

#[test]
fn saturation_blend_partial_alpha_is_byte_exact() {
    // Saturation B = (1.0, 0, 0); composite per §11.3.4 →
    // (128, 0, 89, 217). The R-channel passes through the backdrop's
    // (1 − αs)·αb·Cb + αs·αb·B_r term unchanged because Cb=Cs_sat-
    // applied=red coincides; B_blue picks up the source-only term.
    let mut dest = PA_BACKDROP;
    compose_in_place(&mut dest, &PA_SOURCE, NonSeparableBlend::Saturation);
    assert_eq!(
        dest,
        [128, 0, 89, 217],
        "Saturation blend partial-alpha: §11.3.4 + §11.3.5 \
             produce byte-exact (128, 0, 89, 217); got {:?}",
        dest
    );
}

#[test]
fn color_blend_partial_alpha_is_byte_exact() {
    // Color B = (0.2135, 0.2135, 1.0); composite per §11.3.4 →
    // (57, 19, 179, 217). Identical to Hue at this input because
    // both Cs and Cb sit at saturation 1; B(Cb, Cs) reduces to the
    // SetLum(Cs, Lum(Cb)) form for both modes.
    let mut dest = PA_BACKDROP;
    compose_in_place(&mut dest, &PA_SOURCE, NonSeparableBlend::Color);
    assert_eq!(
        dest,
        [57, 19, 179, 217],
        "Color blend partial-alpha: §11.3.4 + §11.3.5 produce \
             byte-exact (57, 19, 179, 217); got {:?}",
        dest
    );
}

#[test]
fn luminosity_blend_partial_alpha_is_byte_exact() {
    // Luminosity B = (0.367, 0, 0); composite per §11.3.4 →
    // (71, 0, 89, 217). The B-channel survives via the source-only
    // (1 − αb)·αs·Cs term — αb < 1 means the source contributes
    // even outside its blended region; without the un-premultiply
    // fix the backdrop would dominate.
    let mut dest = PA_BACKDROP;
    compose_in_place(&mut dest, &PA_SOURCE, NonSeparableBlend::Luminosity);
    assert_eq!(
        dest,
        [71, 0, 89, 217],
        "Luminosity blend partial-alpha: §11.3.4 + §11.3.5 \
             produce byte-exact (71, 0, 89, 217); got {:?}",
        dest
    );
}
