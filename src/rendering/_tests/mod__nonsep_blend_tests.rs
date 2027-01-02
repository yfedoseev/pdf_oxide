use super::*;

/// Table 137: a paint run through `paint_with_nonsep_blend` composes with
/// the named mode — blue under Hue over red keeps blue's saturation at
/// red's luminosity, about (54, 54, 255) — where the paint alone would
/// have left plain blue.
#[test]
fn test_paint_with_nonsep_blend_composes_the_scratch_by_the_mode() {
    let mut dest = tiny_skia::Pixmap::new(4, 4).unwrap();
    dest.fill(tiny_skia::Color::from_rgba8(255, 0, 0, 255));
    let mode = pdf_blend_mode_is_nonseparable("Hue").expect("Hue is non-separable");
    paint_with_nonsep_blend(&mut dest, mode, |scratch| {
        scratch.fill(tiny_skia::Color::from_rgba8(0, 0, 255, 255));
        page_buffers::ALL_ROWS
    });
    let p = &dest.data()[..3];
    assert!((35..=75).contains(&p[0]) && (35..=75).contains(&p[1]) && p[2] >= 230, "{p:?}");
    assert!(pdf_blend_mode_is_nonseparable("Multiply").is_none());
}
