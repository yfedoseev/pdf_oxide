use super::*;

fn glyph(x: f32, y: f32, width: f32, font_size: f32) -> DetectorGlyph {
    DetectorGlyph {
        x,
        y,
        width,
        font_size,
        text_len: 1,
    }
}

#[test]
fn dramatic_script_fires_on_macbeth_shape() {
    // 4 speaker rows, all starting at left X=50, with the
    // `First Witch.` / `Sec. Witch.` / etc. pattern.
    // `row_first_glyphs[i]` is the leftmost glyph of `rows[i]`.
    let row_first_glyphs = vec![
        glyph(50.0, 100.0, 5.0, 10.0),
        glyph(50.0, 90.0, 5.0, 10.0),
        glyph(50.0, 80.0, 5.0, 10.0),
        glyph(50.0, 70.0, 5.0, 10.0),
    ];
    let rows = vec![
        "First Witch.    I ask you.",
        "Sec. Witch.     Speak.",
        "Third Witch.    Demand.",
        "All.            We'll answer.",
    ];
    assert!(detect_dramatic_script(&row_first_glyphs, &rows));
    // For classify_region the per-glyph signal (Dense / SubSuper /
    // NarrowTracked) is fed by the full-page glyph list; reuse
    // row_first_glyphs as both here since the synthetic shape
    // doesn't exercise those.
    assert_eq!(
        classify_region(&row_first_glyphs, &row_first_glyphs, &rows),
        ReadingOrderClass::DramaticScript,
    );
}

#[test]
fn dramatic_script_skips_prose() {
    let row_first_glyphs = vec![
        glyph(50.0, 100.0, 5.0, 10.0),
        glyph(50.0, 90.0, 5.0, 10.0),
        glyph(50.0, 80.0, 5.0, 10.0),
    ];
    let rows = vec![
        "The first paragraph of a novel begins here.",
        "And continues with more text.",
        "This is plain prose, no speaker tags.",
    ];
    assert!(!detect_dramatic_script(&row_first_glyphs, &rows));
}

#[test]
fn dense_single_line_detects_sec_proxy_shape() {
    // 12 glyphs all at y=584.39, x spans 100..200 with a gap
    // at x=150 (bimodal).
    let mut glyphs = Vec::new();
    for x in [100.0, 105.0, 110.0, 115.0, 120.0, 125.0].iter() {
        glyphs.push(glyph(*x, 584.39, 2.0, 8.0));
    }
    for x in [170.0, 175.0, 180.0, 185.0, 190.0, 195.0].iter() {
        glyphs.push(glyph(*x, 584.39, 2.0, 8.0));
    }
    assert!(detect_dense_single_line(&glyphs));
}

#[test]
fn dense_single_line_skips_multi_line() {
    let glyphs = vec![
        glyph(50.0, 100.0, 2.0, 8.0),
        glyph(60.0, 100.0, 2.0, 8.0),
        glyph(50.0, 90.0, 2.0, 8.0),
        glyph(60.0, 90.0, 2.0, 8.0),
        glyph(50.0, 80.0, 2.0, 8.0),
        glyph(60.0, 80.0, 2.0, 8.0),
        glyph(50.0, 70.0, 2.0, 8.0),
        glyph(60.0, 70.0, 2.0, 8.0),
    ];
    // Glyphs spread across many Ys — not single-line.
    assert!(!detect_dense_single_line(&glyphs));
}

#[test]
fn sub_super_detects_subscript_y_offset() {
    // 4 glyphs at baseline Y=100, plus 1 at Y=104 (sub/super
    // displacement of 4pt with font_size=10pt → 0.4×fs).
    let glyphs = vec![
        glyph(50.0, 100.0, 5.0, 10.0),
        glyph(55.0, 100.0, 5.0, 10.0),
        glyph(60.0, 100.0, 5.0, 10.0),
        glyph(65.0, 100.0, 5.0, 10.0),
        glyph(70.0, 104.0, 5.0, 10.0),
    ];
    assert!(detect_sub_super_glyphs(&glyphs));
}

#[test]
fn sub_super_skips_uniform_baseline() {
    let glyphs = vec![
        glyph(50.0, 100.0, 5.0, 10.0),
        glyph(55.0, 100.0, 5.0, 10.0),
        glyph(60.0, 100.0, 5.0, 10.0),
    ];
    assert!(!detect_sub_super_glyphs(&glyphs));
}

#[test]
fn narrow_tracked_detects_stretched_justification() {
    // 10 glyphs with wide gaps (median gap > 1.5× expected intra-
    // word gap for font_size=10). Expected intra ≈ 0.8pt; gaps
    // here are ~3pt (justified stretch).
    let mut glyphs = Vec::new();
    for i in 0..10 {
        glyphs.push(glyph(50.0 + (i as f32) * 8.0, 100.0, 5.0, 10.0));
    }
    assert!(detect_narrow_tracked(&glyphs));
}

#[test]
fn narrow_tracked_skips_normal_spacing() {
    // 10 glyphs touching each other (gap ≈ 0).
    let mut glyphs = Vec::new();
    for i in 0..10 {
        glyphs.push(glyph(50.0 + (i as f32) * 5.1, 100.0, 5.0, 10.0));
    }
    assert!(!detect_narrow_tracked(&glyphs));
}

#[test]
fn classify_default_when_no_pattern_matches() {
    let glyphs = vec![glyph(50.0, 100.0, 5.0, 10.0), glyph(56.0, 100.0, 5.0, 10.0)];
    assert_eq!(classify_region(&glyphs, &[], &[]), ReadingOrderClass::Default,);
}
