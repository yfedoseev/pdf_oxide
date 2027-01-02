use super::*;
use tiny_skia::Transform;

/// A transform that squeezes one axis and stretches the other has a small
/// mean scale and a huge stretch: a stroke's outline, reaching across
/// its path, is stretched by the larger, so the width is narrowed by it.
#[test]
fn test_a_stroke_is_narrowed_by_the_transforms_largest_stretch() {
    let stroke = tiny_skia::Stroke {
        width: 1.0,
        ..Default::default()
    };
    let t = Transform::from_row(1e11, 0.0, 0.0, 1e-13, 0.0, 0.0);
    assert!(device_scale(t) < 1.0, "the mean scale is small");
    let narrowed =
        clamp_stroke_reach(&stroke, t, 0.0).expect("a stroke this stretched is narrowed");
    let reach = stroke_reach(&narrowed) * stretch_bound(t);
    assert!(reach <= MAX_DEVICE_STROKE_REACH * 1.0001, "narrowed to the bound, got {reach}");
}

/// A stroke is taken as under a pixel only when it is under a pixel in
/// its widest direction: a transform that squeezes one axis and
/// stretches the other does not make a wide line a hairline.
#[test]
fn test_a_stroke_wide_along_a_stretched_axis_is_not_a_hairline() {
    let t = Transform::from_row(10.0, 0.0, 0.0, 0.01, 0.0, 0.0);
    assert!(device_scale(t) < 1.0, "the mean scale is a third");
    assert_eq!(stroke_width_at_least_a_hairline(1.0, t), 1.0);
    let turned = Transform::from_row(0.0, 2.0, -2.0, 0.0, 0.0, 0.0);
    assert!((largest_stretch(turned) - 2.0).abs() < 1e-9);
    assert_eq!(stroke_width_at_least_a_hairline(0.4, turned), 0.0);
    // A shear: determinant 1, so a mean scale of 1, while it stretches
    // the diagonal by the golden ratio.
    let sheared = Transform::from_row(1.0, 0.0, 1.0, 1.0, 0.0, 0.0);
    assert!((largest_stretch(sheared) - 1.618_034).abs() < 1e-6);
    assert_eq!(stroke_width_at_least_a_hairline(0.7, sheared), 0.7);
}

/// The clamp fires exactly where the device width crosses one pixel, and
/// nowhere else.
///
/// An earlier report's safety half, stated as a sweep rather than at a single scale:
/// *"the clamp cannot change any document whose strokes already render at
/// ≥ 1 device px."* Everything at or above the boundary must come back
/// untouched, or the option is not confined to the sub-pixel case.
#[test]
fn sub_pixel_device_width_clamps_to_hairline() {
    // A 1 pt line at a range of scales. 1.0 is the boundary: at exactly one
    // device pixel there is nothing to rescue.
    for (scale, expect_clamp) in [
        (0.297_f32, true),
        (0.593, true),
        (0.999, true),
        (1.0, false),
        (1.187, false),
        (4.0, false),
    ] {
        let t = Transform::from_scale(scale, scale);
        let got = stroke_width_at_least_a_hairline(1.0, t);
        if expect_clamp {
            assert_eq!(got, 0.0, "1 pt at scale {scale} is sub-pixel");
        } else {
            assert_eq!(got, 1.0, "1 pt at scale {scale} is already ≥ 1 px");
        }
    }
}

/// The scale is the area scale, so an anisotropic or rotated transform is
/// measured the same way the reach guard measures it.
#[test]
fn test_device_width_uses_the_transform_determinant() {
    // Rotation alone does not change a stroke's device width.
    let rot = Transform::from_row(0.0, 1.0, -1.0, 0.0, 0.0, 0.0);
    assert_eq!(stroke_width_at_least_a_hairline(1.0, rot), 1.0);

    // A 4× scale rescues a 0.3 pt line; a 2× one does not.
    assert_eq!(stroke_width_at_least_a_hairline(0.3, Transform::from_scale(4.0, 4.0)), 0.3);
    assert_eq!(stroke_width_at_least_a_hairline(0.3, Transform::from_scale(2.0, 2.0)), 0.0);
}

/// A zero width is already the thinnest renderable line and must stay
/// exactly that — the clause the whole change rests on.
#[test]
fn test_zero_width_is_left_alone() {
    assert_eq!(stroke_width_at_least_a_hairline(0.0, Transform::from_scale(1.0, 1.0)), 0.0);
    assert_eq!(stroke_width_at_least_a_hairline(0.0, Transform::from_scale(100.0, 100.0)), 0.0);
}

/// A degenerate transform must not turn a real width into a hairline
/// through a `NaN` comparison. `0.0 < 1.0` is true, so a collapsed
/// transform legitimately clamps; a `NaN` scale must not.
#[test]
fn test_non_finite_scale_leaves_the_width_alone() {
    let nan = Transform::from_scale(f32::NAN, 1.0);
    assert_eq!(stroke_width_at_least_a_hairline(2.0, nan), 2.0);
}

/// A zero-area fill takes the hairline path (§10.6.4) instead of the
/// rasteriser's fill, and a merely thin one does not; asserted through
/// the counter, since the thin fill and its hairline can paint alike.
#[test]
fn a_zero_area_fill_is_a_hairline_and_a_thin_one_is_filled() {
    use std::sync::atomic::Ordering;
    use tiny_skia::{FillRule, Paint, PathBuilder, Pixmap, Transform};

    let mut pixmap = Pixmap::new(64, 64).expect("pixmap");
    let paint = Paint::default();

    // A collinear subpath: two distinct points and back, zero width.
    let mut pb = PathBuilder::new();
    pb.move_to(10.0, 10.0);
    pb.line_to(10.0, 50.0);
    pb.line_to(10.0, 50.0);
    pb.close();
    let degenerate = pb.finish().expect("degenerate path");

    DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
    guarded_fill_path(
        &mut pixmap,
        &degenerate,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
    assert_eq!(
        DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
        1,
        "a path with zero width encloses no area and takes the hairline path, \
             not the rasteriser's fill"
    );

    // The same path under a 4096x scale: still zero area, because an
    // affine map scales area by |det|. The rejection must not depend on
    // the transform, which is why the test makes it under one.
    DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
    guarded_fill_path(
        &mut pixmap,
        &degenerate,
        &paint,
        FillRule::Winding,
        Transform::from_scale(4096.0, 1.0),
        None,
    );
    assert_eq!(
        DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
        1,
        "zero area is zero area under any affine map; the 4096x scale does not \
             make it a fill"
    );

    // 1/4096 pt wide — tiny-skia's SCALAR_NEARLY_ZERO as a user-space
    // extent. This is the case a tolerance would swallow, and under a
    // 4096x CTM it is a full device pixel of ink.
    // Written as an expression rather than a decimal literal: 1/4096 is
    // exact in binary but its decimal expansion is longer than f32 can
    // hold, so a literal would be rounded on the way in — and this test
    // is specifically about that value.
    const NEARLY_ZERO: f32 = 1.0 / 4096.0;
    let mut pb = PathBuilder::new();
    pb.move_to(10.0, 10.0);
    pb.line_to(10.0 + NEARLY_ZERO, 10.0);
    pb.line_to(10.0 + NEARLY_ZERO, 50.0);
    pb.line_to(10.0, 50.0);
    pb.close();
    let thin = pb.finish().expect("thin path");

    DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
    guarded_fill_path(
        &mut pixmap,
        &thin,
        &paint,
        FillRule::Winding,
        Transform::from_scale(4096.0, 1.0),
        None,
    );
    assert_eq!(
        DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
        0,
        "a NEAR-zero extent is not a zero extent: under a 4096x CTM this path is \
             a whole device pixel wide and is filled as it stands"
    );

    // The control: an ordinary fill is never counted, without which a
    // build that routed everything would satisfy the first assertion.
    let mut pb = PathBuilder::new();
    pb.push_rect(tiny_skia::Rect::from_xywh(4.0, 4.0, 20.0, 20.0).unwrap());
    let ordinary = pb.finish().expect("ordinary path");
    DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
    guarded_fill_path(
        &mut pixmap,
        &ordinary,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
    assert_eq!(
        DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
        0,
        "an ordinary 20x20 fill is filled, not routed to the hairline"
    );
}

/// The path of one curve, `scale` times as large as one that fits a canvas of 100.
fn curve(scale: f32) -> tiny_skia::Path {
    let mut path = tiny_skia::PathBuilder::new();
    path.move_to(10.0 * scale, 10.0 * scale);
    path.cubic_to(
        90.0 * scale,
        10.0 * scale,
        10.0 * scale,
        90.0 * scale,
        90.0 * scale,
        90.0 * scale,
    );
    path.finish().expect("a curve")
}

/// A curve whose stroke is out of the reach of an `f32` is stroked as lines, no more
/// than are bounded; any other stays as it is.
#[test]
fn test_a_stroke_too_large_for_curves_is_made_of_lines() {
    let of_width = |width: f32| tiny_skia::Stroke {
        width,
        ..tiny_skia::Stroke::default()
    };
    let identity = tiny_skia::Transform::identity();
    assert!(without_wild_curves(&curve(1.0), &of_width(3.0), identity).is_none());
    for (path, width) in [(curve(1.0), 1e8), (curve(1e6), 1.0), (curve(1e6), 1e8)] {
        let lines = without_wild_curves(&path, &of_width(width), identity).expect("lines");
        assert_eq!(lines.len(), 1 + MAX_LINES_OF_CURVE as usize);
        assert_eq!(lines.points().last(), path.points().last());
    }
    let mut many = tiny_skia::PathBuilder::new();
    for _ in 0..20_000 {
        many.push_path(&curve(1e6));
    }
    let many = many.finish().expect("curves");
    let lines = without_wild_curves(&many, &of_width(1.0), identity).expect("lines");
    assert!(lines.len() <= 20_000 + MAX_LINES_OF_CURVES as usize, "{}", lines.len());
}

/// The lines that stand for a far curve are drawn where the curve was.
#[test]
fn test_a_far_curve_is_drawn_as_near_one() {
    let draw = |path: &tiny_skia::Path, transform: tiny_skia::Transform| {
        let mut pixmap = tiny_skia::Pixmap::new(100, 100).expect("a small canvas");
        let stroke = tiny_skia::Stroke {
            width: 6.0,
            ..tiny_skia::Stroke::default()
        };
        let paint = tiny_skia::Paint::default();
        guarded_stroke_path(&mut pixmap, path, &paint, &stroke, transform, None, true);
        pixmap
    };
    let near = draw(&curve(1.0), tiny_skia::Transform::identity());
    let far = 65_536.0;
    let moved = curve(1.0)
        .transform(tiny_skia::Transform::from_translate(far, far))
        .expect("moved");
    let drawn = draw(&moved, tiny_skia::Transform::from_translate(-far, -far));
    assert!(near.pixels().iter().any(|p| p.alpha() == 255));
    let off = near.pixels().iter().zip(drawn.pixels());
    let most = off.map(|(a, b)| a.alpha().abs_diff(b.alpha())).max();
    // A tenth of a pixel may put an edge into the next of the four rows that a pixel is
    // sampled in, a quarter of its 255 levels.
    assert!(most <= Some(64), "{most:?}");
}

/// A stroke ten thousand million units wide, from a line at the edge of what is drawn or
/// near it, covers the page under any transform, cap and join and is no error.
#[test]
fn test_a_stroke_wider_than_any_page_covers_it() {
    let mut line = tiny_skia::PathBuilder::new();
    line.move_to(100.0, 100.0);
    line.line_to(100.0, 100_000_000.0);
    let line = line.finish().unwrap();
    let mut paint = tiny_skia::Paint::default();
    paint.set_color(tiny_skia::Color::BLACK);
    for line_cap in [
        tiny_skia::LineCap::Butt,
        tiny_skia::LineCap::Round,
        tiny_skia::LineCap::Square,
    ] {
        for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)] {
            let stroke = tiny_skia::Stroke {
                width: 10_000_000_000.0,
                miter_limit: 1.0,
                line_cap,
                ..tiny_skia::Stroke::default()
            };
            // The line crosses the page, which is 200 pixels a side.
            let (tx, ty) = (100.0 - 100.0 * sx, 100.0 - 200.0 * sy);
            let transform = Transform::from_row(sx, 0.0, 0.0, sy, tx, ty);
            let mut pixmap = tiny_skia::Pixmap::new(200, 200).unwrap();
            guarded_stroke_path(&mut pixmap, &line, &paint, &stroke, transform, None, true);
            let inked = pixmap
                .pixels()
                .iter()
                .filter(|px| px.alpha() == 255)
                .count();
            assert_eq!(inked, 40_000, "{line_cap:?} {sx} {sy}");
        }
    }
}
