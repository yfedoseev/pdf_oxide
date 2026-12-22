use super::*;

fn square(x: f32, y: f32, side: f32) -> tiny_skia::Path {
    let mut pb = PathBuilder::new();
    pb.push_rect(tiny_skia::Rect::from_xywh(x, y, side, side).expect("rect"));
    pb.finish().expect("path")
}

fn plate(pixmap: &Pixmap) -> Vec<u8> {
    pixmap.data().iter().step_by(4).copied().collect()
}

/// A tint-0 paint where a plate is bare leaves the plate as painting it
/// would: no ink anywhere.
#[test]
fn test_a_zero_tint_paint_over_a_bare_plate_changes_no_tint() {
    let mut skipped = Pixmap::new(40, 40).expect("pixmap");
    let id = Transform::identity();
    fill_separation(&mut skipped, &square(5.0, 5.0, 20.0), id, 0.0, FillRule::Winding, None);
    assert!(plate(&skipped).iter().all(|&v| v == 0));
    // Not painted at all: not even the paint's opaque alpha.
    assert!(skipped.data().iter().all(|&b| b == 0), "the paint was skipped");
    assert!(plate_has_no_ink_under(&skipped, &square(5.0, 5.0, 20.0), id, 0.0));
}

/// Over ink, the tint-0 paint is painted: it knocks the ink out.
#[test]
fn test_a_zero_tint_paint_over_ink_knocks_it_out() {
    let mut pixmap = Pixmap::new(40, 40).expect("pixmap");
    let id = Transform::identity();
    fill_separation(&mut pixmap, &square(0.0, 0.0, 40.0), id, 1.0, FillRule::Winding, None);
    assert!(!plate_has_no_ink_under(&pixmap, &square(5.0, 5.0, 20.0), id, 0.0));
    fill_separation(&mut pixmap, &square(5.0, 5.0, 20.0), id, 0.0, FillRule::Winding, None);
    let p = plate(&pixmap);
    assert_eq!(p[15 * 40 + 15], 0, "inside the knocked-out square");
    assert_eq!(p[35 * 40 + 35], 255, "outside it");
}

/// A stroke reaches past its path by its width: ink that far off counts
/// as under it.
#[test]
fn test_a_stroke_counts_ink_within_its_width() {
    let mut pixmap = Pixmap::new(40, 40).expect("pixmap");
    let id = Transform::identity();
    fill_separation(&mut pixmap, &square(30.0, 5.0, 4.0), id, 1.0, FillRule::Winding, None);
    let mut pb = PathBuilder::new();
    pb.move_to(20.0, 5.0);
    pb.line_to(20.0, 35.0);
    let line = pb.finish().expect("line");
    assert!(plate_has_no_ink_under(&pixmap, &line, id, 0.0), "a hairline misses it");
    assert!(!plate_has_no_ink_under(&pixmap, &line, id, 10.0), "a wide stroke reaches it");
    let mut gs = GraphicsState::new();
    gs.line_width = 20.0;
    gs.miter_limit = 1.0;
    stroke_separation(&mut pixmap, &line, id, &gs, 0.0, None);
    assert_eq!(plate(&pixmap)[10 * 40 + 30], 0, "the wide tint-0 stroke knocks the ink out");
}

/// Ink just outside the path's box, within the anti-aliased margin,
/// counts as under it.
#[test]
fn test_ink_beside_a_paint_counts_within_a_pixel_of_its_edge() {
    let mut pixmap = Pixmap::new(40, 40).expect("pixmap");
    let id = Transform::identity();
    fill_separation(&mut pixmap, &square(26.0, 5.0, 4.0), id, 1.0, FillRule::Winding, None);
    assert!(!plate_has_no_ink_under(&pixmap, &square(5.0, 5.0, 20.0), id, 0.0));
    assert!(plate_has_no_ink_under(&pixmap, &square(5.0, 5.0, 10.0), id, 0.0));
}
