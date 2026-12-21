use super::rect_covers_plate;
use tiny_skia::{PathBuilder, Rect};

fn rect(l: f32, t: f32, r: f32, b: f32) -> tiny_skia::Path {
    PathBuilder::from_rect(Rect::from_ltrb(l, t, r, b).unwrap())
}

/// A rectangle at or past every edge of the plate covers it; one short of
/// an edge, a rotated square or two rectangles do not.
#[test]
fn test_only_a_rectangle_over_the_whole_plate_counts_as_covering_it() {
    assert!(rect_covers_plate(&rect(0.0, 0.0, 612.0, 792.0), 612, 792));
    assert!(rect_covers_plate(&rect(-5.0, -5.0, 700.0, 900.0), 612, 792));
    assert!(!rect_covers_plate(&rect(0.0, 0.0, 611.5, 792.0), 612, 792));
    assert!(!rect_covers_plate(&rect(1.0, 0.0, 612.0, 792.0), 612, 792));

    let mut diamond = PathBuilder::new();
    diamond.move_to(306.0, -500.0);
    diamond.line_to(1200.0, 396.0);
    diamond.line_to(306.0, 1300.0);
    diamond.line_to(-600.0, 396.0);
    diamond.close();
    assert!(!rect_covers_plate(&diamond.finish().unwrap(), 612, 792));

    let mut two = PathBuilder::new();
    two.push_rect(Rect::from_ltrb(0.0, 0.0, 612.0, 400.0).unwrap());
    two.push_rect(Rect::from_ltrb(0.0, 400.0, 612.0, 792.0).unwrap());
    assert!(!rect_covers_plate(&two.finish().unwrap(), 612, 792));
}
