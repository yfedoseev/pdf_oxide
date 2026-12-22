use super::*;

/// Shoelace area (absolute) — order-independent invariant for the
/// clip tests (comparing raw vertex lists is representation-fragile).
fn area(poly: &[Point]) -> f32 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        s += a.x * b.y - b.x * a.y;
    }
    (s / 2.0).abs()
}

fn rect_poly(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Point> {
    vec![
        Point::new(x0, y0),
        Point::new(x1, y0),
        Point::new(x1, y1),
        Point::new(x0, y1),
    ]
}

#[test]
fn polygon_bbox_basic_and_empty() {
    assert!(polygon_bbox(&[]).is_none());
    let b = polygon_bbox(&[
        Point::new(3.0, 9.0),
        Point::new(-1.0, 2.0),
        Point::new(5.0, 4.0),
    ])
    .unwrap();
    assert!((b.left() - -1.0).abs() < 1e-6);
    assert!((b.top() - 2.0).abs() < 1e-6);
    assert!((b.right() - 5.0).abs() < 1e-6);
    assert!((b.bottom() - 9.0).abs() < 1e-6);
}

#[test]
fn fully_inside_is_area_preserving() {
    let subj = rect_poly(2.0, 2.0, 8.0, 8.0); // area 36
    let clip = Rect::from_points(0.0, 0.0, 20.0, 20.0);
    let out = clip_polygon_to_rect(&subj, &clip);
    assert!(!out.is_empty());
    assert!((area(&out) - 36.0).abs() < 1e-3);
}

#[test]
fn fully_outside_is_empty() {
    let subj = rect_poly(100.0, 100.0, 110.0, 110.0);
    let clip = Rect::from_points(0.0, 0.0, 10.0, 10.0);
    assert!(clip_polygon_to_rect(&subj, &clip).is_empty());
}

#[test]
fn straddling_one_corner_clips_to_overlap() {
    // subject (0..10,0..10) area 100; clip (5..20,5..20).
    // Overlap is (5..10,5..10) → area 25.
    let subj = rect_poly(0.0, 0.0, 10.0, 10.0);
    let clip = Rect::from_points(5.0, 5.0, 20.0, 20.0);
    let out = clip_polygon_to_rect(&subj, &clip);
    assert!(!out.is_empty());
    assert!((area(&out) - 25.0).abs() < 1e-3);
    let bb = polygon_bbox(&out).unwrap();
    assert!((bb.left() - 5.0).abs() < 1e-3);
    assert!((bb.top() - 5.0).abs() < 1e-3);
    assert!((bb.right() - 10.0).abs() < 1e-3);
    assert!((bb.bottom() - 10.0).abs() < 1e-3);
}

#[test]
fn clip_smaller_than_subject_yields_clip_area() {
    // clip fully inside subject → result is the clip rectangle.
    let subj = rect_poly(0.0, 0.0, 100.0, 100.0);
    let clip = Rect::from_points(40.0, 40.0, 60.0, 70.0); // 20 x 30 = 600
    let out = clip_polygon_to_rect(&subj, &clip);
    assert!((area(&out) - 600.0).abs() < 1e-2);
}

#[test]
fn triangle_clipped_by_rect() {
    // Right triangle (0,0)-(10,0)-(0,10), area 50. Clip to
    // (0,0)-(5,5): overlap is the pentagon under the hypotenuse
    // within the 5x5 box. Hypotenuse y = 10 - x; inside the box the
    // cut runs (5,5)-(0,5)... area = 25 - small corner triangle
    // above line x+y=10 within box (none, since max x+y in box =10
    // only at (5,5)). So full 25.
    let tri = vec![
        Point::new(0.0, 0.0),
        Point::new(10.0, 0.0),
        Point::new(0.0, 10.0),
    ];
    let clip = Rect::from_points(0.0, 0.0, 5.0, 5.0);
    let out = clip_polygon_to_rect(&tri, &clip);
    assert!((area(&out) - 25.0).abs() < 1e-3);
}

#[test]
fn degenerate_inputs_are_empty() {
    let clip = Rect::from_points(0.0, 0.0, 10.0, 10.0);
    assert!(clip_polygon_to_rect(&[], &clip).is_empty());
    assert!(clip_polygon_to_rect(&[Point::new(1.0, 1.0)], &clip).is_empty());
    assert!(clip_polygon_to_rect(&[Point::new(1.0, 1.0), Point::new(2.0, 2.0)], &clip).is_empty());
    // zero-area clip
    let zclip = Rect::from_points(5.0, 5.0, 5.0, 5.0);
    assert!(clip_polygon_to_rect(&rect_poly(0.0, 0.0, 10.0, 10.0), &zclip).is_empty());
}

#[test]
fn non_finite_does_not_panic() {
    let clip = Rect::from_points(0.0, 0.0, 10.0, 10.0);
    let subj = vec![
        Point::new(f32::NAN, 0.0),
        Point::new(10.0, f32::INFINITY),
        Point::new(0.0, 10.0),
    ];
    let _ = clip_polygon_to_rect(&subj, &clip);
    let _ = polygon_bbox(&subj);
}
