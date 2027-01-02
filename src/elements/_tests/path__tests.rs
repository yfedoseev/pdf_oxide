/// Rules drawn as one path of several `m … l` subpaths come apart into
/// one line each; a single subpath and a curved path stay whole.
#[test]
fn test_a_path_of_several_straight_subpaths_comes_apart_into_its_pieces() {
    let mut grid = PathContent::line(0.0, 0.0, 100.0, 0.0);
    grid.operations = vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(100.0, 0.0),
        PathOperation::MoveTo(0.0, 20.0),
        PathOperation::LineTo(100.0, 20.0),
        PathOperation::MoveTo(50.0, 0.0),
        PathOperation::LineTo(50.0, 20.0),
    ];
    grid.bbox = Rect::new(0.0, 0.0, 100.0, 20.0);
    let pieces = grid.straight_pieces().expect("three rules");
    assert_eq!(pieces.len(), 3);
    assert!(pieces[0].is_horizontal_line(1.0) && pieces[1].is_horizontal_line(1.0));
    assert!(pieces[2].is_vertical_line(1.0));
    assert_eq!(pieces[2].bbox, Rect::new(50.0, 0.0, 0.0, 20.0));
    assert!(PathContent::line(0.0, 0.0, 10.0, 0.0)
        .straight_pieces()
        .is_none());
    let mut curved = grid.clone();
    curved
        .operations
        .push(PathOperation::CurveTo(0.0, 0.0, 1.0, 1.0, 2.0, 2.0));
    assert!(curved.straight_pieces().is_none());
    // Diagonal segments are no rules; filled quads are boxes.
    let mut hatch = grid.clone();
    hatch.operations = vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(10.0, 10.0),
        PathOperation::MoveTo(10.0, 0.0),
        PathOperation::LineTo(20.0, 10.0),
        PathOperation::MoveTo(0.0, 30.0),
        PathOperation::LineTo(40.0, 30.0),
    ];
    let rules = hatch.straight_pieces();
    assert!(rules.is_none(), "one rule is not several pieces: {rules:?}");
    let mut shading = grid.clone();
    shading.stroke_color = None;
    shading.fill_color = Some(crate::model::Color::black());
    shading.operations = vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(50.0, 0.0),
        PathOperation::LineTo(50.0, 12.0),
        PathOperation::LineTo(0.0, 12.0),
        PathOperation::ClosePath,
        PathOperation::MoveTo(60.0, 0.0),
        PathOperation::LineTo(90.0, 0.0),
        PathOperation::LineTo(90.0, 12.0),
        PathOperation::LineTo(60.0, 12.0),
        PathOperation::ClosePath,
    ];
    let boxes = shading.straight_pieces().expect("two boxes");
    assert_eq!(boxes.len(), 2);
    assert!(boxes.iter().all(|b| b.is_rectangle()));
    assert_eq!(boxes[1].bbox, Rect::new(60.0, 0.0, 30.0, 12.0));
    // A path of more segments than any table draws stays whole.
    let mut drawing = grid.clone();
    drawing.operations = (0..=MAX_STRAIGHT_PIECES)
        .map(|i| {
            if i % 2 == 0 {
                PathOperation::MoveTo(i as f32, 0.0)
            } else {
                PathOperation::LineTo(i as f32, 5.0)
            }
        })
        .collect();
    assert!(drawing.straight_pieces().is_none());
}

use super::*;

#[test]
fn test_path_content_creation() {
    let path = PathContent::new(Rect::new(0.0, 0.0, 100.0, 100.0))
        .with_stroke(Color::black())
        .with_stroke_width(2.0);

    assert!(path.has_stroke());
    assert!(!path.has_fill());
    assert_eq!(path.stroke_width, 2.0);
}

#[test]
fn test_path_from_operations() {
    let ops = vec![
        PathOperation::MoveTo(10.0, 10.0),
        PathOperation::LineTo(50.0, 10.0),
        PathOperation::LineTo(50.0, 50.0),
        PathOperation::LineTo(10.0, 50.0),
        PathOperation::ClosePath,
    ];

    let path = PathContent::from_operations(ops);

    assert_eq!(path.bbox.x, 10.0);
    assert_eq!(path.bbox.y, 10.0);
    assert_eq!(path.bbox.width, 40.0);
    assert_eq!(path.bbox.height, 40.0);
}

#[test]
fn test_path_with_fill() {
    let path =
        PathContent::new(Rect::new(0.0, 0.0, 100.0, 100.0)).with_fill(Color::new(1.0, 0.0, 0.0));

    assert!(path.has_fill());
    assert!(path.has_stroke()); // Default has stroke
}

#[test]
fn test_compute_bbox_from_rectangle() {
    let ops = vec![PathOperation::Rectangle(20.0, 30.0, 100.0, 50.0)];
    let path = PathContent::from_operations(ops);

    assert_eq!(path.bbox.x, 20.0);
    assert_eq!(path.bbox.y, 30.0);
    assert_eq!(path.bbox.width, 100.0);
    assert_eq!(path.bbox.height, 50.0);
}

// === to_points ===

/// Ground-truth cubic Bézier evaluation, used to validate flattening.
fn cubic_at(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32), t: f32) -> (f32, f32) {
    let mt = 1.0 - t;
    let x =
        mt * mt * mt * p0.0 + 3.0 * mt * mt * t * p1.0 + 3.0 * mt * t * t * p2.0 + t * t * t * p3.0;
    let y =
        mt * mt * mt * p0.1 + 3.0 * mt * mt * t * p1.1 + 3.0 * mt * t * t * p2.1 + t * t * t * p3.1;
    (x, y)
}

/// Shortest distance from a point to a polyline (min over its segments),
/// reusing the production segment-distance helper.
fn dist_to_polyline(p: (f32, f32), poly: &[(f32, f32)]) -> f32 {
    poly.windows(2)
        .map(|s| dist_point_to_segment(p, s[0], s[1]))
        .fold(f32::MAX, f32::min)
}

#[test]
fn test_to_points_straight_line_passthrough() {
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(10.0, 10.0),
        PathOperation::LineTo(100.0, 40.0),
    ]);
    let pts = path.to_points(0.5);
    assert_eq!(pts, vec![vec![(10.0, 10.0), (100.0, 40.0)]]);
}

#[test]
fn test_to_points_curve_endpoints_preserved() {
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::CurveTo(0.0, 100.0, 100.0, 100.0, 100.0, 0.0),
    ]);
    let sub = &path.to_points(0.1)[0];
    assert_eq!(sub.first().copied(), Some((0.0, 0.0)), "must start at P0");
    let last = sub.last().copied().unwrap();
    assert!(
        (last.0 - 100.0).abs() < 1e-3 && (last.1 - 0.0).abs() < 1e-3,
        "must end at P3, got {last:?}"
    );
}

#[test]
fn test_to_points_curve_within_tolerance() {
    let p0 = (0.0, 0.0);
    let p1 = (0.0, 100.0);
    let p2 = (100.0, 100.0);
    let p3 = (100.0, 0.0);
    let tol = 0.5;
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(p0.0, p0.1),
        PathOperation::CurveTo(p1.0, p1.1, p2.0, p2.1, p3.0, p3.1),
    ]);
    let poly = &path.to_points(tol)[0];
    // Every point on the true curve must lie within `tol` of the polyline.
    for i in 0..=200 {
        let t = i as f32 / 200.0;
        let truth = cubic_at(p0, p1, p2, p3, t);
        let d = dist_to_polyline(truth, poly);
        assert!(d <= tol + 1e-3, "curve point at t={t} is {d} from polyline (tol={tol})");
    }
}

#[test]
fn test_to_points_tolerance_monotonic() {
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::CurveTo(0.0, 100.0, 100.0, 100.0, 100.0, 0.0),
    ]);
    let coarse = path.to_points(10.0)[0].len();
    let fine = path.to_points(0.05)[0].len();
    assert!(
        fine >= coarse,
        "finer tolerance must not reduce point count ({fine} < {coarse})"
    );
    assert!(fine > 2, "fine flattening must densify the curve, got {fine}");
}

#[test]
fn test_to_points_rectangle_is_closed_subpath() {
    let path = PathContent::from_operations(vec![PathOperation::Rectangle(10.0, 20.0, 30.0, 40.0)]);
    let pts = path.to_points(1.0);
    assert_eq!(
        pts,
        vec![vec![
            (10.0, 20.0),
            (40.0, 20.0),
            (40.0, 60.0),
            (10.0, 60.0),
            (10.0, 20.0)
        ]]
    );
}

#[test]
fn test_to_points_segment_after_rectangle_continues_from_current_point() {
    // Per PDF §8.5.2 the current point after `re` is the rectangle's
    // lower-left; a following segment continues from there as a new subpath.
    let path = PathContent::from_operations(vec![
        PathOperation::Rectangle(0.0, 0.0, 10.0, 10.0),
        PathOperation::LineTo(20.0, 20.0),
    ]);
    let pts = path.to_points(1.0);
    assert_eq!(pts.len(), 2);
    assert_eq!(
        pts[0],
        vec![
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
            (0.0, 0.0)
        ]
    );
    assert_eq!(pts[1], vec![(0.0, 0.0), (20.0, 20.0)]);
}

#[test]
fn test_to_points_closepath_appends_start() {
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(10.0, 0.0),
        PathOperation::LineTo(10.0, 10.0),
        PathOperation::ClosePath,
    ]);
    assert_eq!(
        path.to_points(1.0),
        vec![vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 0.0)]]
    );
}

#[test]
fn test_to_points_closepath_terminates_subpath() {
    // Per §8.5.2 Table 59, `h` terminates the subpath; a following segment
    // begins a NEW subpath (seeded from the subpath start = current point),
    // rather than extending the closed loop.
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(10.0, 0.0),
        PathOperation::ClosePath,
        PathOperation::LineTo(5.0, 5.0),
    ]);
    let pts = path.to_points(1.0);
    assert_eq!(pts.len(), 2, "h must terminate the subpath");
    assert_eq!(pts[0], vec![(0.0, 0.0), (10.0, 0.0), (0.0, 0.0)]);
    assert_eq!(pts[1], vec![(0.0, 0.0), (5.0, 5.0)]);
}

#[test]
fn test_to_points_consecutive_moveto_leaves_no_vestige() {
    // Per §8.5.2 Table 59, a consecutive `m` overrides the previous one with
    // no vestige; the orphaned start point must not appear as a subpath.
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(1.0, 1.0),
        PathOperation::MoveTo(2.0, 2.0),
        PathOperation::LineTo(3.0, 3.0),
    ]);
    assert_eq!(path.to_points(1.0), vec![vec![(2.0, 2.0), (3.0, 3.0)]]);
}

#[test]
fn test_to_points_lone_moveto_is_dropped() {
    // A subpath that adds no segment paints nothing and yields no polyline.
    let path = PathContent::from_operations(vec![PathOperation::MoveTo(5.0, 5.0)]);
    assert!(path.to_points(1.0).is_empty());
}

#[test]
fn test_to_points_multiple_subpaths() {
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(1.0, 0.0),
        PathOperation::MoveTo(5.0, 5.0),
        PathOperation::LineTo(6.0, 5.0),
    ]);
    assert_eq!(
        path.to_points(1.0),
        vec![vec![(0.0, 0.0), (1.0, 0.0)], vec![(5.0, 5.0), (6.0, 5.0)]]
    );
}

#[test]
fn test_to_points_empty() {
    let path = PathContent::from_operations(vec![]);
    assert!(path.to_points(1.0).is_empty());
}

#[test]
fn test_to_points_nonpositive_tolerance_terminates() {
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::CurveTo(0.0, 100.0, 100.0, 100.0, 100.0, 0.0),
    ]);
    for tol in [0.0, -1.0, f32::NAN] {
        let pts = path.to_points(tol);
        assert_eq!(pts.len(), 1);
        let n = pts[0].len();
        assert!((2..100_000).contains(&n), "tol={tol} produced {n} points (expected bounded)");
        assert!(pts[0].iter().all(|(x, y)| x.is_finite() && y.is_finite()));
    }
}

#[test]
fn test_to_points_curve_starts_at_current_point() {
    // The curve's implicit P0 is the current point (here the LineTo endpoint),
    // not the path origin. Guards against using the wrong start point.
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(50.0, 0.0),
        PathOperation::CurveTo(60.0, 20.0, 70.0, 20.0, 80.0, 0.0),
    ]);
    let sub = &path.to_points(0.5)[0];
    assert_eq!(sub[0], (0.0, 0.0));
    assert_eq!(sub[1], (50.0, 0.0));
    // First flattened curve vertex departs from the LineTo endpoint (50,0),
    // so it must sit to its right (x > 50), never back near the origin.
    assert!(sub[2].0 > 50.0, "curve did not start at current point; sub[2]={:?}", sub[2]);
    assert!((sub.last().unwrap().0 - 80.0).abs() < 1e-3);
}

#[test]
fn test_to_points_degenerate_curve() {
    // All control points coincide: a zero-length curve must not subdivide forever.
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(5.0, 5.0),
        PathOperation::CurveTo(5.0, 5.0, 5.0, 5.0, 5.0, 5.0),
    ]);
    let sub = &path.to_points(0.1)[0];
    assert!(sub.len() < 10, "degenerate curve over-subdivided: {} points", sub.len());
    assert!(sub.iter().all(|&p| p == (5.0, 5.0)));
}

/// A curve is divided into no more than 4,096 pieces, however wide it is.
#[test]
fn test_to_points_divides_a_vast_curve_into_a_bounded_number_of_pieces() {
    let path = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::CurveTo(0.0, 1e30, 1e30, 1e30, 1e30, 0.0),
    ]);
    assert_eq!(path.to_points(1e-3)[0].len(), 4097);
}

/// One whose control points are no numbers is its end point alone.
#[test]
fn test_to_points_draws_a_curve_without_numbers_as_its_chord() {
    for odd in [f32::NAN, f32::INFINITY] {
        let path = PathContent::from_operations(vec![
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::CurveTo(odd, 1.0, 2.0, odd, 3.0, 0.0),
        ]);
        assert_eq!(path.to_points(0.1), [vec![(0.0, 0.0), (3.0, 0.0)]]);
    }
}

/// All curves of a path together are divided into a bounded number of points; those past
/// it are drawn as their chords.
#[test]
fn test_to_points_bounds_the_points_of_all_curves_of_a_path() {
    let curves = 400_usize;
    let mut operations = vec![PathOperation::MoveTo(0.0, 0.0)];
    for _ in 0..curves {
        operations.push(PathOperation::CurveTo(0.0, 1e30, 1e30, 1e30, 1e30, 0.0));
    }
    let points = PathContent::from_operations(operations).to_points(1e-3);
    let divided = MAX_FLATTENED_POINTS / 4096;
    assert_eq!(points[0].len(), 1 + divided * 4096 + (curves - divided));
}
