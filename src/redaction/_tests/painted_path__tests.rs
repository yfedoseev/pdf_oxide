use super::*;

fn path_of(points: &[(f32, f32)], is_closed: bool) -> DevicePath {
    let mut path = DevicePath::default();
    path.begin(points[0]);
    for &point in &points[1..] {
        path.go_to(point);
    }
    if is_closed {
        path.close();
    }
    path
}

/// Two lines that meet at 60 degrees reach twice half the width (§8.4.3.5), a
/// right angle the square root of two, and a join over the limit no farther
/// than the sides.
#[test]
fn test_a_join_reaches_as_far_as_its_angle_says() {
    let near = |a: f32, b: f32| (a - b).abs() < 0.001;
    let identity = Matrix::identity();
    let sixty = path_of(&[(100.0, 0.0), (0.0, 0.0), (50.0, 86.602_54)], false);
    assert!(near(sixty.sharpest_join(&identity, 10.0), 2.0));
    assert!(near(sixty.sharpest_join(&identity, 1.9), 1.0));
    let right = [(0.0, 0.0), (100.0, 0.0), (100.0, 50.0)];
    assert!(near(
        path_of(&right, false).sharpest_join(&identity, 10.0),
        std::f32::consts::SQRT_2
    ));
    // Closing it adds the two joins at its ends, one of 26.57 degrees.
    assert!(near(path_of(&right, true).sharpest_join(&identity, 10.0), 4.352_5));
    // The angle is that of user space, where the pen is round.
    let squeezed = Matrix {
        a: 2.0,
        ..Matrix::identity()
    };
    let turn = path_of(&[(200.0, 0.0), (0.0, 0.0), (100.0, 86.602_54)], false);
    assert!(near(turn.sharpest_join(&squeezed, 10.0), 2.0));
    // The same corner through a matrix that shears, whatever its signs.
    for (b, c) in [
        (0.5, 0.25),
        (-0.5, 0.25),
        (0.5, -0.25),
        (0.0, 1.0),
        (1.0, 0.0),
    ] {
        let sheared = Matrix {
            b,
            c,
            ..Matrix::identity()
        };
        let corner = [(100.0, 0.0), (0.0, 0.0), (50.0, 86.602_54)].map(|(x, y)| {
            let p = sheared.transform_point(x, y);
            (p.x, p.y)
        });
        let join = path_of(&corner, false).sharpest_join(&sheared, 10.0);
        assert!(near(join, 2.0), "{b} {c}: {join}");
    }
}

/// Lines in one path that do not touch have no join.
#[test]
fn test_separate_lines_have_no_join() {
    let mut rules = path_of(&[(0.0, 80.0), (300.0, 80.0)], false);
    rules.begin((0.0, 91.0));
    rules.go_to((300.0, 91.0));
    assert_eq!(rules.sharpest_join(&Matrix::identity(), 10.0), 1.0);
}

/// An angle that cannot be told counts as the sharpest the limit allows.
#[test]
fn test_an_angle_of_rounding_counts_as_the_limit() {
    let points = [(0.0, 0.0), (90_000.0, 0.0), (90_000.0, 0.01), (0.0, 50.0)];
    let path = path_of(&points, false);
    assert_eq!(path.sharpest_join(&Matrix::identity(), 10.0), 10.0);
    let flat = Matrix {
        d: 0.0,
        ..Matrix::identity()
    };
    let corner = path_of(&[(0.0, 0.0), (9.0, 0.0), (9.0, 9.0)], false);
    assert_eq!(corner.sharpest_join(&flat, 10.0), 10.0);
}

/// The numbers of a map are large and moved back to the page: rounding must not
/// make a join look sharper than the limit, beveled and short.
#[test]
fn test_a_join_near_the_limit_keeps_its_tip_whatever_the_rounding() {
    let moved = Matrix {
        e: -1_000_000.0,
        f: -1_000_000.0,
        ..Matrix::identity()
    };
    let corner = [
        (1_000_101.94, 1_000_101.6),
        (1_000_105.0, 1_000_105.0),
        (1_000_101.6, 1_000_102.5),
    ];
    let mapped = corner.map(|(x, y)| {
        let p = moved.transform_point(x, y);
        (p.x, p.y)
    });
    assert!(path_of(&mapped, false).sharpest_join(&moved, 10.0) > 9.0);
    // Two points so near that they are one after the move.
    let one = [(40.0, 105.0), (85.0, 105.0), (85.0, 105.0), (40.0, 105.0)];
    assert_eq!(path_of(&one[..3], false).sharpest_join(&moved, 10.0), 10.0);
    let twice = [(40.0, 105.0), (85.0, 105.0), (85.0, 105.0), (85.0, 40.0)];
    let square = path_of(&twice, false).sharpest_join(&Matrix::identity(), 10.0);
    assert!(square < 1.415, "a point given twice makes no tip: {square}");
    let short = [(100.0, 600.0), (500.0, 600.0), (499.998_66, 600.000_27)];
    assert!(path_of(&short, false).sharpest_join(&Matrix::identity(), 10.0) > 9.0);
}

/// A thin bar drawn through a matrix that stretches one axis is a box still.
#[test]
fn test_the_corners_of_a_stretched_box_stay_square() {
    let stretched = Matrix {
        a: 500.0,
        d: 5.0,
        e: 60.0,
        f: 700.0,
        ..Matrix::identity()
    };
    let bar = path_of(&[(60.0, 700.0), (560.0, 700.0), (560.0, 705.0), (60.0, 705.0)], true);
    assert!(bar.sharpest_join(&stretched, 10.0) < 1.5);
}

/// Dashes and gaps take turns (§8.4.3.6); an odd number of them is gone through
/// twice.
#[test]
fn test_a_dash_array_leaves_gaps_where_a_gap_has_a_length() {
    for (dashes, has_gaps) in [
        (&[][..], false),
        (&[0.0], false),
        (&[1.0, 0.0], false),
        (&[3.0], true),
        (&[3.0, 2.0], true),
        (&[3.0, 0.0, 1.0], true),
        (&[3.0, f32::NAN], true),
        (&[f32::NAN, 0.0], true),
    ] {
        assert_eq!(Pen::leaves_gaps(dashes.iter().copied()), has_gaps, "{dashes:?}");
    }
}

/// The next segment after `h` begins where the closed subpath did (§8.5.2.1).
#[test]
fn test_a_line_after_a_closed_subpath_begins_at_its_start() {
    let mut path = path_of(&[(1.0, 2.0), (5.0, 2.0), (5.0, 6.0)], true);
    path.go_to((9.0, 9.0));
    assert_eq!(path.points()[3..], [(1.0, 2.0), (9.0, 9.0)]);
    assert_eq!(path.subpaths.len(), 2);
}

/// A box keeps the edge near the page however far away the other one is.
#[test]
fn test_a_box_far_beyond_the_page_keeps_its_near_edge() {
    let line = Area::around(&[(-1.0e10, 120.0), (130.0, 120.0)]).unwrap();
    assert_eq!(line.x1, 130.0);
    let region = Area::around(&[(100.0, 100.0), (150.0, 150.0)]).unwrap();
    assert!(line.meets(region));
    assert!(line.grown(f32::MAX).meets(region));
    assert_eq!(Area::around(&[(0.0, f32::NAN)]), None);
}

/// A box is four corners, one after the other along its sides, begun anywhere
/// and in either direction; the first may be given again at the end.
#[test]
fn test_a_box_is_four_corners_along_its_sides() {
    let is_box = |points: &[(f32, f32)]| path_of(points, false).is_upright_box();
    let corners = [(0.0, 0.0), (9.0, 0.0), (9.0, 5.0), (0.0, 5.0)];
    for start in 0..4 {
        let mut turned = corners;
        turned.rotate_left(start);
        assert!(is_box(&turned), "{turned:?}");
        assert!(is_box(&[&turned[..], &turned[..1]].concat()));
        turned.reverse();
        assert!(is_box(&turned), "{turned:?}");
        // One corner out of place, along either axis, is no box.
        for corner in 0..4 {
            for (dx, dy) in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let mut bent = corners;
                bent[corner].0 += dx;
                bent[corner].1 += dy;
                assert!(!is_box(&bent), "{bent:?}");
            }
        }
    }
    let [a, b, c, d] = corners;
    assert!(!is_box(&[a, c, b, d]), "crossed");
    assert!(!is_box(&[a, b, c]));
    assert!(!is_box(&[a, b, c, d, (1.0, 0.0)]), "it does not end where it began");
    assert!(!is_box(&[a, b, c, d, (0.0, 1.0)]));
    assert!(!is_box(&[a, b, c, d, a, b]));
    assert!(is_box(&[a, (9.0, 0.009), c, d]), "within the rounding");
    let mut two = path_of(&corners, true);
    two.begin(a);
    assert!(!two.is_upright_box());
}

/// Boxes that share an edge have no point inside both, but share the edge.
#[test]
fn test_what_two_boxes_share() {
    let area = |x0, y0, x1, y1| Area { x0, y0, x1, y1 };
    let middle = area(10.0, 10.0, 20.0, 20.0);
    for (other, meets, shared) in [
        (area(15.0, 15.0, 30.0, 30.0), true, Some(area(15.0, 15.0, 20.0, 20.0))),
        (area(20.0, 10.0, 30.0, 20.0), false, Some(area(20.0, 10.0, 20.0, 20.0))),
        (area(0.0, 10.0, 10.0, 20.0), false, Some(area(10.0, 10.0, 10.0, 20.0))),
        (area(10.0, 20.0, 20.0, 30.0), false, Some(area(10.0, 20.0, 20.0, 20.0))),
        (area(10.0, 0.0, 20.0, 10.0), false, Some(area(10.0, 10.0, 20.0, 10.0))),
        (area(21.0, 10.0, 30.0, 20.0), false, None),
        (area(10.0, 21.0, 20.0, 30.0), false, None),
    ] {
        assert_eq!(middle.meets(other), meets, "{other:?}");
        assert_eq!(middle.overlap(other), shared, "{other:?}");
    }
    assert!(middle.covers(middle));
    for past in [
        area(9.0, 10.0, 20.0, 20.0),
        area(10.0, 9.0, 20.0, 20.0),
        area(10.0, 10.0, 21.0, 20.0),
        area(10.0, 10.0, 20.0, 21.0),
    ] {
        assert!(!middle.covers(past), "{past:?}");
        assert!(past.covers(middle), "{past:?}");
    }
    let unordered = Area::around(&[(5.0, 6.0), (1.0, 9.0), (7.0, 2.0)]);
    assert_eq!(unordered, Some(area(1.0, 2.0, 7.0, 9.0)));
}

/// Four corners that are a box along one pair of sides only.
#[test]
fn test_a_bent_box_is_no_box_whichever_side_comes_first() {
    let corners = [(0.0, 0.0), (9.0, 0.0), (9.0, 5.0), (0.0, 5.0)];
    for start in 0..4 {
        for corner in 0..4 {
            for (dx, dy) in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let mut bent = corners;
                bent[corner].0 += dx;
                bent[corner].1 += dy;
                bent.rotate_left(start);
                assert!(!path_of(&bent, false).is_upright_box(), "{bent:?}");
            }
        }
    }
}

/// The matrix `[3 0; 4 5]` lengthens by the square roots of 5 and 45.
#[test]
fn test_the_scales_of_a_matrix_are_its_singular_values() {
    let sheared = Matrix {
        a: 3.0,
        b: 4.0,
        c: 0.0,
        d: 5.0,
        ..Matrix::identity()
    };
    let (least, most) = scales(&sheared);
    assert!((least - 5f32.sqrt()).abs() < 1e-4, "{least}");
    assert!((most - 45f32.sqrt()).abs() < 1e-4, "{most}");
    // Those of `[1 2; 3 4]`: their squares sum to 30, their product is 2.
    let plain = Matrix {
        a: 1.0,
        b: 2.0,
        c: 3.0,
        d: 4.0,
        ..Matrix::identity()
    };
    let (least, most) = scales(&plain);
    assert!((least * most - 2.0).abs() < 1e-4, "{least} {most}");
    assert!((least.hypot(most) - 30f32.sqrt()).abs() < 1e-4, "{least} {most}");
    let path = path_of(&[(0.0, 0.0), (9.0, 0.0)], false);
    let pen = Pen {
        width: 4.0,
        ..Pen::default()
    };
    let half = 2.0 * 45f32.sqrt();
    assert!((pen.reach(&sheared, &path) - half * SQUARE_CORNER).abs() < 1e-3);
    assert!((pen.reach_around_text(&sheared) - half * SQUARE_CORNER).abs() < 1e-3);
}
