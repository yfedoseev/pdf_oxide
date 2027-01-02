use super::*;

#[test]
fn test_point_creation() {
    let p = Point::new(10.0, 20.0);
    assert_eq!(p.x, 10.0);
    assert_eq!(p.y, 20.0);
}

#[test]
fn test_rect_creation() {
    let r = Rect::new(5.0, 10.0, 100.0, 50.0);
    assert_eq!(r.x, 5.0);
    assert_eq!(r.y, 10.0);
    assert_eq!(r.width, 100.0);
    assert_eq!(r.height, 50.0);
}

#[test]
fn test_rect_from_points() {
    let r = Rect::from_points(10.0, 20.0, 110.0, 70.0);
    assert_eq!(r.x, 10.0);
    assert_eq!(r.y, 20.0);
    assert_eq!(r.width, 100.0);
    assert_eq!(r.height, 50.0);
}

#[test]
fn test_rect_edges() {
    let r = Rect::new(10.0, 20.0, 100.0, 50.0);
    assert_eq!(r.left(), 10.0);
    assert_eq!(r.right(), 110.0);
    assert_eq!(r.top(), 20.0);
    assert_eq!(r.bottom(), 70.0);
}

#[test]
fn test_rect_center() {
    let r = Rect::new(0.0, 0.0, 100.0, 50.0);
    let center = r.center();
    assert_eq!(center.x, 50.0);
    assert_eq!(center.y, 25.0);
}

#[test]
fn test_rect_intersects() {
    let r1 = Rect::new(0.0, 0.0, 100.0, 100.0);
    let r2 = Rect::new(50.0, 50.0, 100.0, 100.0);
    let r3 = Rect::new(200.0, 200.0, 100.0, 100.0);

    assert!(r1.intersects(&r2));
    assert!(r2.intersects(&r1));
    assert!(!r1.intersects(&r3));
    assert!(!r3.intersects(&r1));
}

#[test]
fn test_rect_contains_point() {
    let r = Rect::new(0.0, 0.0, 100.0, 100.0);
    let p1 = Point::new(50.0, 50.0);
    let p2 = Point::new(150.0, 150.0);
    let p3 = Point::new(0.0, 0.0); // Edge case: top-left corner
    let p4 = Point::new(100.0, 100.0); // Edge case: bottom-right corner

    assert!(r.contains_point(&p1));
    assert!(!r.contains_point(&p2));
    assert!(r.contains_point(&p3));
    assert!(r.contains_point(&p4));
}

#[test]
fn test_rect_union() {
    let r1 = Rect::new(0.0, 0.0, 50.0, 50.0);
    let r2 = Rect::new(25.0, 25.0, 50.0, 50.0);
    let union = r1.union(&r2);

    assert_eq!(union.x, 0.0);
    assert_eq!(union.y, 0.0);
    assert_eq!(union.right(), 75.0);
    assert_eq!(union.bottom(), 75.0);
}

#[test]
fn test_rect_area() {
    let r = Rect::new(0.0, 0.0, 100.0, 50.0);
    assert_eq!(r.area(), 5000.0);
}

#[test]
fn test_euclidean_distance() {
    let p1 = Point::new(0.0, 0.0);
    let p2 = Point::new(3.0, 4.0);
    assert_eq!(euclidean_distance(&p1, &p2), 5.0);

    let p3 = Point::new(1.0, 1.0);
    let p4 = Point::new(1.0, 1.0);
    assert_eq!(euclidean_distance(&p3, &p4), 0.0);
}

/// Rectangles found in the tree are those a walk over all of them finds: with edges in
/// common, without a size, with a negative one, and with edges that are no numbers.
#[test]
fn test_a_tree_of_rectangles_finds_what_a_walk_over_them_does() {
    let mut state = 12_345u32;
    let mut next = move |n: u32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) % n
    };
    let mut rect = move || {
        let mut value = |n: u32| match next(40) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            _ => next(n) as f32,
        };
        Rect {
            x: value(30),
            y: value(30),
            width: value(5) - 1.0,
            height: value(5) - 1.0,
        }
    };
    let mut found = [0usize; 2];
    for len in [0, 1, 8, 9, 17, 64, 300] {
        let rects: Vec<Rect> = (0..len).map(|_| rect()).collect();
        let tree = RectTree::new(rects.clone());
        for _ in 0..2_000 {
            let probe = rect();
            let expected = rects.iter().any(|r| r.intersects(&probe));
            assert_eq!(tree.intersects(&probe), expected, "{probe:?} among {len}");
            found[usize::from(expected)] += 1;
        }
    }
    assert!(found.iter().all(|&n| n > 1_000), "{found:?}");
}

/// Two rectangles that only touch do not intersect, in the tree as out of it.
#[test]
fn test_a_tree_of_rectangles_tells_touching_from_crossing() {
    let lines = (0..1_000).map(|i| Rect::new(10.0, i as f32, 5.0, 0.5));
    let tree = RectTree::new(lines.collect());
    for (probe, crosses) in [
        (Rect::new(12.0, 499.75, 1.0, 0.5), true),
        (Rect::new(14.5, 999.25, 1.0, 1.0), true),
        (Rect::new(12.0, 499.625, 1.0, 0.25), false),
        (Rect::new(15.0, 0.0, 5.0, 1_000.0), false),
        (Rect::new(0.0, 1_000.0, 100.0, 50.0), false),
    ] {
        assert_eq!(tree.intersects(&probe), crosses, "{probe:?}");
    }
}
