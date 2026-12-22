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
