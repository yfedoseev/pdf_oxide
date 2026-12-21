use super::*;

fn covered(mask: &tiny_skia::Mask, x: u32, y: u32) -> bool {
    mask.data()[(y * mask.width() + x) as usize] > 127
}

/// The `/Extend` slab of an axial shading is bounded by lines
/// perpendicular to the axis in shading space; a matrix that scales the
/// axes unevenly turns them into slanted lines on the page.
#[test]
fn test_axial_extend_slab_is_perpendicular_in_shading_space() {
    let pixmap = Pixmap::new(200, 100).unwrap();
    // The unit square drawn 200 x 100; pixel (x, y) is shading (x/200, y/100).
    let transform = Transform::from_row(200.0, 0.0, 0.0, 100.0, 0.0, 0.0);
    let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
    let p1 = tiny_skia::Point { x: 0.5, y: 0.5 };
    // Start extended, end not. Here t' = sx + sy, so t' <= 1 is inside.
    let AxialSlab::Clip(mask) =
        build_axial_extend_clip(&pixmap, transform, p0, p1, true, false, None)
    else {
        panic!("the slab must be built");
    };
    // (0.45, 0.45): t' = 0.9.
    assert!(covered(&mask, 90, 45));
    // (0.55, 0.55): t' = 1.1.
    assert!(!covered(&mask, 110, 55));
    // (0.9, 0.01): t' = 0.91, inside; its device-space projection onto the
    // mapped axis is 1.44, which is what the old slab cut at.
    assert!(covered(&mask, 180, 1));
    // (0.2, 0.95): t' = 1.15.
    assert!(!covered(&mask, 40, 95));
}

#[test]
fn test_axial_extend_slab_without_an_inverse_matrix_is_not_built() {
    let pixmap = Pixmap::new(10, 10).unwrap();
    let singular = Transform::from_row(1.0, 0.0, 1.0, 0.0, 0.0, 0.0);
    let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
    let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
    assert!(matches!(
        build_axial_extend_clip(&pixmap, singular, p0, p1, true, false, None),
        AxialSlab::Unbuildable
    ));
}

#[test]
fn test_axial_extend_slab_with_a_near_singular_matrix_is_unbuildable() {
    let pixmap = Pixmap::new(10, 10).unwrap();
    let tiny = Transform::from_row(1.0e-30, 0.0, 0.0, 1.0e-30, 0.0, 0.0);
    let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
    let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
    assert!(matches!(
        build_axial_extend_clip(&pixmap, tiny, p0, p1, false, false, None),
        AxialSlab::Unbuildable
    ));
}

#[test]
fn test_axial_extend_slab_with_non_finite_coordinates_is_unbuildable() {
    let pixmap = Pixmap::new(10, 10).unwrap();
    let p0 = tiny_skia::Point {
        x: f32::NAN,
        y: 0.0,
    };
    let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
    assert!(matches!(
        build_axial_extend_clip(&pixmap, Transform::identity(), p0, p1, true, false, None),
        AxialSlab::Unbuildable
    ));
}

#[test]
fn test_axial_extend_slab_is_not_needed_when_both_ends_extend() {
    let pixmap = Pixmap::new(10, 10).unwrap();
    let tiny = Transform::from_row(1.0e-30, 0.0, 0.0, 1.0e-30, 0.0, 0.0);
    let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
    let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
    assert!(matches!(
        build_axial_extend_clip(&pixmap, tiny, p0, p1, true, true, None),
        AxialSlab::NotNeeded
    ));
}
