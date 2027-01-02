use super::*;
use tiny_skia::Rect;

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

/// What `path` clips to after `enclosing`, and the product of the two coverages.
fn clipped(paths: [&tiny_skia::Path; 2], side: u32) -> [Vec<u8>; 2] {
    let coverage = paths.map(|path| {
        let mut mask = Mask::new(side, side).unwrap();
        mask.fill_path(path, FillRule::EvenOdd, true, Transform::identity());
        mask
    });
    let product = coverage[0].data().iter().zip(coverage[1].data());
    let product = product.map(|(&a, &b)| (u32::from(a) * u32::from(b) / 255) as u8);
    let mut clips = ClipStack::new(Some(Arc::new(coverage[0].clone())));
    apply_separation_clip(
        &mut Some((paths[1].clone(), FillRule::EvenOdd)),
        &mut clips,
        1,
        side,
        side,
        Transform::identity(),
        &GraphicsStateStack::new(),
    );
    [clips.mask().unwrap().data().to_vec(), product.collect()]
}

/// A clip within a clip is the product of both wherever its path lies: inside the plate,
/// over its edges, around it or off it, with edges between pixels.
#[test]
fn test_a_clip_within_a_clip_is_the_product_of_both() {
    let enclosing = PathBuilder::from_circle(30.3, 31.7, 25.4).unwrap();
    let inner = [
        rect(10.25, 20.5, 40.75, 30.1),
        rect(-20.5, -3.3, 31.4, 90.0),
        rect(-9.0, -9.0, 99.0, 63.5),
        rect(200.0, 10.0, 230.0, 20.0),
        PathBuilder::from_circle(50.2, 11.9, 20.0).unwrap(),
    ];
    for path in &inner {
        let [clip, product] = clipped([&enclosing, path], 64);
        assert!(clip == product, "{:?}", path.bounds());
    }
}
