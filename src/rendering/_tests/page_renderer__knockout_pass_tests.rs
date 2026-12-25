use super::*;

fn solid(pixmap: &mut Pixmap, r: PixelRect, rgba: [u8; 4]) {
    let w = pixmap.width();
    let data = pixmap.data_mut();
    for y in r.y0..r.y1 {
        for x in r.x0..r.x1 {
            let i = ((y * w + x) * 4) as usize;
            data[i..i + 4].copy_from_slice(&rgba);
        }
    }
}

/// Two overlapping elements: each composites against the backdrop, the
/// later wins where they overlap, and the first is set back to the
/// backdrop before the second is painted.
#[test]
fn test_each_knockout_element_starts_from_the_backdrop() {
    let mut pixmap = Pixmap::new(10, 10).expect("pixmap");
    let mut pass = KnockoutPass::new(&pixmap, None, false);
    let first = PixelRect {
        x0: 0,
        y0: 0,
        x1: 6,
        y1: 6,
    };
    let second = PixelRect {
        x0: 4,
        y0: 4,
        x1: 10,
        y1: 10,
    };
    pass.begin_element(first, None, &mut pixmap, None);
    solid(&mut pixmap, first, [255, 0, 0, 255]);
    pass.take_element(&pixmap, None);
    pass.begin_element(second, None, &mut pixmap, None);
    assert_eq!(&pixmap.data()[0..4], &[0, 0, 0, 0], "the first element is set back");
    solid(&mut pixmap, second, [0, 0, 255, 255]);
    pass.finish(&mut pixmap, None);
    let at = |x: u32, y: u32| {
        let i = ((y * 10 + x) * 4) as usize;
        pixmap.data()[i..i + 4].to_vec()
    };
    assert_eq!(at(1, 1), vec![255, 0, 0, 255]);
    assert_eq!(at(5, 5), vec![0, 0, 255, 255], "the later element wins");
    assert_eq!(at(9, 9), vec![0, 0, 255, 255]);
    assert_eq!(at(9, 0), vec![0, 0, 0, 0], "untouched");
}

/// A later element replaces the earlier in proportion to its shape: a
/// half-covered pixel keeps half of what the earlier element left.
#[test]
fn test_a_knockout_element_replaces_in_proportion_to_its_shape() {
    let mut pixmap = Pixmap::new(4, 1).expect("pixmap");
    let whole = PixelRect {
        x0: 0,
        y0: 0,
        x1: 4,
        y1: 1,
    };
    let mut pass = KnockoutPass::new(&pixmap, None, false);
    pass.begin_element(whole, None, &mut pixmap, None);
    solid(&mut pixmap, whole, [200, 0, 0, 255]);
    pass.take_element(&pixmap, None);
    // The second element paints blue over the backdrop: full shape at
    // pixel 0, half at pixel 1, none at pixel 2.
    pass.begin_element(whole, Some((whole, vec![255, 128, 0, 0])), &mut pixmap, None);
    let blue_full = [0u8, 0, 255, 255];
    let blue_half = [0u8, 0, 128, 128];
    pixmap.data_mut()[0..4].copy_from_slice(&blue_full);
    pixmap.data_mut()[4..8].copy_from_slice(&blue_half);
    pass.finish(&mut pixmap, None);
    let at = |x: usize| pixmap.data()[x * 4..x * 4 + 4].to_vec();
    assert_eq!(at(0), vec![0, 0, 255, 255], "whole shape replaces");
    assert_eq!(at(2), vec![200, 0, 0, 255], "no shape leaves the earlier");
    // Half shape: post + (1 - 128/255)(prev - backdrop) = blue_half + ~half red.
    let mixed = at(1);
    assert!((i32::from(mixed[0]) - 100).abs() <= 2, "{mixed:?}");
    assert!(mixed[0] > 0 && mixed[2] > 0, "{mixed:?}");
}

/// A path element's shape is its fill coverage through the clip, scaled
/// by the alpha constant when `/AIS` makes it shape; text has none.
#[test]
fn test_a_path_elements_shape_is_its_coverage_scaled_by_ais() {
    let pixmap = Pixmap::new(8, 8).expect("pixmap");
    let mut path = PathBuilder::new();
    path.push_rect(tiny_skia::Rect::from_xywh(2.0, 2.0, 4.0, 4.0).expect("rect"));
    let mut gs = GraphicsState::new();
    gs.fill_alpha = 0.5;
    let whole = PixelRect {
        x0: 0,
        y0: 0,
        x1: 8,
        y1: 8,
    };
    let t = Transform::identity();
    let shape = |gs: &GraphicsState, op: &Operator, budget: u64| {
        knockout_element_coverage(op, &path, gs, t, None, &pixmap, whole, budget, false)
    };
    let plain = shape(&gs, &Operator::Fill, u64::MAX).expect("shape").1;
    assert_eq!(plain[3 * 8 + 3], 255, "opacity is not shape");
    assert_eq!(plain[0], 0);
    gs.alpha_is_shape = true;
    let ais = shape(&gs, &Operator::Fill, u64::MAX).expect("shape").1;
    assert!((i32::from(ais[3 * 8 + 3]) - 128).abs() <= 1, "AIS: alpha is shape");
    assert!(shape(&gs, &Operator::Fill, 10).is_none(), "over the budget");
    assert!(shape(
        &gs,
        &Operator::PaintShading {
            name: String::new()
        },
        u64::MAX
    )
    .is_none());
}

/// A filled path's region is its device box and a pixel of coverage; a
/// stroke widens it by the line width; text takes the whole raster.
#[test]
fn test_a_knockout_element_region_is_the_device_box_of_its_path() {
    let pixmap = Pixmap::new(100, 100).expect("pixmap");
    let mut path = PathBuilder::new();
    path.push_rect(tiny_skia::Rect::from_xywh(10.0, 20.0, 30.0, 10.0).expect("rect"));
    let mut gs = GraphicsState::new();
    gs.line_width = 4.0;
    gs.miter_limit = 1.0;
    let t = Transform::identity();
    let fill = knockout_element_region(&Operator::Fill, &path, &gs, t, &pixmap);
    assert_eq!(
        fill,
        PixelRect {
            x0: 8,
            y0: 18,
            x1: 42,
            y1: 32
        }
    );
    let stroke = knockout_element_region(&Operator::Stroke, &path, &gs, t, &pixmap);
    assert_eq!(
        stroke,
        PixelRect {
            x0: 4,
            y0: 14,
            x1: 46,
            y1: 36
        }
    );
    let text = knockout_element_region(
        &Operator::Tj {
            text: b"a".to_vec(),
        },
        &path,
        &gs,
        t,
        &pixmap,
    );
    assert_eq!(
        text,
        PixelRect {
            x0: 0,
            y0: 0,
            x1: 100,
            y1: 100
        }
    );
}

#[test]
fn test_clip_mask_depth_scales_with_page_size_and_never_drops_below_the_floor() {
    // A small page keeps far more levels than a large one, and no page
    // keeps fewer than the nesting a reader must accommodate.
    assert!(max_clip_mask_depth(100, 100) > 1000);
    assert!(max_clip_mask_depth(1275, 1650) >= 40);
    assert!(max_clip_mask_depth(1275, 1650) < max_clip_mask_depth(612, 792));
    assert_eq!(max_clip_mask_depth(60_000, 60_000), MIN_CLIP_MASK_DEPTH);
}
