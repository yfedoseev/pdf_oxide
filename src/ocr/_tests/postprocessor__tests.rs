use super::*;
use ndarray::Array2;

#[test]
fn test_binarize() {
    let prob_map =
        Array2::from_shape_vec((3, 3), vec![0.1, 0.5, 0.9, 0.2, 0.6, 0.8, 0.3, 0.4, 0.7]).unwrap();

    let binary = binarize(prob_map.view(), 0.5);

    assert!(!binary[[0, 0]]); // 0.1 < 0.5
    assert!(!binary[[0, 1]]); // 0.5 not > 0.5
    assert!(binary[[0, 2]]); // 0.9 > 0.5
    assert!(binary[[1, 1]]); // 0.6 > 0.5
}

#[test]
fn test_min_area_rect() {
    let contour = vec![[10, 20], [50, 20], [50, 40], [10, 40]];
    let rect = min_area_rect(&contour);

    assert!((rect[0][0] - 10.0).abs() < f32::EPSILON);
    assert!((rect[0][1] - 20.0).abs() < f32::EPSILON);
    assert!((rect[2][0] - 50.0).abs() < f32::EPSILON);
    assert!((rect[2][1] - 40.0).abs() < f32::EPSILON);
}

#[test]
fn test_unclip_polygon_uniform_offset() {
    // 100 x 50 rect. PaddleOCR offset distance:
    //   D = area * ratio / perimeter = (100*50)*1.5 / (2*(100+50))
    //     = 7500 / 300 = 25
    // => an even 25 px outset on every side (NOT a percent-of-
    //    dimension scale — that anisotropy was an earlier garble bug).
    let polygon = [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]];
    let e = unclip_polygon(&polygon, 1.5);
    let eps = 1e-3;
    assert!((e[0][0] - -25.0).abs() < eps, "tl.x {}", e[0][0]);
    assert!((e[0][1] - -25.0).abs() < eps, "tl.y {}", e[0][1]);
    assert!((e[2][0] - 125.0).abs() < eps, "br.x {}", e[2][0]);
    assert!((e[2][1] - 75.0).abs() < eps, "br.y {}", e[2][1]);
    // The defining property: equal absolute growth on both axes.
    let grow_x = (e[2][0] - e[0][0]) - 100.0;
    let grow_y = (e[2][1] - e[0][1]) - 50.0;
    assert!(
        (grow_x - grow_y).abs() < eps,
        "offset must be isotropic: dx={grow_x} dy={grow_y}"
    );
}

#[test]
fn test_unclip_recovers_height_of_wide_thin_line() {
    // The exact failure shape: a long, ~1-glyph-band-tall DB core
    // (like a detected text line). The old percent-scale unclip
    // grew width ~hugely and height ~nothing; the uniform offset
    // must grow the *short* axis substantially so the recogniser
    // sees full-height glyphs, and must not push x far negative.
    let w = 700.0;
    let h = 14.0;
    let poly = [
        [20.0, 60.0],
        [20.0 + w, 60.0],
        [20.0 + w, 60.0 + h],
        [20.0, 60.0 + h],
    ];
    let e = unclip_polygon(&poly, 1.5);
    let new_h = e[2][1] - e[0][1];
    let new_w = e[2][0] - e[0][0];
    // Height must clearly more-than-double. Old percent-scale
    // unclip gave new_h = h*(1+2*0.25) = 1.5*h (= 21); the uniform
    // offset gives ~34.6. `> 2*h` (= 28) cleanly separates them.
    assert!(new_h > 2.0 * h, "height barely grew: {h} -> {new_h}");
    // Width grows by the SAME absolute amount, not a % of width.
    assert!(
        ((new_w - w) - (new_h - h)).abs() < 1e-3,
        "anisotropic: dw={} dh={}",
        new_w - w,
        new_h - h
    );
    // Left edge stays near the image (old bug drove it to ~-48).
    assert!(e[0][0] > -40.0, "left edge shoved off-image: {}", e[0][0]);
}

#[test]
fn test_extract_boxes_empty() {
    let prob_map = Array2::<f32>::zeros((100, 100));
    let boxes = extract_boxes(prob_map.view(), 0.3, 0.5, 100, 1.5, 1.0).unwrap();
    assert!(boxes.is_empty());
}

#[test]
fn test_extract_boxes_single_region() {
    // Create a probability map with a high-probability region
    let mut prob_map = Array2::<f32>::zeros((100, 100));
    for y in 20..40 {
        for x in 30..70 {
            prob_map[[y, x]] = 0.9;
        }
    }

    let boxes = extract_boxes(prob_map.view(), 0.3, 0.5, 100, 1.5, 1.0).unwrap();
    assert!(!boxes.is_empty());

    // Check that the box roughly covers the high-probability region
    let box0 = &boxes[0];
    assert!(box0.confidence > 0.5);
}
