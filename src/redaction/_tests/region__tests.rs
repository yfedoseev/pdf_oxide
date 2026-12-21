use super::*;

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn from_rect_normalizes_reversed_corners() {
    let r = RedactionRegion::from_rect(100.0, 80.0, 10.0, 20.0, None);
    assert_eq!(r.bbox, [10.0, 20.0, 100.0, 80.0]);
    assert!(approx(r.width(), 90.0));
    assert!(approx(r.height(), 60.0));
    assert!(r.quad.is_none());
}

#[test]
fn from_rect_keeps_already_normalized() {
    let r = RedactionRegion::from_rect(10.0, 20.0, 100.0, 80.0, Some([0.0, 0.0, 0.0]));
    assert_eq!(r.bbox, [10.0, 20.0, 100.0, 80.0]);
    assert_eq!(r.fill, Some([0.0, 0.0, 0.0]));
}

#[test]
fn from_quad_derives_axis_aligned_envelope() {
    // A 45°-ish rotated quad; envelope is the min/max of corners.
    let quad = [50.0, 0.0, 100.0, 50.0, 50.0, 100.0, 0.0, 50.0];
    let r = RedactionRegion::from_quad(quad, None);
    assert_eq!(r.bbox, [0.0, 0.0, 100.0, 100.0]);
    assert_eq!(r.quad, Some(quad));
}

#[test]
fn effective_padding_floor_dominates_for_short_region() {
    // height 10 → proportional = 0.2 < 0.5 floor.
    let r = RedactionRegion::from_rect(0.0, 0.0, 100.0, 10.0, None);
    assert!(approx(r.effective_padding(DEFAULT_EDGE_PADDING), 0.5));
}

#[test]
fn effective_padding_proportional_dominates_for_tall_region() {
    // height 100 → proportional = 2.0 > 0.5 floor.
    let r = RedactionRegion::from_rect(0.0, 0.0, 20.0, 100.0, None);
    assert!(approx(r.effective_padding(DEFAULT_EDGE_PADDING), 2.0));
}

#[test]
fn effective_padding_custom_floor_is_honored() {
    let r = RedactionRegion::from_rect(0.0, 0.0, 10.0, 5.0, None);
    // proportional = 0.1; custom floor 3.0 dominates.
    assert!(approx(r.effective_padding(3.0), 3.0));
}

#[test]
fn effective_padding_rejects_non_finite_floor() {
    let r = RedactionRegion::from_rect(0.0, 0.0, 10.0, 5.0, None);
    assert!(approx(r.effective_padding(f32::NAN), DEFAULT_EDGE_PADDING));
    assert!(approx(r.effective_padding(-1.0), DEFAULT_EDGE_PADDING));
}

#[test]
fn padded_rect_expands_on_all_sides() {
    let r = RedactionRegion::from_rect(10.0, 10.0, 30.0, 20.0, None);
    // height 10 → epsilon 0.5.
    let p = r.padded_rect(DEFAULT_EDGE_PADDING);
    assert!(approx(p.left(), 9.5));
    assert!(approx(p.top(), 9.5));
    assert!(approx(p.right(), 30.5));
    assert!(approx(p.bottom(), 20.5));
}

#[test]
fn intersects_rect_conservative_overlap() {
    let region = RedactionRegion::from_rect(0.0, 0.0, 100.0, 20.0, None);

    // Mark fully inside.
    let inside = Rect::from_points(10.0, 5.0, 20.0, 15.0);
    assert!(region.intersects_rect(&inside, DEFAULT_EDGE_PADDING));

    // Mark far away.
    let far = Rect::from_points(500.0, 500.0, 520.0, 520.0);
    assert!(!region.intersects_rect(&far, DEFAULT_EDGE_PADDING));

    // Mark just outside the bbox but within the 0.5pt padding ⇒ inside
    // (conservative — defeats the anti-aliased-sliver recovery).
    let sliver = Rect::from_points(100.3, 5.0, 100.4, 15.0);
    assert!(region.intersects_rect(&sliver, DEFAULT_EDGE_PADDING));

    // Beyond the padding margin ⇒ outside.
    let beyond = Rect::from_points(101.0, 5.0, 102.0, 15.0);
    assert!(!region.intersects_rect(&beyond, DEFAULT_EDGE_PADDING));
}

#[test]
fn contains_point_uses_padded_bbox() {
    let region = RedactionRegion::from_rect(0.0, 0.0, 10.0, 10.0, None);
    assert!(region.contains_point(&Point::new(5.0, 5.0), DEFAULT_EDGE_PADDING));
    // within padding margin
    assert!(region.contains_point(&Point::new(10.3, 5.0), DEFAULT_EDGE_PADDING));
    // outside
    assert!(!region.contains_point(&Point::new(50.0, 50.0), DEFAULT_EDGE_PADDING));
}

#[test]
fn quad_contains_point_is_precise_and_winding_independent() {
    // Diamond (rotated square) centered at (50,50).
    let quad = [50.0, 0.0, 100.0, 50.0, 50.0, 100.0, 0.0, 50.0];
    let r = RedactionRegion::from_quad(quad, None);

    // Center is inside the diamond.
    assert_eq!(r.quad_contains_point(&Point::new(50.0, 50.0)), Some(true));
    // A bbox corner (0,0) is inside the envelope but OUTSIDE the diamond.
    assert_eq!(r.quad_contains_point(&Point::new(2.0, 2.0)), Some(false));
    // Edge midpoint is inclusive.
    assert_eq!(r.quad_contains_point(&Point::new(25.0, 25.0)), Some(true));

    // Reverse winding: same geometry, reversed corner order.
    let rev = [0.0, 50.0, 50.0, 100.0, 100.0, 50.0, 50.0, 0.0];
    let rr = RedactionRegion::from_quad(rev, None);
    assert_eq!(rr.quad_contains_point(&Point::new(50.0, 50.0)), Some(true));
    assert_eq!(rr.quad_contains_point(&Point::new(2.0, 2.0)), Some(false));

    // No quad ⇒ None.
    let ax = RedactionRegion::from_rect(0.0, 0.0, 10.0, 10.0, None);
    assert_eq!(ax.quad_contains_point(&Point::new(5.0, 5.0)), None);
}

#[test]
fn region_set_basic_and_any_intersects() {
    let mut set = RegionSet::new(3);
    assert_eq!(set.page_index, 3);
    assert!(set.is_empty());
    assert_eq!(set.len(), 0);

    set.push(RedactionRegion::from_rect(0.0, 0.0, 10.0, 10.0, None));
    set.push(RedactionRegion::from_rect(100.0, 100.0, 110.0, 110.0, None));
    assert!(!set.is_empty());
    assert_eq!(set.len(), 2);

    let hits_second = Rect::from_points(105.0, 105.0, 108.0, 108.0);
    assert!(set.any_intersects(&hits_second, DEFAULT_EDGE_PADDING));

    let hits_none = Rect::from_points(50.0, 50.0, 60.0, 60.0);
    assert!(!set.any_intersects(&hits_none, DEFAULT_EDGE_PADDING));
}

#[test]
fn full_page_region_intersects_any_mark() {
    // G8: a region == MediaBox intersects every mark on the page.
    let page = RedactionRegion::from_rect(0.0, 0.0, 612.0, 792.0, None);
    for mark in [
        Rect::from_points(0.0, 0.0, 1.0, 1.0),
        Rect::from_points(300.0, 400.0, 320.0, 412.0),
        Rect::from_points(611.0, 791.0, 612.0, 792.0),
    ] {
        assert!(page.intersects_rect(&mark, DEFAULT_EDGE_PADDING));
    }
}

#[test]
fn non_finite_inputs_do_not_panic() {
    // Adversarial: NaN/Inf coords must not panic (no-panic property, §4.2).
    let r = RedactionRegion::from_rect(f32::NAN, 0.0, 10.0, f32::INFINITY, None);
    let _ = r.width();
    let _ = r.height();
    let _ = r.effective_padding(DEFAULT_EDGE_PADDING);
    let _ = r.padded_rect(DEFAULT_EDGE_PADDING);
    let q = RedactionRegion::from_quad([f32::NAN; 8], None);
    let _ = q.quad_contains_point(&Point::new(0.0, 0.0));
}
