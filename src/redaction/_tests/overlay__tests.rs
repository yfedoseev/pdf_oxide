use super::*;
use crate::redaction::options::RedactionOptions;
use crate::redaction::region::RedactionRegion;

fn s(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn num_formats_pdf_reals_no_exponent() {
    assert_eq!(num(0.0), "0");
    assert_eq!(num(-0.0), "0");
    assert_eq!(num(12.0), "12");
    assert_eq!(num(12.5), "12.5");
    assert_eq!(num(0.10000), "0.1");
    assert_eq!(num(1.0e-7), "0"); // rounds to 0 at 4dp, not "1e-7"
    assert_eq!(num(f32::NAN), "0");
    assert_eq!(num(f32::INFINITY), "0");
    assert_eq!(num(-3.25), "-3.25");
}

#[test]
fn rect_region_with_ic_emits_fill_block() {
    let region = RedactionRegion::from_rect(10.0, 20.0, 110.0, 70.0, Some([1.0, 0.0, 0.0]));
    let ops = s(&region_overlay_ops(&region, &RedactionOptions::default()));
    assert_eq!(ops, "q\n1 0 0 rg\n10 20 100 50 re\nf\nQ\n");
}

#[test]
fn no_ic_uses_default_fill_when_enabled() {
    let region = RedactionRegion::from_rect(0.0, 0.0, 5.0, 5.0, None);
    let opts = RedactionOptions::default(); // black, draw_when_no_ic=true
    let ops = s(&region_overlay_ops(&region, &opts));
    assert_eq!(ops, "q\n0 0 0 rg\n0 0 5 5 re\nf\nQ\n");
}

#[test]
fn no_ic_and_disabled_emits_nothing() {
    let region = RedactionRegion::from_rect(0.0, 0.0, 5.0, 5.0, None);
    let opts = RedactionOptions {
        draw_overlay_when_no_ic: false,
        ..RedactionOptions::default()
    };
    assert!(region_overlay_ops(&region, &opts).is_empty());
}

#[test]
fn quad_region_emits_polygon_path() {
    let quad = [50.0, 0.0, 100.0, 50.0, 50.0, 100.0, 0.0, 50.0];
    let region = RedactionRegion::from_quad(quad, Some([0.0, 0.0, 0.0]));
    let ops = s(&region_overlay_ops(&region, &RedactionOptions::default()));
    assert_eq!(ops, "q\n0 0 0 rg\n50 0 m\n100 50 l\n50 100 l\n0 50 l\nh\nf\nQ\n");
}

#[test]
fn fill_components_are_clamped() {
    let region = RedactionRegion::from_rect(0.0, 0.0, 1.0, 1.0, Some([2.0, -1.0, 0.5]));
    let ops = s(&region_overlay_ops(&region, &RedactionOptions::default()));
    assert!(ops.contains("1 0 0.5 rg"), "got: {ops}");
}

#[test]
fn block_is_self_contained_q_q() {
    let region = RedactionRegion::from_rect(0.0, 0.0, 1.0, 1.0, Some([0.0, 0.0, 0.0]));
    let ops = s(&region_overlay_ops(&region, &RedactionOptions::default()));
    assert!(ops.starts_with("q\n") && ops.ends_with("Q\n"));
}
