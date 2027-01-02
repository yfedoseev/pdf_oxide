use super::*;
use crate::redaction::region::{RedactionRegion, RegionSet, DEFAULT_EDGE_PADDING};

fn glyph(b: &[u8], x0: f32, y0: f32, x1: f32, y1: f32, code: (u32, u32)) -> Glyph {
    Glyph {
        bytes: b.to_vec(),
        bbox: Rect::from_points(x0, y0, x1, y1),
        render_matrix: [1.0, 0.0, 0.0, 1.0, x0, y0],
        code,
    }
}

fn region_at(x0: f32, y0: f32, x1: f32, y1: f32) -> RegionSet {
    let mut rs = RegionSet::new(0);
    rs.push(RedactionRegion::from_rect(x0, y0, x1, y1, None));
    rs
}

/// A glyph whose box is not a finite number cannot be placed against
/// a region, so it is removed, wherever the region is.
#[test]
fn test_a_glyph_whose_box_is_not_finite_is_removed() {
    let mut lost = glyph(b"X", 0.0, 0.0, 10.0, 12.0, (0, 1));
    lost.bbox = Rect::new(f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    let kept = glyph(b"i", 10.0, 0.0, 16.0, 12.0, (0, 2));
    let r = region_at(500.0, 500.0, 600.0, 600.0);
    let out = prune_run(&[lost, kept], &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 1);
    assert_eq!(out.runs.len(), 1);
    assert_eq!(out.runs[0].bytes, b"i".to_vec());
}

#[test]
fn all_outside_is_one_intact_run() {
    let glyphs = vec![
        glyph(b"H", 0.0, 0.0, 10.0, 12.0, (0, 1)),
        glyph(b"i", 10.0, 0.0, 16.0, 12.0, (0, 2)),
    ];
    let r = region_at(500.0, 500.0, 600.0, 600.0);
    let out = prune_run(&glyphs, &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 0);
    assert!(out.removed_codes.is_empty());
    assert_eq!(out.runs.len(), 1);
    assert_eq!(out.runs[0].bytes, b"Hi");
    assert_eq!(out.runs[0].anchor, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
}

#[test]
fn all_inside_emits_nothing_no_compensating_offset() {
    let glyphs = vec![
        glyph(b"S", 10.0, 10.0, 20.0, 22.0, (0, 1)),
        glyph(b"E", 20.0, 10.0, 30.0, 22.0, (0, 2)),
        glyph(b"C", 30.0, 10.0, 40.0, 22.0, (0, 3)),
    ];
    let r = region_at(0.0, 0.0, 100.0, 100.0);
    let out = prune_run(&glyphs, &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 3);
    assert_eq!(out.removed_codes, vec![(0, 1), (0, 2), (0, 3)]);
    assert!(out.runs.is_empty(), "no surviving runs, no offset emitted");
}

#[test]
fn straddle_splits_into_two_absolutely_anchored_runs() {
    // "PUBLICsecret" — region covers x∈[60,200] (the "secret" part).
    let glyphs = vec![
        glyph(b"P", 0.0, 0.0, 10.0, 12.0, (0, 1)),
        glyph(b"U", 10.0, 0.0, 20.0, 12.0, (0, 2)),
        glyph(b"B", 20.0, 0.0, 30.0, 12.0, (0, 3)),
        glyph(b"s", 60.0, 0.0, 70.0, 12.0, (0, 9)),
        glyph(b"e", 70.0, 0.0, 80.0, 12.0, (0, 10)),
        // a survivor AFTER the redacted span (e.g. trailing public)
        glyph(b"X", 300.0, 0.0, 310.0, 12.0, (0, 20)),
    ];
    let r = region_at(55.0, -5.0, 200.0, 20.0);
    let out = prune_run(&glyphs, &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 2);
    assert_eq!(out.removed_codes, vec![(0, 9), (0, 10)]);
    assert_eq!(out.runs.len(), 2);
    // first run = "PUB", anchored at glyph 'P' absolute position
    assert_eq!(out.runs[0].bytes, b"PUB");
    assert_eq!(out.runs[0].anchor, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    // second run = "X", independently anchored at its own absolute
    // position (no offset encodes the 2 removed glyphs — G2)
    assert_eq!(out.runs[1].bytes, b"X");
    assert_eq!(out.runs[1].anchor, [1.0, 0.0, 0.0, 1.0, 300.0, 0.0]);
}

#[test]
fn single_interior_glyph_removed_splits_run() {
    let glyphs = vec![
        glyph(b"a", 0.0, 0.0, 10.0, 12.0, (0, 1)),
        glyph(b"X", 100.0, 0.0, 110.0, 12.0, (0, 2)), // in region
        glyph(b"b", 200.0, 0.0, 210.0, 12.0, (0, 3)),
    ];
    let r = region_at(95.0, -5.0, 115.0, 20.0);
    let out = prune_run(&glyphs, &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 1);
    assert_eq!(out.removed_codes, vec![(0, 2)]);
    assert_eq!(out.runs.len(), 2);
    assert_eq!(out.runs[0].bytes, b"a");
    assert_eq!(out.runs[1].bytes, b"b");
    assert_eq!(out.runs[1].anchor, [1.0, 0.0, 0.0, 1.0, 200.0, 0.0]);
}

#[test]
fn conservative_edge_touch_is_removed() {
    // Glyph sits just outside the region bbox but within the
    // edge-padding margin ⇒ must be removed (G1, never under-redact).
    let glyphs = vec![glyph(b"z", 100.3, 0.0, 100.4, 12.0, (0, 1))];
    let r = region_at(0.0, -5.0, 100.0, 20.0);
    let out = prune_run(&glyphs, &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 1);
    assert!(out.runs.is_empty());
}

#[test]
fn removed_codes_are_deduped_first_seen_order() {
    let glyphs = vec![
        glyph(b"x", 10.0, 10.0, 20.0, 22.0, (0, 7)),
        glyph(b"x", 20.0, 10.0, 30.0, 22.0, (0, 7)), // same code again
        glyph(b"y", 30.0, 10.0, 40.0, 22.0, (1, 3)),
    ];
    let r = region_at(0.0, 0.0, 100.0, 100.0);
    let out = prune_run(&glyphs, &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 3);
    assert_eq!(out.removed_codes, vec![(0, 7), (1, 3)]);
}

#[test]
fn empty_input_is_empty_result() {
    let r = region_at(0.0, 0.0, 10.0, 10.0);
    let out = prune_run(&[], &r, DEFAULT_EDGE_PADDING);
    assert_eq!(out, TextPruneResult::default());
}

#[test]
fn no_regions_keeps_everything() {
    let glyphs = vec![
        glyph(b"o", 0.0, 0.0, 10.0, 12.0, (0, 1)),
        glyph(b"k", 10.0, 0.0, 20.0, 12.0, (0, 2)),
    ];
    let empty = RegionSet::new(0);
    let out = prune_run(&glyphs, &empty, DEFAULT_EDGE_PADDING);
    assert_eq!(out.glyphs_removed, 0);
    assert_eq!(out.runs.len(), 1);
    assert_eq!(out.runs[0].bytes, b"ok");
}

/// What falls into more runs than asked for is not whole, and says so.
#[test]
fn test_runs_past_the_limit_are_told() {
    let r = region_at(0.0, 0.0, 10.0, 10.0);
    let kept = Matrix::identity();
    for (runs, is_cut) in [(2, false), (3, true)] {
        let mut pruning = Pruning::new(&r, DEFAULT_EDGE_PADDING).at_most(2);
        for _ in 0..runs {
            pruning.keep(b"a", &kept);
            pruning.remove((0, 1));
        }
        pruning.end();
        assert_eq!(pruning.is_cut(), is_cut, "{runs} runs");
        assert_eq!(pruning.finish().runs.len(), 2);
    }
}
