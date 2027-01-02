use super::*;
use crate::redaction::region::RedactionRegion;

/// A region over `x0..x1` of the line at height 100.
fn region(spans: &[(f32, f32)]) -> RegionSet {
    let mut regions = RegionSet::new(0);
    for &(x0, x1) in spans {
        regions.push(RedactionRegion::from_rect(x0, 95.0, x1, 115.0, None));
    }
    regions
}

/// A glyph of a 10-point font, 5 wide, at `x`.
fn glyph(x: f32) -> Standing {
    Standing {
        at: Matrix::translation(x, 100.0),
        size: 10.0,
        bbox: Rect::new(x, 98.0, 5.0, 9.0),
        is_blank: false,
    }
}

/// Where the glyphs that are kept of those at `places` go, each but the first
/// placed by the one before it.
fn moved(regions: &RegionSet, places: &[f32], anew: bool) -> Vec<f32> {
    let mut line = LineShift::default();
    let mut kept = Vec::new();
    for (i, &x) in places.iter().enumerate() {
        let glyph = glyph(x);
        let is_removed = regions.any_intersects(&glyph.bbox, 0.5);
        let back = line.place(&glyph, is_removed, anew || i == 0, regions, 0.5);
        line.went_to(Matrix::translation(x + 5.0, 100.0));
        if !is_removed {
            kept.push(((x - back) * 100.0).round() / 100.0);
        }
    }
    kept
}

/// The text after removed text begins at the region's edge, wherever it stood, and
/// the rest of its line keeps its distance from it.
#[test]
fn test_text_after_removed_text_begins_at_the_region() {
    let regions = region(&[(50.0, 100.0)]);
    // The region reaches to 100.5, and the text is kept clear of it.
    for end in [101.0, 103.3, 107.9] {
        for anew in [false, true] {
            let places = [40.0, 90.0, 95.0, end, end + 5.0, end + 10.0];
            assert_eq!(moved(&regions, &places, anew), [40.0, 100.51, 105.51, 110.51], "{end}");
        }
    }
}

/// Text further along, as in the next column, stays there, also where an offset in
/// the array set it there.
#[test]
fn test_text_in_the_next_column_stays() {
    let regions = region(&[(50.0, 100.0)]);
    for anew in [false, true] {
        assert_eq!(moved(&regions, &[60.0, 173.0, 178.0], anew), [173.0, 178.0]);
    }
}

/// Text right after removed text that ended far from the region keeps its distance in
/// whole ems.
#[test]
fn test_text_far_from_the_region_keeps_its_distance_in_whole_ems() {
    let regions = region(&[(50.0, 100.0)]);
    let mut line = LineShift::default();
    let mut wide = glyph(60.0);
    wide.bbox.width = 110.0;
    assert_eq!(line.place(&wide, true, true, &regions, 0.5), 0.0);
    line.went_to(Matrix::translation(170.0, 100.0));
    let back = line.place(&glyph(173.0), false, false, &regions, 0.5);
    assert_eq!(((173.0 - back) * 100.0).round() / 100.0, 170.51);
}

/// Moved text does not come to stand in the next region: it stops after it.
#[test]
fn test_moved_text_stops_at_a_region_it_would_enter() {
    let regions = region(&[(50.0, 100.0), (120.0, 130.0)]);
    assert_eq!(
        moved(&regions, &[98.0, 108.0, 113.0, 120.0, 125.0, 132.0, 137.0], false),
        [100.51, 105.51, 130.51, 135.51]
    );
}

/// A line that lost nothing is not moved, nor the one after a line that did.
#[test]
fn test_only_the_line_that_lost_text_is_moved() {
    let regions = region(&[(50.0, 100.0)]);
    assert_eq!(moved(&regions, &[10.0, 15.0, 103.0], false), [10.0, 15.0, 103.0]);
    let mut line = LineShift::default();
    assert_eq!(line.place(&glyph(60.0), true, true, &regions, 0.5), 0.0);
    line.went_to(Matrix::translation(65.0, 100.0));
    let mut below = glyph(66.0);
    below.at.f = 88.0;
    below.bbox.y = 86.0;
    assert_eq!(line.place(&below, false, true, &regions, 0.5), 0.0);
}

/// Text that runs against its matrix's axis, and text with no size, are placed too.
#[test]
fn test_a_line_that_runs_to_the_left_is_moved_to_the_right() {
    let regions = region(&[(50.0, 100.0)]);
    let mut line = LineShift::default();
    let at = |x: f32, size| Standing {
        at: Matrix::translation(x, 100.0),
        size,
        bbox: Rect::new(x - 5.0, 98.0, 5.0, 9.0),
        is_blank: false,
    };
    assert_eq!(line.place(&at(70.0, -10.0), true, true, &regions, 0.5), 0.0);
    let back = line.place(&at(47.0, -10.0), false, false, &regions, 0.5);
    assert_eq!((back * 100.0).round(), 249.0);
    assert_eq!(line.place(&at(47.0, 0.0), false, false, &regions, 0.5), 0.0);
}

/// A space that is removed alone leaves the words beside it where they are; beside a
/// removed word it does not keep the text after it in place.
#[test]
fn test_a_space_removed_alone_moves_nothing() {
    let regions = region(&[(50.0, 100.0)]);
    let space = Standing {
        is_blank: true,
        ..glyph(70.0)
    };
    let follower = |line: &mut LineShift| {
        line.went_to(Matrix::translation(75.0, 100.0));
        let mut next = glyph(75.0);
        next.bbox.y = 80.0;
        line.place(&next, false, false, &regions, 0.5)
    };
    let mut line = LineShift::default();
    assert_eq!(line.place(&space, true, true, &regions, 0.5), 0.0);
    assert_eq!(follower(&mut line), 0.0);
    let mut line = LineShift::default();
    assert_eq!(line.place(&glyph(69.0), true, true, &regions, 0.5), 0.0);
    assert_eq!(line.place(&space, true, false, &regions, 0.5), 0.0);
    assert_eq!((follower(&mut line) * 100.0).round(), 599.0);
}
