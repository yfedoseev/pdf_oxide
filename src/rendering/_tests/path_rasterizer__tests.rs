use super::*;

#[test]
fn test_path_rasterizer_new() {
    let rasterizer = PathRasterizer::new();
    // Just verify it can be created
    assert_eq!(rasterizer.pdf_line_cap_to_skia(0), LineCap::Butt);
}

#[test]
fn test_line_cap_conversion() {
    let rasterizer = PathRasterizer::new();
    assert_eq!(rasterizer.pdf_line_cap_to_skia(0), LineCap::Butt);
    assert_eq!(rasterizer.pdf_line_cap_to_skia(1), LineCap::Round);
    assert_eq!(rasterizer.pdf_line_cap_to_skia(2), LineCap::Square);
    assert_eq!(rasterizer.pdf_line_cap_to_skia(99), LineCap::Butt); // Unknown defaults to Butt
}

#[test]
fn test_line_join_conversion() {
    let rasterizer = PathRasterizer::new();
    assert_eq!(rasterizer.pdf_line_join_to_skia(0), LineJoin::Miter);
    assert_eq!(rasterizer.pdf_line_join_to_skia(1), LineJoin::Round);
    assert_eq!(rasterizer.pdf_line_join_to_skia(2), LineJoin::Bevel);
}

/// A state that strokes in dashes of `dash`, and a line of `length`.
fn dashed(dash: &[f32], length: f32) -> (GraphicsState, Path) {
    let mut gs = GraphicsState::new();
    gs.set_dash_pattern(dash, 0.0);
    let mut line = tiny_skia::PathBuilder::new();
    line.move_to(0.0, 0.0);
    line.line_to(length, 0.0);
    (gs, line.finish().expect("a line"))
}

/// The dash of a line a unit wide, drawn as large as it is written.
fn dash_of(gs: &GraphicsState, scale: f32, path: &Path) -> Option<tiny_skia::StrokeDash> {
    stroke_dash(gs, scale, path, 1.0, Transform::identity())
}

/// The dashes of a page are counted together: with more than it may have, lines are
/// solid, which is said once, and the next page begins anew.
#[test]
fn test_the_dashes_of_a_page_are_bounded() {
    let messages = || -> Vec<String> {
        let warnings = crate::extractors::warnings::drain_global_warnings();
        warnings
            .into_iter()
            .map(|warning| warning.message)
            .collect()
    };
    messages();
    let (gs, line) = dashed(&[0.25, 0.25], 450_000.0);
    {
        let _page = PageDashes::begin();
        for dashes in 1..=4 {
            assert!(dash_of(&gs, 1.0, &line).is_some(), "{dashes} times 900,000 of 4,000,000");
        }
        {
            let _form = PageDashes::begin();
            assert!(dash_of(&gs, 1.0, &line).is_none(), "900,000 of 400,000");
        }
        let (few, short) = dashed(&[3.0], 10.0);
        assert!(dash_of(&few, 1.0, &short).is_none(), "spent");
    }
    assert_eq!(
        messages(),
        ["the dashed lines of the page have more than 4000000 dashes; the rest of them are drawn \
          solid"]
    );
    let _page = PageDashes::begin();
    assert!(dash_of(&gs, 1.0, &line).is_some());
    // In device space the pattern is scaled and so is the path.
    assert!(dash_of(&gs, 2.0, &line).is_some());
    assert_eq!(messages(), Vec::<String>::new());
}

/// A pattern without a length is solid (§8.4.3.6), and so is a line of more dashes than
/// are cut; neither takes the dashes of the lines after it.
#[test]
fn test_a_line_that_is_not_dashed_leaves_the_next_ones_theirs() {
    crate::extractors::warnings::drain_global_warnings();
    let _page = PageDashes::begin();
    for pattern in [
        &[0.0][..],
        &[0.0, 0.0],
        &[-1e-30, 0.0],
        &[f32::NAN, 1.0],
        &[1e-5, 1e-5],
    ] {
        let (mut gs, line) = dashed(&[], 80.0);
        gs.dash_pattern = (pattern.to_vec(), 0.0);
        assert!(dash_of(&gs, 1.0, &line).is_none(), "{pattern:?}");
        assert_eq!(DASHES_LEFT.get(), Some(MAX_DASHES), "{pattern:?}");
    }
    let (gs, line) = dashed(&[3.0, 3.0], 60.0);
    assert!(dash_of(&gs, 1.0, &line).is_some());
    assert_eq!(DASHES_LEFT.get(), Some(MAX_DASHES - 10.0));
    let warnings = crate::extractors::warnings::drain_global_warnings();
    let messages: Vec<String> = warnings.into_iter().map(|w| w.message).collect();
    assert_eq!(messages, ["a path of more than 1000000 dashes is drawn as a solid line"]);
}

/// A length is never told too short, of curves neither.
#[test]
fn test_a_path_is_no_longer_than_it_is_told() {
    let mut path = tiny_skia::PathBuilder::new();
    path.move_to(0.0, 0.0);
    path.line_to(3.0, 4.0);
    path.quad_to(3.0, 14.0, 13.0, 14.0);
    path.cubic_to(13.0, 24.0, 23.0, 24.0, 23.0, 14.0);
    path.move_to(0.0, 0.0);
    path.line_to(6.0, 0.0);
    path.line_to(6.0, 8.0);
    path.close();
    let path = path.finish().expect("a path");
    assert_eq!(longest_length(&path), 5.0 + 20.0 + 30.0 + 24.0);
}

/// §8.4.3.3: a round or a square cap reaches half the width of the line over the gap beside
/// it. Gaps far smaller than that are not seen, and dashes that lie on each other by the
/// thousand are not drawn one by one.
#[test]
fn test_caps_cover_gaps_far_smaller_than_the_line_is_wide() {
    let covered = |pattern: &[f32]| without_covered_gaps(pattern, 1.0);
    assert_eq!(covered(&[3.0, 1.0]), Vec::<f32>::new());
    assert_eq!(covered(&[3.0, 2.0]), [3.0, 2.0]);
    assert_eq!(covered(&[3.0, 1.0, 4.0, 0.5]), Vec::<f32>::new());
    assert_eq!(covered(&[3.0, 1.0, 4.0, 5.0]), [8.0, 5.0]);
    assert_eq!(covered(&[3.0, 5.0, 4.0, 1.0, 2.0, 6.0]), [3.0, 5.0, 7.0, 6.0]);
    assert_eq!(covered(&[0.0, 2.0, 0.0, 1.0]), [0.0, 2.0, 0.0, 1.0]);

    let is_dashed = |cap: u8, pattern: &[f32], width: f32, transform: Transform| {
        let (mut gs, line) = dashed(pattern, 1.0);
        gs.line_cap = cap;
        stroke_dash(&gs, 1.0, &line, width, transform).is_some()
    };
    let (small, seen) = ([1e-5, 1e-5], [0.02, 0.02]);
    let page = Transform::identity();
    for cap in [1, 2] {
        assert!(!is_dashed(cap, &small, 1.0, page));
        assert!(is_dashed(cap, &seen, 1.0, page));
        assert!(!is_dashed(cap, &seen, 2.0, page));
        // A line is never thinner than a pixel.
        assert!(!is_dashed(cap, &small, 1e-6, page));
        assert!(is_dashed(cap, &small, 1e-6, Transform::from_scale(2000.0, 2000.0)));
    }
    assert!(is_dashed(0, &small, 1.0, page));
    // A matrix that draws the line far longer draws its gaps longer too.
    let stretched = Transform::from_row(100.0, 0.0, 0.0, 0.01, 0.0, 0.0);
    assert!(is_dashed(1, &[0.015, 0.015], 0.001, stretched));
}

/// A dash with caps is an outline of its own and counts as four without.
#[test]
fn test_a_path_has_fewer_dashes_with_caps() {
    for (cap, length, expected) in [
        (0, 999_999.0, true),
        (0, 1_000_001.0, false),
        (1, 249_999.0, true),
        (1, 250_001.0, false),
    ] {
        let (mut gs, line) = dashed(&[0.5, 0.5], length);
        gs.line_cap = cap;
        crate::extractors::warnings::drain_global_warnings();
        assert_eq!(dash_of(&gs, 1.0, &line).is_some(), expected, "{cap} {length}");
        let warned = crate::extractors::warnings::drain_global_warnings().into_iter();
        let most = if cap == 0 { 1_000_000 } else { 250_000 };
        let said = format!("a path of more than {most} dashes is drawn as a solid line");
        let expected = if expected { vec![] } else { vec![said] };
        assert_eq!(warned.map(|w| w.message).collect::<Vec<_>>(), expected);
    }
}
