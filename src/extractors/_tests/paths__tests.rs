use super::*;

/// Paint a rule, a curved marker, a rectangle, a curve after a line and an
/// unpainted path, with curves collapsed or kept.
fn painted_paths(collapse: bool) -> PathExtractor {
    let mut e = PathExtractor::new();
    e.set_collapse_curves(collapse);
    e.move_to(10.0, 10.0);
    e.line_to(200.0, 10.0);
    e.stroke();
    e.move_to(50.0, 50.0);
    e.curve_to(52.0, 55.0, 58.0, 55.0, 60.0, 50.0);
    e.fill(FillRule::NonZero);
    e.rectangle(100.0, 100.0, 40.0, 20.0);
    e.fill(FillRule::NonZero);
    e.move_to(300.0, 300.0);
    e.line_to(310.0, 300.0);
    e.curve_to(312.0, 305.0, 318.0, 305.0, 320.0, 300.0);
    e.stroke();
    e.move_to(400.0, 400.0);
    e.end_path();
    e
}

/// The rule parse, which drops curves it collapses, still counts every
/// path a parse keeping curves stores.
#[test]
fn test_collapsing_curves_keeps_the_count_of_painted_paths() {
    let kept = painted_paths(false);
    let collapsed = painted_paths(true);
    assert_eq!(kept.painted_count(), kept.path_count());
    assert_eq!(collapsed.painted_count(), kept.path_count());
    assert!(collapsed.path_count() < kept.path_count(), "a curve was dropped");
}

/// §8.4.3.2: under a non-uniform matrix a one-direction path takes
/// the scale across it for its width and along it for its dashes;
/// several directions keep `sqrt(|det|)`.
#[test]
fn test_stroke_and_dash_scale_follow_the_direction() {
    let m = Matrix {
        a: 2.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };
    let horizontal = [
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(20.0, 0.0),
    ];
    assert_eq!(PathExtractor::stroke_and_dash_scale(&horizontal, &m), (1.0, 2.0));
    let vertical = [
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(0.0, 10.0),
    ];
    assert_eq!(PathExtractor::stroke_and_dash_scale(&vertical, &m), (2.0, 1.0));
    let corner = [
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::LineTo(20.0, 0.0),
        PathOperation::LineTo(20.0, 10.0),
    ];
    let r = 2f32.sqrt();
    assert_eq!(PathExtractor::stroke_and_dash_scale(&corner, &m), (r, r));
}

#[test]
fn test_path_extractor_new() {
    let extractor = PathExtractor::new();
    assert_eq!(extractor.path_count(), 0);
    assert!(!extractor.has_current_path());
}

/// §8.4.3.5/§8.4.3.6: the miter limit and dash pattern reach the path,
/// and §8.5.3.3: so does the fill rule.
#[test]
fn test_dash_miter_limit_and_fill_rule_are_recorded() {
    let mut extractor = PathExtractor::new();
    extractor.set_dash(&[3.0, 1.0], 0.5);
    extractor.set_miter_limit(2.0);
    extractor.move_to(0.0, 0.0);
    extractor.line_to(10.0, 0.0);
    extractor.stroke();
    extractor.rectangle(0.0, 0.0, 5.0, 5.0);
    extractor.fill(FillRule::EvenOdd);
    let paths = extractor.finish();
    assert_eq!(paths[0].dash_pattern, Some((vec![3.0, 1.0], 0.5)));
    assert_eq!(paths[0].miter_limit, 2.0);
    assert!(paths[1].even_odd_fill);
}

/// A dash array past the cap is a solid line, not a copy on every path.
#[test]
fn test_overlong_dash_array_is_recorded_as_solid() {
    let mut extractor = PathExtractor::new();
    extractor.set_dash(&vec![1.0; MAX_DASH_ENTRIES + 1], 0.0);
    extractor.move_to(0.0, 0.0);
    extractor.line_to(10.0, 0.0);
    extractor.stroke();
    assert_eq!(extractor.finish()[0].dash_pattern, None);
}

/// Table 52: a fill before any colour operator is black.
#[test]
fn test_initial_fill_colour_is_black() {
    let mut extractor = PathExtractor::new();
    extractor.rectangle(0.0, 0.0, 50.0, 50.0);
    extractor.fill(FillRule::NonZero);
    let paths = extractor.finish();
    assert_eq!(paths[0].fill_color, Some(Color::black()));
}

/// §8.5.2.1: a moveto right after another replaces it.
#[test]
fn test_consecutive_movetos_keep_the_last() {
    let mut extractor = PathExtractor::new();
    extractor.move_to(0.0, 0.0);
    extractor.move_to(100.0, 100.0);
    extractor.line_to(110.0, 100.0);
    extractor.stroke();
    let paths = extractor.finish();
    assert_eq!(
        paths[0].operations,
        vec![
            PathOperation::MoveTo(100.0, 100.0),
            PathOperation::LineTo(110.0, 100.0)
        ]
    );
}

/// Table 59: under a rotation `re` is its four transformed corners; under
/// an axis-aligned matrix it stays one rectangle.
#[test]
fn test_rectangle_under_a_rotation_is_four_corners() {
    let mut extractor = PathExtractor::new();
    extractor.set_ctm(Matrix {
        a: 0.0,
        b: 1.0,
        c: -1.0,
        d: 0.0,
        e: 0.0,
        f: 0.0,
    });
    extractor.rectangle(0.0, 0.0, 10.0, 5.0);
    extractor.stroke();
    let paths = extractor.finish();
    assert_eq!(
        paths[0].operations,
        vec![
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::LineTo(0.0, 10.0),
            PathOperation::LineTo(-5.0, 10.0),
            PathOperation::LineTo(-5.0, 0.0),
            PathOperation::ClosePath,
        ]
    );
    let mut extractor = PathExtractor::new();
    extractor.rectangle(1.0, 2.0, 10.0, 5.0);
    extractor.stroke();
    assert_eq!(
        extractor.finish()[0].operations,
        vec![PathOperation::Rectangle(1.0, 2.0, 10.0, 5.0)]
    );
}

#[test]
fn test_simple_line_stroke() {
    let mut extractor = PathExtractor::new();

    extractor.move_to(10.0, 10.0);
    extractor.line_to(100.0, 10.0);
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].operations.len(), 2);
    assert!(paths[0].has_stroke());
    assert!(!paths[0].has_fill());
}

#[test]
fn test_rectangle_fill() {
    let mut extractor = PathExtractor::new();
    extractor.set_fill_color(Color::new(1.0, 0.0, 0.0));

    extractor.rectangle(50.0, 50.0, 100.0, 80.0);
    extractor.fill(FillRule::NonZero);

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].operations.len(), 1);
    assert!(!paths[0].has_stroke());
    assert!(paths[0].has_fill());

    // Check bbox
    assert_eq!(paths[0].bbox.x, 50.0);
    assert_eq!(paths[0].bbox.y, 50.0);
    assert_eq!(paths[0].bbox.width, 100.0);
    assert_eq!(paths[0].bbox.height, 80.0);
}

#[test]
fn test_closed_path() {
    let mut extractor = PathExtractor::new();
    // Set fill color for fill_and_stroke to work
    extractor.set_fill_color(Color::new(0.5, 0.5, 0.5));

    extractor.move_to(0.0, 0.0);
    extractor.line_to(100.0, 0.0);
    extractor.line_to(100.0, 100.0);
    extractor.line_to(0.0, 100.0);
    extractor.close_path();
    extractor.fill_and_stroke(FillRule::NonZero);

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].operations.len(), 5); // MoveTo, 3x LineTo, ClosePath
    assert!(paths[0].has_stroke());
    assert!(paths[0].has_fill());
}

#[test]
fn test_bezier_curve() {
    let mut extractor = PathExtractor::new();

    extractor.move_to(0.0, 0.0);
    extractor.curve_to(25.0, 100.0, 75.0, 100.0, 100.0, 0.0);
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].operations.len(), 2);
    assert!(matches!(paths[0].operations[1], PathOperation::CurveTo(_, _, _, _, _, _)));
}

#[test]
fn test_multiple_paths() {
    let mut extractor = PathExtractor::new();

    // First path: horizontal line
    extractor.move_to(0.0, 0.0);
    extractor.line_to(100.0, 0.0);
    extractor.stroke();

    // Second path: vertical line
    extractor.move_to(50.0, 0.0);
    extractor.line_to(50.0, 100.0);
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 2);
}

#[test]
fn test_end_path_clears_operations() {
    let mut extractor = PathExtractor::new();

    extractor.move_to(0.0, 0.0);
    extractor.line_to(100.0, 100.0);
    extractor.end_path(); // Should discard the path

    let paths = extractor.finish();
    assert_eq!(paths.len(), 0);
}

#[test]
fn test_line_style_properties() {
    let mut extractor = PathExtractor::new();
    extractor.set_line_width(3.0);
    extractor.set_line_cap(LineCap::Round);
    extractor.set_line_join(LineJoin::Bevel);
    extractor.set_stroke_color(Color::new(0.0, 0.0, 1.0));

    extractor.move_to(0.0, 0.0);
    extractor.line_to(100.0, 100.0);
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].stroke_width, 3.0);
    assert_eq!(paths[0].line_cap, LineCap::Round);
    assert_eq!(paths[0].line_join, LineJoin::Bevel);
}

#[test]
fn test_ctm_transformation() {
    let mut extractor = PathExtractor::new();

    // Set a translation matrix (move everything by 50, 50)
    extractor.set_ctm(Matrix::translation(50.0, 50.0));

    extractor.move_to(0.0, 0.0);
    extractor.line_to(100.0, 0.0);
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);

    // Check that the first operation was transformed
    if let PathOperation::MoveTo(x, y) = paths[0].operations[0] {
        assert_eq!(x, 50.0);
        assert_eq!(y, 50.0);
    } else {
        panic!("Expected MoveTo operation");
    }
}

#[test]
fn test_bbox_calculation() {
    let mut extractor = PathExtractor::new();

    // Create a path with known bounds
    extractor.move_to(10.0, 20.0);
    extractor.line_to(110.0, 20.0);
    extractor.line_to(110.0, 120.0);
    extractor.line_to(10.0, 120.0);
    extractor.close_path();
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);

    let bbox = &paths[0].bbox;
    assert_eq!(bbox.x, 10.0);
    assert_eq!(bbox.y, 20.0);
    assert_eq!(bbox.width, 100.0);
    assert_eq!(bbox.height, 100.0);
}

#[test]
fn test_curve_to_v() {
    let mut extractor = PathExtractor::new();

    extractor.move_to(0.0, 0.0);
    extractor.curve_to_v(50.0, 100.0, 100.0, 0.0);
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);

    // The v operator uses current point as first control point
    if let PathOperation::CurveTo(x1, y1, _, _, _, _) = paths[0].operations[1] {
        assert_eq!(x1, 0.0);
        assert_eq!(y1, 0.0);
    }
}

#[test]
fn test_curve_to_y() {
    let mut extractor = PathExtractor::new();

    extractor.move_to(0.0, 0.0);
    extractor.curve_to_y(50.0, 100.0, 100.0, 0.0);
    extractor.stroke();

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);

    // The y operator uses end point as second control point
    if let PathOperation::CurveTo(_, _, x2, y2, x3, y3) = paths[0].operations[1] {
        assert_eq!(x2, x3);
        assert_eq!(y2, y3);
    }
}

#[test]
fn test_fill_even_odd() {
    let mut extractor = PathExtractor::new();
    extractor.set_fill_color(Color::new(0.0, 1.0, 0.0));

    extractor.rectangle(0.0, 0.0, 100.0, 100.0);
    extractor.fill(FillRule::EvenOdd);

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    assert!(paths[0].has_fill());
}

#[test]
fn test_close_and_stroke() {
    let mut extractor = PathExtractor::new();

    extractor.move_to(0.0, 0.0);
    extractor.line_to(100.0, 0.0);
    extractor.line_to(50.0, 100.0);
    extractor.close_and_stroke(); // Should add ClosePath and stroke

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    // Operations: MoveTo, LineTo, LineTo, ClosePath
    assert_eq!(paths[0].operations.len(), 4);
    assert!(matches!(paths[0].operations[3], PathOperation::ClosePath));
}

#[test]
fn test_update_from_state() {
    let mut extractor = PathExtractor::new();

    let mut state = GraphicsState::new();
    state.line_width = 5.0;
    state.line_cap = 1; // Round
    state.line_join = 2; // Bevel
    state.stroke_color_rgb = (1.0, 0.0, 0.0);
    state.fill_color_rgb = (0.0, 1.0, 0.0);

    extractor.update_from_state(&state);

    extractor.rectangle(0.0, 0.0, 100.0, 100.0);
    extractor.fill_and_stroke(FillRule::NonZero);

    let paths = extractor.finish();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].stroke_width, 5.0);
    assert_eq!(paths[0].line_cap, LineCap::Round);
    assert_eq!(paths[0].line_join, LineJoin::Bevel);
}

#[test]
fn test_pop_xobject_marks_as_processed() {
    let mut ext = PathExtractor::new();
    let r = crate::object::ObjectRef::new(42, 0);

    assert!(ext.can_process_xobject(r));
    ext.push_xobject(r);
    ext.pop_xobject(); // success path
    assert!(
        !ext.can_process_xobject(r),
        "Successfully processed XObject should be permanently skipped"
    );
}

#[test]
fn test_pop_xobject_failed_allows_retry() {
    let mut ext = PathExtractor::new();
    let r = crate::object::ObjectRef::new(42, 0);

    assert!(ext.can_process_xobject(r));
    ext.push_xobject(r);
    ext.pop_xobject_failed(); // failure path
    assert!(ext.can_process_xobject(r), "Failed XObject should be retryable");
}

#[test]
fn test_oc_layer_truncate_isolates_unbalanced_xobject() {
    // A page-level `/OC` region is active; we then descend into a Form
    // XObject that opens a `/OC` marker but (malformed) never closes it.
    // `truncate_oc_layers` back to the entry depth must drop the leaked
    // entry so the caller's next path keeps the page-level layer rather
    // than inheriting the XObject's.
    let mut ext = PathExtractor::new();
    ext.set_stroke_color(Color::black());

    ext.push_oc_layer(Some("A-GRID".to_string())); // page-level BDC /OC
    let base = ext.oc_layer_depth();

    // Inside the XObject: opens its own region but leaves it dangling.
    ext.push_oc_layer(Some("S-COLS".to_string()));
    ext.move_to(0.0, 0.0);
    ext.line_to(10.0, 0.0);
    ext.stroke(); // belongs to the XObject's S-COLS
                  // (no matching EMC — simulates a malformed XObject stream)
    ext.truncate_oc_layers(base); // XObject returns

    ext.move_to(0.0, 20.0);
    ext.line_to(10.0, 20.0);
    ext.stroke(); // back at page scope → A-GRID, not S-COLS

    let paths = ext.finish();
    assert_eq!(paths.len(), 2);
    assert_eq!(paths[0].layer.as_deref(), Some("S-COLS"));
    assert_eq!(paths[1].layer.as_deref(), Some("A-GRID"));
}

#[test]
fn test_oc_layer_effective_is_o1_top_of_stack() {
    // push_oc_layer pre-resolves the effective layer, so a non-OC `BMC`
    // nested inside an `/OC` region inherits the OCG name and the top of
    // the stack is always the active layer.
    let mut ext = PathExtractor::new();
    ext.push_oc_layer(Some("A-WALL".to_string())); // BDC /OC
    ext.push_oc_layer(None); // BMC /Span (non-OC) inherits A-WALL
    assert_eq!(ext.current_layer().as_deref(), Some("A-WALL"));
    ext.pop_oc_layer();
    ext.pop_oc_layer();
    assert_eq!(ext.current_layer(), None);
}

/// A curve path kept for text layout is judged by the same line, rectangle,
/// and table-primitive predicates as the full geometry. A small marker is
/// none of those and is dropped. A move, a curve, and a line stay a curve:
/// the line segment must not become the whole path.
#[test]
fn test_collapsed_curves_match_rule_and_box_predicates() {
    fn paint(collapse: bool, draw: &impl Fn(&mut PathExtractor)) -> Vec<PathContent> {
        let mut extractor = PathExtractor::new();
        extractor.set_collapse_curves(collapse);
        draw(&mut extractor);
        extractor.finish()
    }

    fn flags(path: &PathContent) -> (bool, bool, bool, bool, bool) {
        (
            path.is_straight_line(),
            path.is_horizontal_line(2.0),
            path.is_vertical_line(2.0),
            path.is_rectangle(),
            path.is_table_primitive(),
        )
    }

    fn assert_same(draw: &impl Fn(&mut PathExtractor)) {
        let full = paint(false, draw);
        let collapsed = paint(true, draw);
        assert_eq!(full.len(), collapsed.len());
        for (full_path, collapsed_path) in full.iter().zip(collapsed.iter()) {
            assert_eq!(flags(full_path), flags(collapsed_path));
            assert_eq!(full_path.rendered_bbox(), collapsed_path.rendered_bbox());
        }
    }

    assert_same(&|extractor| {
        extractor.move_to(10.0, 20.0);
        extractor.line_to(90.0, 20.0);
        extractor.stroke();
    });
    assert_same(&|extractor| {
        extractor.rectangle(10.0, 30.0, 40.0, 25.0);
        extractor.fill(FillRule::NonZero);
    });

    // Control points span 100 by 80. The box is a table primitive; the
    // path is not a line and not a rectangle.
    let blob_draw = |extractor: &mut PathExtractor| {
        extractor.move_to(0.0, 0.0);
        extractor.curve_to(25.0, 80.0, 75.0, 80.0, 100.0, 40.0);
        extractor.curve_to(75.0, 0.0, 25.0, 0.0, 0.0, 0.0);
        extractor.fill(FillRule::NonZero);
    };
    assert_same(&blob_draw);
    let blob = paint(true, &blob_draw);
    assert_eq!(blob.len(), 1);
    assert!(!blob[0].is_straight_line());
    assert!(!blob[0].is_rectangle());
    assert!(blob[0].is_table_primitive());

    // A 2 by 2 filled marker is not a ruling and not a mid-size box.
    let marker = |extractor: &mut PathExtractor| {
        extractor.move_to(10.0, 10.0);
        extractor.curve_to(10.5, 11.0, 11.5, 11.0, 12.0, 10.0);
        extractor.curve_to(11.5, 9.0, 10.5, 9.0, 10.0, 10.0);
        extractor.fill(FillRule::NonZero);
    };
    let full_marker = paint(false, &marker);
    let collapsed_marker = paint(true, &marker);
    assert_eq!(full_marker.len(), 1);
    assert!(!full_marker[0].is_straight_line());
    assert!(!full_marker[0].is_horizontal_line(2.0));
    assert!(!full_marker[0].is_vertical_line(2.0));
    assert!(!full_marker[0].is_rectangle());
    assert!(!full_marker[0].is_table_primitive());
    assert!(collapsed_marker.is_empty());

    // The marker is dropped; the rule that follows it is kept whole.
    let mixed = |extractor: &mut PathExtractor| {
        marker(extractor);
        extractor.move_to(10.0, 40.0);
        extractor.line_to(90.0, 40.0);
        extractor.stroke();
    };
    let full_mixed = paint(false, &mixed);
    let collapsed_mixed = paint(true, &mixed);
    assert_eq!(full_mixed.len(), 2);
    assert_eq!(collapsed_mixed.len(), 1);
    assert_eq!(flags(&full_mixed[1]), flags(&collapsed_mixed[0]));
    assert_eq!(full_mixed[1].rendered_bbox(), collapsed_mixed[0].rendered_bbox());

    // `m c l` must stay a curve. Keeping the line ops alone would invent
    // a straight rule the page did not draw.
    let seam = |extractor: &mut PathExtractor| {
        extractor.move_to(0.0, 50.0);
        extractor.curve_to(10.0, 80.0, 20.0, 80.0, 30.0, 50.0);
        extractor.line_to(120.0, 50.0);
        extractor.stroke();
    };
    assert_same(&seam);
    let collapsed_seam = paint(true, &seam);
    assert_eq!(collapsed_seam.len(), 1);
    assert!(!collapsed_seam[0].is_straight_line());
    assert!(!collapsed_seam[0].is_rectangle());
    assert!(collapsed_seam[0]
        .operations
        .iter()
        .any(|op| matches!(op, PathOperation::CurveTo(..))));
}

/// A path holds the name of its layer: a long one is cut, and past a bound the paths of a
/// page have none, which is said once.
#[test]
fn test_the_names_of_layers_take_a_bounded_size() {
    crate::extractors::warnings::drain_global_warnings();
    let mut ext = PathExtractor::new();
    ext.set_stroke_color(Color::black());
    let line = |ext: &mut PathExtractor| {
        ext.move_to(0.0, 0.0);
        ext.line_to(10.0, 0.0);
        ext.stroke();
    };
    ext.push_oc_layer(Some("L".repeat(1_000_000)));
    line(&mut ext);
    ext.layer_bytes_left = 4096 + 10;
    line(&mut ext);
    line(&mut ext);
    line(&mut ext);
    ext.push_oc_layer(Some("B".to_string()));
    line(&mut ext);
    let paths = ext.finish();
    let layers: Vec<_> = paths.iter().map(|path| path.layer.as_deref()).collect();
    let cut = "L".repeat(4096);
    assert_eq!(layers, [Some(&*cut), Some(&*cut), None, None, None]);
    let warnings = crate::extractors::warnings::drain_global_warnings();
    let messages: Vec<_> = warnings.into_iter().map(|w| w.message).collect();
    assert_eq!(
        messages,
        [
            "the names of the layers that the paths of the page are on take more than 67108864 \
          bytes; the other paths are listed without the name"
        ]
    );
}

/// A form gives back the state its caller had: the `q`s it leaves open are closed, and
/// its surplus `Q`s reach no state of the caller (§8.4.2, §8.10.1).
#[test]
fn test_a_form_gives_back_the_states_of_its_caller() {
    let mut states = PathGraphicsStateStack::new();
    states.current_mut().line_width = 2.0;
    states.save();
    states.current_mut().line_width = 3.0;
    for _ in 0..3 {
        let before = states.enter_form();
        states.current_mut().line_width = 4.0;
        for _ in 0..5 {
            states.save();
        }
        states.leave_form(before);
        assert_eq!((states.stack.len(), states.current().line_width), (2, 3.0));
        let before = states.enter_form();
        assert_eq!([states.restore(), states.restore()], [false, false]);
        states.leave_form(before);
        assert_eq!((states.stack.len(), states.current().line_width), (2, 3.0));
    }
    assert_eq!([states.restore(), states.restore()], [true, false]);
    assert_eq!((states.stack.len(), states.current().line_width), (1, 2.0));
}
