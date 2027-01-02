use super::*;
use crate::geometry::Rect;
use crate::layout::{Color, FontWeight};

/// Page-scoped keys for the fixtures below, which build spans with no
/// explicit `mcid_scope` (so they default to `Page(0)`).
fn page_keys(ids: &[u32]) -> Vec<McidKey> {
    ids.iter().map(|&m| (McidScope::Page(0), m)).collect()
}

fn make_span(text: &str, x: f32, y: f32, mcid: Option<u32>) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, y, 50.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        offset_semantic: false,
        split_boundary_before: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 100.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    }
}

#[test]
fn test_structure_tree_ordering() {
    // Spans with MCIDs in "wrong" visual order
    let spans = vec![
        make_span("Third", 0.0, 100.0, Some(2)),
        make_span("First", 0.0, 50.0, Some(0)),
        make_span("Second", 0.0, 75.0, Some(1)),
    ];

    let strategy = StructureTreeStrategy::new();
    let context = ReadingOrderContext::new().with_mcid_order(page_keys(&[0, 1, 2]));
    let ordered = strategy.apply(spans, &context).unwrap();

    assert_eq!(ordered[0].span.text, "First");
    assert_eq!(ordered[1].span.text, "Second");
    assert_eq!(ordered[2].span.text, "Third");
}

/// A glyph drawn touching the next one on their line is read with it,
/// at the earlier of their two slots, whatever slot the tree gives its
/// own MCID; a run a word gap away, or on another line, keeps its slot.
#[test]
fn test_runs_drawn_touching_are_read_together_at_the_earlier_slot() {
    let run = |text: &str, x: f32, y: f32, w: f32, mcid: u32, seq: usize| {
        let mut s = make_span(text, x, y, Some(mcid));
        s.bbox.width = w;
        s.font_size = 9.0;
        s.sequence = seq;
        s
    };
    let spans = vec![
        run("6", 45.4, 700.0, 5.0, 0, 0),
        run("b", 50.4, 700.0, 5.5, 1, 1),
        run("Select one", 64.8, 700.0, 45.0, 2, 2),
        run("A closing line", 45.4, 676.0, 80.0, 3, 3),
    ];
    // The tree lists the digit after every other run.
    let context = ReadingOrderContext::new().with_mcid_order(page_keys(&[1, 2, 3, 0]));
    let ordered = StructureTreeStrategy::new().apply(spans, &context).unwrap();
    let texts: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    assert_eq!(texts, ["6", "b", "Select one", "A closing line"]);

    // Unit by unit: the touching pair shares the earlier slot, the run a
    // word gap on and the run below keep theirs.
    let spans = vec![
        run("6", 45.4, 700.0, 5.0, 0, 0),
        run("b", 50.4, 700.0, 5.5, 1, 1),
        run("Select one", 64.8, 700.0, 45.0, 2, 2),
        run("c", 45.4, 676.0, 5.0, 3, 3),
    ];
    let mut slots = vec![Some(9), Some(4), Some(5), None];
    read_touching_draws_together(&spans, &mut slots);
    assert_eq!(slots, [Some(4), Some(4), Some(5), None]);

    // An untagged run touching a tagged one takes its slot; a run of
    // another size touching it does not.
    let mut small = run("2", 55.9, 703.0, 3.0, 7, 2);
    small.font_size = 6.0;
    let spans = vec![
        run("6", 45.4, 700.0, 5.0, 0, 0),
        run("b", 50.4, 700.0, 5.5, 1, 1),
        small,
    ];
    let mut slots = vec![None, Some(3), Some(8)];
    read_touching_draws_together(&spans, &mut slots);
    assert_eq!(slots, [Some(3), Some(3), Some(8)]);

    // Runs meeting at a space or a full stop meet at a word boundary,
    // and an artifact touching content is not moved into the tree: each
    // keeps its slot.
    let mut artifact = run("7", 60.0, 650.0, 5.0, 4, 4);
    artifact.artifact_type = Some(crate::model::ArtifactType::Generic);
    let spans = vec![
        run("see ", 20.0, 700.0, 18.0, 0, 0),
        run("the table", 38.0, 700.0, 40.0, 1, 1),
        run(".", 78.0, 700.0, 2.5, 2, 2),
        run("Page", 40.0, 650.0, 20.0, 3, 3),
        artifact,
    ];
    let mut slots = vec![Some(9), Some(4), Some(1), Some(7), None];
    read_touching_draws_together(&spans, &mut slots);
    assert_eq!(slots, [Some(9), Some(4), Some(1), Some(7), None]);

    // A run in another font set on where the last one ends (a form's
    // number and its caption) keeps its own slot.
    let mut caption = run("Wage", 50.4, 700.0, 22.0, 1, 1);
    caption.font_name = "F2".to_string();
    let spans = vec![run("W-2", 40.0, 700.0, 10.4, 0, 0), caption];
    let mut slots = vec![Some(9), Some(4)];
    read_touching_draws_together(&spans, &mut slots);
    assert_eq!(slots, [Some(9), Some(4)]);
}

/// A line's tagged run, then a raised mark and the rest of the line in
/// marked content the tree does not own: read on the line, before the
/// tagged line under it. A run with no MCID on the line (a page number)
/// and unowned content on another line keep no slot.
#[test]
fn test_unowned_marked_content_on_a_tagged_line_is_read_on_it() {
    let run = |text: &str, x: f32, y: f32, w: f32, size: f32, mcid: Option<u32>, seq| {
        let mut s = make_span(text, x, y, mcid);
        s.bbox = Rect::new(x, y, w, size);
        s.font_size = size;
        s.sequence = seq;
        s
    };
    let spans = vec![
        run("a sentence of the body ends here.", 72.0, 709.74, 294.53, 10.98, Some(0), 0),
        run("5", 366.96, 714.24, 3.51, 7.02, Some(1), 1),
        run("The line goes on", 376.01, 709.74, 156.42, 10.98, Some(2), 2),
        run("A list item under it", 90.0, 603.43, 200.0, 10.98, Some(6), 3),
    ];
    let context = ReadingOrderContext::new().with_mcid_order(page_keys(&[0, 6]));
    let ordered = StructureTreeStrategy::new().apply(spans, &context).unwrap();
    let texts: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    assert_eq!(
        texts,
        [
            "a sentence of the body ends here.",
            "5",
            "The line goes on",
            "A list item under it"
        ]
    );

    // No MCID, or unowned content far along the line or on another line:
    // no slot.
    let spans = vec![
        run("a running head", 72.0, 750.0, 100.0, 10.0, Some(0), 0),
        run("12", 520.0, 750.0, 10.0, 10.0, Some(1), 1),
        run("a body line", 72.0, 700.0, 100.0, 10.0, Some(2), 2),
        run("its tail", 175.0, 700.0, 40.0, 10.0, None, 3),
        run("a note below", 72.0, 650.0, 100.0, 10.0, Some(3), 4),
    ];
    let mut slots = vec![Some(0), None, Some(1), None, None];
    read_unowned_line_ends_on_their_line(&spans, &mut slots);
    assert_eq!(slots, [Some(0), None, Some(1), None, None]);
}

#[test]
fn test_fallback_for_untagged() {
    // Mix of tagged and untagged spans
    let spans = vec![
        make_span("Tagged", 0.0, 100.0, Some(0)),
        make_span("Untagged", 0.0, 50.0, None),
    ];

    let strategy = StructureTreeStrategy::new();
    let context = ReadingOrderContext::new().with_mcid_order(page_keys(&[0]));
    let ordered = strategy.apply(spans, &context).unwrap();

    // Tagged comes first, then untagged
    assert_eq!(ordered[0].span.text, "Tagged");
    assert_eq!(ordered[1].span.text, "Untagged");
}

#[test]
fn test_no_structure_tree_fallback() {
    let spans = vec![
        make_span("Bottom", 0.0, 50.0, None),
        make_span("Top", 0.0, 100.0, None),
    ];

    let strategy = StructureTreeStrategy::new();
    let context = ReadingOrderContext::new(); // No MCID order
    let ordered = strategy.apply(spans, &context).unwrap();

    // Should use geometric strategy fallback: top to bottom within column
    // Both spans are in same column (x=0), so ordered by Y (top first)
    assert_eq!(ordered[0].span.text, "Top");
    assert_eq!(ordered[1].span.text, "Bottom");
}

#[test]
fn test_geometric_fallback_multi_column() {
    // Phase 8: Updated test to work with adaptive column detection
    // Test that multi-column documents are handled correctly via GeometricStrategy
    // Added word-level spans to provide realistic gap distribution for adaptive threshold
    let spans = vec![
        // Left column - multiple words with small gaps
        // (each make_span emits a 50pt-wide span; first three
        // share Y=100 and stride 5pt apart so the left column's
        // total X extent is 0..60pt + 50pt span width = 0..110pt,
        // which clears the MIN_RESULT_WIDTH_PT = 60pt floor that
        // find_horizontal_split applies to reject sliver columns).
        make_span("Left Top Word1", 0.0, 100.0, None),
        make_span("Left Top Word2", 5.0, 100.0, None), // 5pt word gap
        make_span("Left Top Word3", 10.0, 100.0, None), // 5pt word gap
        make_span("Left Bottom", 0.0, 50.0, None),
        // Right column (gap >> word gaps). Two spans at x=200
        // give a right-column extent of 200..250 = 50pt — below
        // the 60pt floor. Add a second word so the right column
        // has extent 200..305 = 105pt, well above the floor.
        make_span("Right Top", 200.0, 100.0, None),
        make_span("Right Top2", 255.0, 100.0, None),
        make_span("Right Bottom", 200.0, 50.0, None),
        make_span("Right Bottom2", 255.0, 50.0, None),
    ];

    let mut strategy = StructureTreeStrategy::new();
    strategy.fallback = XYCutStrategy::new().with_prefer_horizontal(true);
    let context = ReadingOrderContext::new(); // No MCID order
    let ordered = strategy.apply(spans, &context).unwrap();

    // Should process left column first, then right column
    // Verify all left spans come before right spans in order
    let left_indices: Vec<_> = ordered
        .iter()
        .enumerate()
        .filter(|(_, s)| s.span.text.starts_with("Left"))
        .map(|(i, _)| i)
        .collect();
    let right_indices: Vec<_> = ordered
        .iter()
        .enumerate()
        .filter(|(_, s)| s.span.text.starts_with("Right"))
        .map(|(i, _)| i)
        .collect();

    assert!(
        left_indices
            .iter()
            .all(|&l| right_indices.iter().all(|&r| l < r)),
        "Left column should be processed before right column"
    );
}

#[test]
fn test_suspects_fallback_to_geometric() {
    // When suspects=true, structure tree order should be ignored
    // and geometric ordering should be used instead
    let spans = vec![
        make_span("StructOrder2", 0.0, 100.0, Some(1)), // MCID 1 = second
        make_span("StructOrder1", 0.0, 50.0, Some(0)),  // MCID 0 = first
    ];

    let strategy = StructureTreeStrategy::new();

    // With suspects=false, structure tree order is used
    let context = ReadingOrderContext::new()
        .with_mcid_order(page_keys(&[0, 1]))
        .with_suspects(false);
    let ordered = strategy.apply(spans.clone(), &context).unwrap();
    assert_eq!(ordered[0].span.text, "StructOrder1"); // MCID order
    assert_eq!(ordered[1].span.text, "StructOrder2");

    // With suspects=true, geometric order is used (top-to-bottom)
    let context = ReadingOrderContext::new()
        .with_mcid_order(page_keys(&[0, 1]))
        .with_suspects(true);
    let ordered = strategy.apply(spans, &context).unwrap();
    assert_eq!(ordered[0].span.text, "StructOrder2"); // Geometric: y=100 first (top)
    assert_eq!(ordered[1].span.text, "StructOrder1"); // y=50 second (bottom)
}
