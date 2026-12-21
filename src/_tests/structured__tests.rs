use super::*;

fn span(text: &str, x: f32, y: f32, w: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, w, 12.0),
        ..Default::default()
    }
}

/// Body span carrying a marked-content id (one logical unit, e.g. a verse).
fn span_mcid(text: &str, x: f32, y: f32, w: f32, mcid: u32) -> TextSpan {
    TextSpan {
        mcid: Some(mcid),
        ..span(text, x, y, w)
    }
}

/// Faithful reproduction of KJF reference-Bible page 11
/// (Genesis 1), 432 pt wide. Left column = verses 1–13 at x≈57.6, right
/// column = verses 14–25 at x≈230.5, with a ≈30 pt gutter. Distinguishing
/// features that the existing word-level synthetic test does NOT have, taken
/// from the issue's own span dump:
///   * spans are *line-level* (one wide span per wrapped verse line), and
///   * a *full-width* book-title line ("Le Troisième Livre…") and a
///     gutter-centred page number get merged into the body — either of
///     which bridges the gutter in a 1-D x-projection and defeats
///     `detect_gutter_x`.
///
/// Per-verse MCIDs are present (verse 1 = mcid 5, verse 14 = mcid 18, …),
/// which is the signal the spec-aligned fix uses to vote per logical unit.
#[test]
fn issue_734_kjf_reference_columns_get_indices() {
    let pw = 432.0;
    // Left column occupies x∈[57.6,197]; right column x∈[230.5,396];
    // gutter ≈ [197,230]. Line-level spans (≈140 pt wide left lines).
    let mut spans = Vec::new();
    // Full-width book title + running header merged into body flow.
    spans.push(span("Le Troisième Livre de Moïse Appelé GENÈSE", 57.6, 720.0, 339.0));
    // Gutter-centred page number that escaped artifact classification.
    spans.push(span("1", 224.6, 706.0, 8.0));

    let mut y = 690.0;
    // Left column: verses 1..=6, two wrapped line-spans each, per-verse MCID.
    for v in 1..=6u32 {
        spans.push(span_mcid(
            &format!("{v} Au commencement Dieu créa le ciel et la"),
            57.6,
            y,
            139.0,
            4 + v, // verse 1 → mcid 5
        ));
        spans.push(span_mcid("terre.", 57.6, y - 14.0, 28.0, 4 + v));
        y -= 30.0;
    }
    // Right column: verses 14..=19, two wrapped line-spans each, per-verse MCID.
    y = 690.0;
    for v in 14..=19u32 {
        spans.push(span_mcid(
            &format!("{v} ¶ Et Dieu dit, Qu'il y ait des lumières dans le"),
            230.5,
            y,
            165.0,
            4 + v, // verse 14 → mcid 18
        ));
        spans.push(span_mcid(
            "firmament du ciel pour séparer le jour.",
            230.5,
            y - 14.0,
            160.0,
            4 + v,
        ));
        y -= 30.0;
    }

    let page = build_structured_page(0, pw, 792.0, spans);
    let cols: Vec<Option<usize>> = page.regions.iter().map(|r| r.column_index).collect();
    assert!(
        cols.contains(&Some(0)),
        "left column (0) must be assigned for the KJF layout: {cols:?}"
    );
    assert!(
        cols.contains(&Some(1)),
        "right column (1) must be assigned for the KJF layout: {cols:?}"
    );

    // The full-width book-title line spans both columns: it must carry no
    // column index, not be forced to one side by its centre.
    let title = page
        .regions
        .iter()
        .find(|r| r.text.contains("Troisième Livre"))
        .expect("title region present");
    assert_eq!(title.column_index, None, "gutter-bridging title must not be assigned a column");
}

#[test]
fn marginal_label_detects_short_numerals() {
    assert!(is_marginal_label("12"));
    assert!(is_marginal_label("iv"));
    assert!(!is_marginal_label("Genesis"));
    assert!(!is_marginal_label("12345")); // too long
                                          // In a text's own digits.
    assert!(is_marginal_label("١٢"));
    assert!(is_marginal_label("१२"));
    assert!(!is_marginal_label("河水"));
}

#[test]
fn heading_and_body_roles_assigned() {
    let mut h = span("Title", 100.0, 700.0, 80.0);
    h.heading_level = Some(1);
    let b = span("Body text here", 100.0, 680.0, 120.0);
    let page = build_structured_page(0, 612.0, 792.0, vec![h, b]);
    assert_eq!(page.regions.len(), 2);
    assert_eq!(page.regions[0].kind, RegionRole::StructuralHeading { level: 1 });
    assert_eq!(page.regions[1].kind, RegionRole::BodyBlock);
}

#[test]
fn two_column_body_gets_column_indices() {
    // Left column at x≈60, right column at x≈360 on a 612-wide page.
    let spans = vec![
        span("left one", 60.0, 700.0, 120.0),
        span("left two", 60.0, 680.0, 120.0),
        span("right one", 360.0, 700.0, 120.0),
        span("right two", 360.0, 680.0, 120.0),
    ];
    let page = build_structured_page(0, 612.0, 792.0, spans);
    let cols: Vec<Option<usize>> = page.regions.iter().map(|r| r.column_index).collect();
    assert!(cols.contains(&Some(0)), "a left column (0) must be assigned: {cols:?}");
    assert!(cols.contains(&Some(1)), "a right column (1) must be assigned: {cols:?}");
}

/// A reference-edition layout (Bible verses): two narrow columns with a
/// narrow gutter, short ragged verse lines, word-level spans, and marginal
/// verse numerals at each column's left edge. The old center-of-mass gap
/// detector returned `None` here (the gutter is far under 12 % of the page
/// width and word centres pack each column densely); the edge-based corridor
/// detector must still split the columns.
#[test]
fn narrow_gutter_short_line_columns_get_indices() {
    // Page 432pt wide. Left column x∈[36,206], right column x∈[226,396],
    // gutter ≈ [206,226] (20pt, ~4.6 % of width). Word-level spans.
    let pw = 432.0;
    let mut spans = Vec::new();
    let mut y = 700.0;
    for row in 0..6 {
        // Left column: a marginal verse numeral then two short words.
        spans.push(span(&format!("{}", row + 1), 36.0, y, 8.0));
        spans.push(span("Au", 52.0, y, 26.0));
        spans.push(span("commencement", 84.0, y, 110.0));
        // Right column: marginal numeral then two short words.
        spans.push(span(&format!("{}", row + 14), 226.0, y, 12.0));
        spans.push(span("Et", 244.0, y, 22.0));
        spans.push(span("Dieu", 272.0, y, 40.0));
        y -= 14.0;
    }
    let page = build_structured_page(0, pw, 792.0, spans);
    let cols: Vec<Option<usize>> = page.regions.iter().map(|r| r.column_index).collect();
    assert!(cols.contains(&Some(0)), "left column (0) not assigned: {cols:?}");
    assert!(cols.contains(&Some(1)), "right column (1) not assigned: {cols:?}");
}

/// `ColumnMode::Two` forces a two-column split even on a layout the
/// conservative `Auto` heuristic rejects (here: too few spans to detect a
/// gutter). The split falls back to the page midpoint (Fix 3).
#[test]
fn column_mode_two_forces_split_when_auto_rejects() {
    let pw = 432.0;
    // Two spans only — below the detector's `body.len() < 4` floor, so Auto
    // yields no gutter; Two must still split at the page midpoint (216).
    let spans = vec![
        span("left body", 40.0, 700.0, 100.0), // centre 90  < 216 → col 0
        span("right body", 250.0, 700.0, 100.0), // centre 300 > 216 → col 1
    ];

    let auto = build_structured_page_with_mode(0, pw, 792.0, spans.clone(), ColumnMode::Auto);
    assert!(
        auto.regions.iter().all(|r| r.column_index.is_none()),
        "Auto must not split this sparse layout: {:?}",
        auto.regions
            .iter()
            .map(|r| r.column_index)
            .collect::<Vec<_>>()
    );

    let two = build_structured_page_with_mode(0, pw, 792.0, spans, ColumnMode::Two);
    let cols: Vec<Option<usize>> = two.regions.iter().map(|r| r.column_index).collect();
    assert!(cols.contains(&Some(0)), "Two must assign a left column: {cols:?}");
    assert!(cols.contains(&Some(1)), "Two must assign a right column: {cols:?}");
}

/// `ColumnMode::Single` suppresses column detection on a layout `Auto` would
/// split — every region gets `column_index == None` (Fix 3).
#[test]
fn column_mode_single_suppresses_clear_columns() {
    let pw = 612.0;
    let spans = vec![
        span("left one", 60.0, 700.0, 120.0),
        span("left two", 60.0, 680.0, 120.0),
        span("right one", 360.0, 700.0, 120.0),
        span("right two", 360.0, 680.0, 120.0),
    ];
    // Sanity: Auto splits this layout (mirrors two_column_body_gets_column_indices).
    let auto = build_structured_page_with_mode(0, pw, 792.0, spans.clone(), ColumnMode::Auto);
    assert!(auto.regions.iter().any(|r| r.column_index == Some(1)));

    let single = build_structured_page_with_mode(0, pw, 792.0, spans, ColumnMode::Single);
    assert!(
        single.regions.iter().all(|r| r.column_index.is_none()),
        "Single must suppress all columns: {:?}",
        single
            .regions
            .iter()
            .map(|r| r.column_index)
            .collect::<Vec<_>>()
    );
}

/// A single-column page of ordinary prose (lines spanning most of the body
/// width at varying right edges) must NOT be split into columns — there is
/// no empty corridor for any line to leave clear.
#[test]
fn single_column_prose_has_no_gutter() {
    let pw = 612.0;
    let mut spans = Vec::new();
    let mut y = 700.0;
    let widths = [430.0, 460.0, 410.0, 470.0, 440.0, 455.0, 425.0, 465.0];
    for w in widths {
        spans.push(span("a single column prose line of body text", 80.0, y, w));
        y -= 14.0;
    }
    let page = build_structured_page(0, pw, 792.0, spans);
    let cols: Vec<Option<usize>> = page.regions.iter().map(|r| r.column_index).collect();
    assert!(
        cols.iter().all(|c| c.is_none()),
        "single-column prose wrongly split into columns: {cols:?}"
    );
}
