use super::*;
use crate::model::Color;

fn filled(x: f32, y: f32, w: f32, h: f32, c: Color) -> crate::elements::PathContent {
    let mut p = crate::elements::PathContent::rect(x, y, w, h).with_fill(c);
    p.stroke_color = None;
    p
}

/// A box only filled in white bounds no cell; a grey one does, and so
/// does a white one drawn over a coloured fill.
#[test]
fn test_a_white_fill_only_box_draws_no_edges() {
    let white = Color::new(1.0, 1.0, 1.0);
    let (h, v) = extract_edges(&[filled(72.0, 700.0, 236.0, 10.9, white)]);
    assert!(h.is_empty() && v.is_empty(), "white box: {h:?} {v:?}");
    let (h, v) = extract_edges(&[filled(
        72.0,
        700.0,
        236.0,
        10.9,
        Color::new(0.92, 0.92, 0.92),
    )]);
    assert!(!h.is_empty() || !v.is_empty(), "a grey box is a cell");
    let (h, v) = extract_edges(&[
        filled(60.0, 690.0, 260.0, 40.0, Color::new(0.2, 0.3, 0.8)),
        filled(72.0, 700.0, 236.0, 10.9, white),
    ]);
    assert!(
        h.len() + v.len() >= 6,
        "a white box over a coloured one is visible: {h:?} {v:?}"
    );
}

/// A coloured fill of a malformed, huge height is still found under a
/// white box, and costs no band per point of its height.
#[test]
fn test_a_fill_of_huge_height_is_found_under_a_white_box() {
    let white = Color::new(1.0, 1.0, 1.0);
    let (h, v) = extract_edges(&[
        filled(60.0, -1.0e30, 260.0, 2.0e30, Color::new(0.2, 0.3, 0.8)),
        filled(72.0, 700.0, 236.0, 10.9, white),
    ]);
    assert!(h.len() + v.len() >= 2, "the white box over it is visible: {h:?} {v:?}");
}

/// A white box taller than a page of bands, over nothing coloured, paints
/// nothing and bounds no cell, as a short one does.
#[test]
fn test_a_tall_white_box_over_nothing_draws_no_edges() {
    let white = Color::new(1.0, 1.0, 1.0);
    let (h, v) = extract_edges(&[filled(0.0, 0.0, 612.0, 20000.0, white)]);
    assert!(h.is_empty() && v.is_empty(), "{h:?} {v:?}");
}

/// A heat map's lightest row, 0.985 grey, its cells side by side over a
/// row of darker cells of the same widths, is a row of cells; one such
/// box alone paints as the white page does and bounds no cell.
#[test]
fn test_a_heat_maps_lightest_row_over_darker_rows_bounds_its_cells() {
    let light = Color::new(0.985, 0.985, 0.985);
    let dark = Color::new(0.925, 0.925, 0.925);
    let (h, v) = extract_edges(&[
        filled(151.6, 615.9, 63.9, 9.8, light),
        filled(215.5, 615.9, 26.1, 9.8, light),
        filled(151.6, 606.1, 63.9, 9.8, dark),
        filled(215.5, 606.1, 26.1, 9.8, dark),
    ]);
    assert!(h.len() + v.len() >= 16, "every box bounds a cell: {h:?} {v:?}");
    let (h, v) = extract_edges(&[filled(151.6, 615.9, 63.9, 9.8, light)]);
    assert!(h.is_empty() && v.is_empty(), "{h:?} {v:?}");
}

/// The white cells of a line-item row, side by side under the dark cells
/// of the header row of their widths, bound their cells.
#[test]
fn test_white_cells_under_a_drawn_header_row_bound_their_cells() {
    let white = Color::new(1.0, 1.0, 1.0);
    let dark = Color::new(0.24, 0.24, 0.23);
    let (h, v) = extract_edges(&[
        filled(71.3, 700.0, 298.8, 24.0, dark),
        filled(370.1, 700.0, 56.7, 24.0, dark),
        filled(71.3, 660.8, 298.8, 39.2, white),
        filled(370.1, 660.8, 56.7, 39.2, white),
    ]);
    assert!(h.len() + v.len() >= 16, "{h:?} {v:?}");
}

/// Every white row of a line-item table bounds its cells, the rows under
/// the first too: their columns of boxes reach the dark header row.
#[test]
fn test_white_rows_under_the_first_reach_the_header_through_their_column() {
    let white = Color::new(1.0, 1.0, 1.0);
    let dark = Color::new(0.24, 0.24, 0.23);
    let mut boxes = vec![
        filled(71.3, 700.0, 298.8, 24.0, dark),
        filled(370.1, 700.0, 56.7, 24.0, dark),
    ];
    for k in 1..=3 {
        let y = 700.0 - 20.0 * k as f32;
        boxes.push(filled(71.3, y, 298.8, 20.0, white));
        boxes.push(filled(370.1, y, 56.7, 20.0, white));
    }
    let (h, v) = extract_edges(&boxes);
    assert!(h.len() + v.len() >= 32, "every box bounds a cell: {h:?} {v:?}");
}

/// White cells under one dark header bar drawn across both their
/// columns bound their cells: the bar heads every column it covers.
#[test]
fn test_white_cells_under_one_header_bar_across_their_columns_bound_their_cells() {
    let white = Color::new(1.0, 1.0, 1.0);
    let dark = Color::new(0.24, 0.24, 0.23);
    let (h, v) = extract_edges(&[
        filled(71.3, 700.0, 355.5, 24.0, dark),
        filled(71.3, 680.0, 298.8, 20.0, white),
        filled(370.1, 680.0, 56.7, 20.0, white),
        filled(71.3, 660.0, 298.8, 20.0, white),
        filled(370.1, 660.0, 56.7, 20.0, white),
    ]);
    assert!(h.len() + v.len() >= 20, "every box bounds a cell: {h:?} {v:?}");
}

/// Two callouts set edge to edge, bar against bar and body against
/// body, draw a grid of two columns: from their paths alone they are a
/// table's header row over its body row, and are read as one.
#[test]
fn test_two_callouts_edge_to_edge_draw_a_grid() {
    let white = Color::new(1.0, 1.0, 1.0);
    let bar = Color::new(0.2, 0.3, 0.7);
    let (h, v) = extract_edges(&[
        filled(72.0, 700.0, 200.0, 18.0, bar),
        filled(72.0, 640.0, 200.0, 60.0, white),
        filled(272.0, 700.0, 200.0, 18.0, bar),
        filled(272.0, 640.0, 200.0, 60.0, white),
    ]);
    assert!(h.len() + v.len() >= 16, "{h:?} {v:?}");
}

/// Two callouts side by side, each a coloured bar over a white body,
/// are no grid: each bar stands alone in its row.
#[test]
fn test_two_callouts_side_by_side_bound_only_their_bars() {
    let white = Color::new(1.0, 1.0, 1.0);
    let bar = Color::new(0.2, 0.3, 0.7);
    let (h, v) = extract_edges(&[
        filled(72.0, 700.0, 200.0, 18.0, bar),
        filled(72.0, 640.0, 200.0, 60.0, white),
        filled(300.0, 700.0, 200.0, 18.0, bar),
        filled(300.0, 640.0, 200.0, 60.0, white),
    ]);
    assert_eq!(h.len() + v.len(), 8, "only the bars are boxes: {h:?} {v:?}");
}

/// A callout's white body under its coloured title bar, alone in its
/// row, is no cell; nor are a paragraph's near-white shaded lines, edge
/// to edge in one column.
#[test]
fn test_a_callout_body_and_near_white_line_shading_bound_no_cells() {
    let white = Color::new(1.0, 1.0, 1.0);
    let bar = Color::new(0.2, 0.3, 0.7);
    let (h, v) = extract_edges(&[
        filled(72.0, 700.0, 300.0, 18.0, bar),
        filled(72.0, 640.0, 300.0, 60.0, white),
    ]);
    assert_eq!(h.len() + v.len(), 4, "only the bar is a box: {h:?} {v:?}");
    let shade = Color::new(0.99, 0.99, 0.99);
    let lines: Vec<_> = (0..6)
        .map(|k| filled(45.4, 700.0 - 10.9 * k as f32, 251.6, 10.9, shade))
        .collect();
    let (h, v) = extract_edges(&lines);
    assert!(h.is_empty() && v.is_empty(), "{h:?} {v:?}");
}

/// A thin white bar is a rule though nothing coloured is passed under it:
/// a caller may hand over the rules without the fills they are drawn on.
#[test]
fn test_a_thin_white_bar_is_a_rule_without_the_fill_under_it() {
    let white = Color::new(1.0, 1.0, 1.0);
    let (h, _) = extract_edges(&[filled(72.0, 700.0, 236.0, 0.8, white)]);
    assert!(!h.is_empty(), "the bar is a row rule");
}
