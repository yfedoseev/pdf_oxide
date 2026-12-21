use super::*;

fn cell(x1: f32, y1: f32, x2: f32, y2: f32) -> IntersectionCell {
    IntersectionCell { x1, y1, x2, y2 }
}

fn line_of_text(x: f32, y: f32, width: f32) -> TextSpan {
    TextSpan {
        text: "Part two heading".to_string(),
        bbox: crate::geometry::Rect::new(x, y, width, 8.0),
        font_size: 8.0,
        ..Default::default()
    }
}

fn v(x: f32, start: f32, end: f32) -> Edge {
    Edge {
        coord: x,
        start,
        end,
    }
}

/// A two-column grid at y 100..140, and above it a frame-wide cell at
/// y 140..160 holding a line of text (group 0 is the cell, group 1 the
/// grid's four cells).
fn page() -> (Vec<Vec<usize>>, Vec<IntersectionCell>, Vec<TextSpan>) {
    let cells = vec![
        cell(100.0, 140.0, 300.0, 160.0),
        cell(100.0, 100.0, 200.0, 120.0),
        cell(200.0, 100.0, 300.0, 120.0),
        cell(100.0, 120.0, 200.0, 140.0),
        cell(200.0, 120.0, 300.0, 140.0),
    ];
    (vec![vec![0], vec![1, 2, 3, 4]], cells, vec![line_of_text(110.0, 146.0, 120.0)])
}

/// The frame's sides drawn through the cell make it the grid's title row.
#[test]
fn test_a_frame_cell_with_drawn_sides_heads_the_grid_below() {
    let (groups, cells, spans) = page();
    let sides = [
        v(100.0, 100.0, 160.0),
        v(300.0, 100.0, 160.0),
        v(200.0, 100.0, 140.0),
    ];
    let out = with_title_bands(groups, &cells, &spans, &sides);
    assert_eq!(out.len(), 1, "{out:?}");
    assert!(out[0].contains(&0), "{out:?}");
}

/// The same cell with no rule down its sides is a gap between rules, and
/// the text set in it is no row of the grid.
#[test]
fn test_a_gap_with_undrawn_sides_is_no_title_row() {
    let (groups, cells, spans) = page();
    let sides = [
        v(100.0, 100.0, 140.0),
        v(300.0, 100.0, 140.0),
        v(200.0, 100.0, 140.0),
    ];
    let out = with_title_bands(groups, &cells, &spans, &sides);
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(!out.iter().any(|g| g.contains(&0) && g.len() > 1), "{out:?}");
}
