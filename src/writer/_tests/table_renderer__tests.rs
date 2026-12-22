use super::*;

#[test]
fn test_table_cell_creation() {
    let cell = TableCell::text("Hello");
    assert_eq!(cell.content, "Hello");
    assert_eq!(cell.colspan, 1);
    assert_eq!(cell.rowspan, 1);
}

#[test]
fn test_table_cell_header() {
    let cell = TableCell::header("Title");
    assert!(cell.bold);
    assert_eq!(cell.align, CellAlign::Center);
}

#[test]
fn test_table_cell_spanning() {
    let cell = TableCell::text("Wide").colspan(2).rowspan(3);
    assert_eq!(cell.colspan, 2);
    assert_eq!(cell.rowspan, 3);
}

#[test]
fn test_table_creation() {
    let table = Table::new(vec![
        vec![TableCell::text("A"), TableCell::text("B")],
        vec![TableCell::text("C"), TableCell::text("D")],
    ]);

    assert_eq!(table.num_columns(), 2);
    assert_eq!(table.num_rows(), 2);
}

#[test]
fn test_table_with_header() {
    let table = Table::new(vec![
        vec![TableCell::text("Name"), TableCell::text("Age")],
        vec![TableCell::text("Alice"), TableCell::text("30")],
    ])
    .with_header_row();

    assert!(table.rows[0].is_header);
}

#[test]
fn test_cell_padding() {
    let padding = CellPadding::uniform(10.0);
    assert_eq!(padding.horizontal(), 20.0);
    assert_eq!(padding.vertical(), 20.0);

    let asym = CellPadding::symmetric(5.0, 10.0);
    assert_eq!(asym.horizontal(), 10.0);
    assert_eq!(asym.vertical(), 20.0);
}

#[test]
fn test_borders() {
    let borders = Borders::all(TableBorderStyle::medium());
    assert!(borders.top.is_some());
    assert!(borders.right.is_some());
    assert!(borders.bottom.is_some());
    assert!(borders.left.is_some());

    let horiz = Borders::horizontal(TableBorderStyle::thin());
    assert!(horiz.top.is_some());
    assert!(horiz.bottom.is_some());
    assert!(horiz.left.is_none());
    assert!(horiz.right.is_none());
}

#[test]
fn test_column_width_types() {
    let _auto = ColumnWidth::Auto;
    let _fixed = ColumnWidth::Fixed(100.0);
    let _percent = ColumnWidth::Percent(25.0);
    let _weight = ColumnWidth::Weight(1.0);
}

#[test]
fn test_table_style_presets() {
    let minimal = TableStyle::minimal();
    assert!(minimal.cell_borders.top.is_none());
    assert!(minimal.outer_border.is_none());

    let bordered = TableStyle::bordered();
    assert!(bordered.outer_border.is_some());
}

#[test]
fn test_table_layout_calculation() {
    let table = Table::new(vec![
        vec![TableCell::text("Name"), TableCell::text("Value")],
        vec![TableCell::text("Test"), TableCell::text("123")],
    ]);

    let metrics = SimpleFontMetrics::default();
    let layout = table.calculate_layout(400.0, &metrics);

    assert_eq!(layout.column_widths.len(), 2);
    assert_eq!(layout.row_heights.len(), 2);
    assert!(layout.total_width > 0.0);
    assert!(layout.total_height > 0.0);
}

#[test]
fn test_text_wrapping() {
    let metrics = SimpleFontMetrics::default();
    let lines = wrap_text("Hello World", 100.0, 12.0, &metrics);
    assert!(!lines.is_empty());
}

#[test]
fn test_empty_table() {
    let table = Table::empty();
    assert!(table.is_empty());
    assert_eq!(table.num_columns(), 0);
    assert_eq!(table.num_rows(), 0);
}

#[test]
fn test_cell_alignments() {
    let left = TableCell::text("Left").align(CellAlign::Left);
    let center = TableCell::text("Center").align(CellAlign::Center);
    let right = TableCell::number("123");

    assert_eq!(left.align, CellAlign::Left);
    assert_eq!(center.align, CellAlign::Center);
    assert_eq!(right.align, CellAlign::Right);
}

#[test]
fn test_row_creation() {
    let row = TableRow::new(vec![TableCell::text("A"), TableCell::text("B")]);
    assert_eq!(row.cells.len(), 2);
    assert!(!row.is_header);

    let header = TableRow::header(vec![TableCell::text("Name"), TableCell::text("Value")]);
    assert!(header.is_header);
}

#[test]
fn test_striped_table() {
    let style = TableStyle::new().striped(0.95, 0.95, 0.95);
    assert!(style.stripe_color.is_some());
}

#[test]
fn test_multi_line_cell_layout_stores_wrapped_lines() {
    // A cell with content that must wrap into multiple lines.
    let long = "The quick brown fox jumps over the lazy dog";
    let table = Table::new(vec![vec![TableCell::text(long), TableCell::text("short")]])
        .with_column_widths(vec![ColumnWidth::Fixed(60.0), ColumnWidth::Fixed(80.0)]);

    let metrics = SimpleFontMetrics::default();
    let layout = table.calculate_layout(140.0, &metrics);

    // cell_layouts must mirror the cells grid.
    assert_eq!(layout.cell_layouts.len(), 1);
    assert_eq!(layout.cell_layouts[0].len(), 2);

    // First cell should wrap to > 1 line; second cell stays on 1 line.
    assert!(
        layout.cell_layouts[0][0].lines.len() > 1,
        "expected multi-line wrap, got {} lines: {:?}",
        layout.cell_layouts[0][0].lines.len(),
        layout.cell_layouts[0][0].lines
    );
    assert_eq!(layout.cell_layouts[0][1].lines.len(), 1);

    // Line widths must match the line count for every cell.
    for row in &layout.cell_layouts {
        for cell in row {
            assert_eq!(
                cell.lines.len(),
                cell.line_widths.len(),
                "lines and line_widths must be parallel"
            );
        }
    }

    // Row height must scale with the wrapped line count.
    // With >=2 lines and font_size 10 (default style), text_height alone
    // exceeds the minimum `font_size * 1.5` floor.
    let expected_min = 2.0 * (layout.cell_layouts[0][0].lines.len() as f32) * 0.5;
    assert!(layout.row_heights[0] > expected_min);
}

#[test]
fn test_multi_line_render_emits_one_tj_per_line() {
    use super::super::content_stream::ContentStreamBuilder;

    // Force wrap by choosing a narrow column.
    let long = "alpha beta gamma delta epsilon zeta eta theta";
    let table = Table::new(vec![vec![TableCell::text(long)]])
        .with_column_widths(vec![ColumnWidth::Fixed(40.0)]);

    let metrics = SimpleFontMetrics::default();
    let layout = table.calculate_layout(40.0, &metrics);
    let expected_lines = layout.cell_layouts[0][0].lines.len();
    assert!(expected_lines >= 3, "fixture must wrap to >=3 lines to be meaningful");

    // Render to a content stream and count `Tj` text-show operations.
    let mut builder = ContentStreamBuilder::new();
    table
        .render(&mut builder, 0.0, 800.0, &layout)
        .expect("render");

    let bytes = builder.build().expect("build content stream");
    let text = String::from_utf8_lossy(&bytes);
    let tj_count = text.matches(" Tj").count();

    assert_eq!(
        tj_count, expected_lines,
        "expected {} Tj operations (one per wrapped line), got {}\n--- stream ---\n{}",
        expected_lines, tj_count, text
    );
}

#[test]
fn test_to_content_elements_emits_text_per_line() {
    // The fluent-builder path: to_content_elements must emit one
    // ContentElement::Text per wrapped line per cell, using the measured
    // line width for alignment.
    use crate::elements::ContentElement;

    let long = "alpha beta gamma delta epsilon zeta eta theta";
    let table = Table::new(vec![vec![TableCell::text(long), TableCell::text("x")]])
        .with_column_widths(vec![ColumnWidth::Fixed(40.0), ColumnWidth::Fixed(40.0)]);

    let metrics = SimpleFontMetrics::default();
    let layout = table.calculate_layout(80.0, &metrics);
    let expected_lines_col0 = layout.cell_layouts[0][0].lines.len();
    assert!(expected_lines_col0 >= 2, "fixture must wrap >=2 lines");

    let elements = table.to_content_elements(0.0, 800.0, &layout);
    let texts: Vec<_> = elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();

    // One Text per non-empty line per cell (cell 0 wraps, cell 1 is 1 line).
    assert_eq!(texts.len(), expected_lines_col0 + 1);

    // Every text bbox must stay inside the table horizontally.
    for t in &texts {
        assert!(t.bbox.x >= 0.0 - 0.01);
        assert!(t.bbox.x + t.bbox.width <= 80.0 + 0.01);
    }

    // Lines within a cell stack top-down (y decreasing).
    let col0_lines: Vec<_> = texts.iter().take(expected_lines_col0).collect();
    for pair in col0_lines.windows(2) {
        assert!(
            pair[1].bbox.y < pair[0].bbox.y,
            "multi-line cell lines must move down: {} then {}",
            pair[0].bbox.y,
            pair[1].bbox.y
        );
    }
}

#[test]
fn test_to_content_elements_path_for_backgrounds_and_borders() {
    use crate::elements::ContentElement;

    let mut style = TableStyle::new().striped(0.9, 0.9, 0.9);
    style.outer_border = Some(TableBorderStyle::medium());

    let table = Table::new(vec![
        vec![TableCell::text("a"), TableCell::text("b")],
        vec![TableCell::text("c"), TableCell::text("d")],
    ])
    .with_style(style)
    .with_column_widths(vec![ColumnWidth::Fixed(60.0), ColumnWidth::Fixed(60.0)]);

    let metrics = SimpleFontMetrics::default();
    let layout = table.calculate_layout(120.0, &metrics);
    let elements = table.to_content_elements(0.0, 800.0, &layout);

    let paths: Vec<_> = elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Path(p) => Some(p),
            _ => None,
        })
        .collect();

    // At least one stripe fill on row 1 + 4 cell borders per cell ×
    // 4 cells + outer border. Check the fill/stroke mix is plausible.
    let fills = paths.iter().filter(|p| p.fill_color.is_some()).count();
    let strokes = paths.iter().filter(|p| p.stroke_color.is_some()).count();
    assert!(fills >= 2, "expected stripe fills on row 1 cells, got {}", fills);
    assert!(strokes >= 1, "expected at least outer border stroke, got {}", strokes);

    // Reading order must be monotone — tables are emitted in drawing
    // order so later overlays paint on top of earlier ones.
    let orders: Vec<_> = elements.iter().filter_map(|e| e.reading_order()).collect();
    for pair in orders.windows(2) {
        assert!(pair[1] > pair[0], "reading_order must increase: {:?}", orders);
    }
}

#[test]
fn test_alignment_offsets_per_line_width() {
    // Single-line cells in a single row, each with its own alignment.
    // Verify the emitted Tm x-offset matches cell_x + alignment maths
    // applied to the MEASURED line width, not the column content width.
    use super::super::content_stream::ContentStreamBuilder;

    let table = Table::new(vec![vec![
        TableCell::text("L").align(CellAlign::Left),
        TableCell::text("C").align(CellAlign::Center),
        TableCell::text("R").align(CellAlign::Right),
    ]])
    .with_column_widths(vec![
        ColumnWidth::Fixed(60.0),
        ColumnWidth::Fixed(60.0),
        ColumnWidth::Fixed(60.0),
    ])
    .with_style(TableStyle::new().cell_padding(CellPadding::uniform(0.0)));

    let metrics = SimpleFontMetrics::default();
    let layout = table.calculate_layout(180.0, &metrics);

    let mut builder = ContentStreamBuilder::new();
    table
        .render(&mut builder, 0.0, 800.0, &layout)
        .expect("render");
    let bytes = builder.build().expect("build");
    let text = String::from_utf8_lossy(&bytes);

    // Extract all `a b c d e f Tm` operations and grab the e component
    // (x-offset). We expect three, corresponding to the three cells in
    // left→center→right order.
    let tm_xs: Vec<f32> = text
        .lines()
        .filter_map(|l| l.strip_suffix(" Tm"))
        .filter_map(|prefix| {
            let parts: Vec<&str> = prefix.split_whitespace().collect();
            if parts.len() == 6 {
                parts[4].parse::<f32>().ok()
            } else {
                None
            }
        })
        .collect();

    assert_eq!(tm_xs.len(), 3, "expected 3 Tm ops, got {}: {:?}", tm_xs.len(), tm_xs);

    // Column widths all 60.0, padding zero, single-char content.
    // Left:  x = 0
    // Center: x = 60 + (60 - line_width) / 2  = 60 + (60 - 5) / 2 = 87.5
    // Right:  x = 120 + (60 - line_width)     = 120 + 55 = 175
    // Single char "L"/"C"/"R" at default metrics = 1 * 10 * 0.5 = 5.0
    let char_w = 5.0f32;
    let left_expected = 0.0;
    let center_expected = 60.0 + (60.0 - char_w) / 2.0;
    let right_expected = 120.0 + 60.0 - char_w;

    assert!((tm_xs[0] - left_expected).abs() < 0.01, "left x={}", tm_xs[0]);
    assert!((tm_xs[1] - center_expected).abs() < 0.01, "center x={}", tm_xs[1]);
    assert!((tm_xs[2] - right_expected).abs() < 0.01, "right x={}", tm_xs[2]);
}
