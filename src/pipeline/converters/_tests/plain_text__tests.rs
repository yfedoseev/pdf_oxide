use super::*;
use crate::geometry::Rect;
use crate::layout::{Color, FontWeight, TextSpan};
use crate::pipeline::converters::span_in_table;

fn make_span(text: &str, x: f32, y: f32) -> OrderedTextSpan {
    OrderedTextSpan::new(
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
            mcid: None,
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
        },
        0,
    )
}

#[test]
fn test_empty_spans() {
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();
    let result = converter.convert(&[], &config).unwrap();
    assert_eq!(result, "");
}

#[test]
fn test_single_line() {
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span("Hello world", 0.0, 100.0)];
    let result = converter.convert(&spans, &config).unwrap();
    assert_eq!(result, "Hello world\n");
}

#[test]
fn test_paragraph_break() {
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();
    let mut spans = vec![
        make_span("First paragraph", 0.0, 100.0),
        make_span("Second paragraph", 0.0, 50.0), // Large gap indicates new paragraph
    ];
    spans[1].reading_order = 1;

    let result = converter.convert(&spans, &config).unwrap();
    assert!(result.contains("\n\n"));
}

/// Two columns that arrive one after the other, their lines aligned row
/// for row: set out as rows by default (a table's shape), kept as columns
/// when the page is known to be columns of prose.
#[test]
fn test_columns_of_prose_are_not_set_out_as_rows_when_kept() {
    let mut spans = Vec::new();
    for (g, x) in [(0usize, 0.0f32), (1, 300.0)] {
        for row in 0..3 {
            let mut s = make_span(&format!("c{g}r{row}"), x, 100.0 - 14.0 * row as f32);
            s.reading_order = g * 3 + row;
            s.group_id = Some(g);
            spans.push(s);
        }
    }
    let config = TextPipelineConfig::default();
    let rows = PlainTextConverter::new().convert(&spans, &config).unwrap();
    assert!(rows.contains("c0r0 c1r0"), "default sets out rows: {rows:?}");
    let columns = PlainTextConverter::new()
        .with_columns_kept(true)
        .convert(&spans, &config)
        .unwrap();
    let at = |t: &str| columns.find(t).unwrap();
    assert!(at("c0r2") < at("c1r0"), "{columns:?}");
    assert!(!columns.contains("c0r0 c1r0"), "{columns:?}");
}

// ============================================================================
// Table rendering tests
// ============================================================================

use crate::structure::table_extractor::{TableCell, TableRow};

#[test]
fn test_render_table_text_basic() {
    let mut table = Table::new();
    let mut row1 = TableRow::new(false);
    row1.add_cell(TableCell::new("A".to_string(), false));
    row1.add_cell(TableCell::new("B".to_string(), false));
    table.add_row(row1);

    let mut row2 = TableRow::new(false);
    row2.add_cell(TableCell::new("C".to_string(), false));
    row2.add_cell(TableCell::new("D".to_string(), false));
    table.add_row(row2);

    let result = PlainTextConverter::render_table_text(&table);
    assert_eq!(result, "A   B\nC   D\n");
}

#[test]
fn test_render_table_text_empty() {
    let table = Table::new();
    let result = PlainTextConverter::render_table_text(&table);
    assert_eq!(result, "");
}

#[test]
fn test_render_table_text_trims_whitespace() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("  padded  ".to_string(), false));
    table.add_row(row);

    let result = PlainTextConverter::render_table_text(&table);
    assert_eq!(result, "padded\n");
}

#[test]
fn test_convert_with_tables_renders_tab_delimited() {
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("X".to_string(), false));
    row.add_cell(TableCell::new("Y".to_string(), false));
    table.add_row(row);

    let result = converter
        .convert_with_tables(&[], &[table], &config)
        .unwrap();

    assert!(
        result.contains("X") && result.contains("Y") && !result.contains('\t'),
        "Should contain space-padded cells (no tabs): {:?}",
        result,
    );
}

#[test]
fn test_convert_with_tables_mixed_content() {
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    let mut span_before = make_span("Before", 10.0, 200.0);
    span_before.reading_order = 0;

    // Span inside table region whose text matches table cell content
    // (not an orphan — should be absorbed by the table rendering).
    let mut span_in_table = make_span("Cell", 50.0, 70.0);
    span_in_table.reading_order = 1;

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Cell".to_string(), false));
    table.add_row(row);

    let result = converter
        .convert_with_tables(&[span_before, span_in_table], &[table], &config)
        .unwrap();

    assert!(result.contains("Before"), "Should contain text before table");
    assert!(result.contains("Cell"), "Should contain table cell");
}

#[test]
fn test_convert_with_tables_no_tables_same_as_convert() {
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span("Hello", 0.0, 100.0)];

    let result_convert = converter.convert(&spans, &config).unwrap();
    let result_with_tables = converter.convert_with_tables(&spans, &[], &config).unwrap();

    assert_eq!(result_convert, result_with_tables);
}

#[test]
fn test_span_in_table_plain_text() {
    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));

    let inside = make_span("inside", 50.0, 70.0);
    let outside = make_span("outside", 500.0, 500.0);

    assert_eq!(span_in_table(&inside, &[table.clone()]), Some(0));
    assert_eq!(span_in_table(&outside, &[table]), None);
}

#[test]
fn test_span_in_table_no_bbox() {
    let table = Table::new(); // No bbox
    let span = make_span("text", 50.0, 70.0);

    assert_eq!(span_in_table(&span, &[table]), None);
}

/// Helper: create a span with explicit width (for gap detection tests).
fn make_span_with_width(text: &str, x: f32, y: f32, width: f32) -> OrderedTextSpan {
    OrderedTextSpan::new(
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, width, 12.0),
            font_name: "Test".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
            mcid: None,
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
        },
        0,
    )
}

#[test]
fn test_no_concatenation_label_and_currency() {
    // "Subtotal" span followed by "$1,250.00" span with a small gap.
    // Pipeline output should have "Subtotal $1,250.00" with space.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // "Subtotal" at x=100, width=80 -> ends at x=180
    // "$1,250.00" at x=185          -> gap of 5pt (> 12*0.15 = 1.8pt)
    let mut span1 = make_span_with_width("Subtotal", 100.0, 200.0, 80.0);
    span1.reading_order = 0;
    let mut span2 = make_span_with_width("$1,250.00", 185.0, 200.0, 55.0);
    span2.reading_order = 1;

    let result = converter.convert(&[span1, span2], &config).unwrap();
    assert!(
        result.contains("Subtotal $1,250.00"),
        "Should insert space between label and currency: {:?}",
        result,
    );
    assert!(
        !result.contains("Subtotal$1,250.00"),
        "Should NOT concatenate label and currency without space: {:?}",
        result,
    );
}

#[test]
fn test_box_label_above_value_gets_space() {
    // Form box: label "49" at y=930.8, value "$0.00" at y=927.9.
    // Y-diff is 2.9pt — within same-line threshold (font_size*0.5 = 4.0)
    // but they overlap horizontally (label sits ABOVE value).
    // Should produce "49 $0.00", not "49$0.00".
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // "49" at x=100, y=930.8, width=12 (small box label)
    let mut span1 = make_span_with_width("49", 100.0, 930.8, 12.0);
    span1.span.font_size = 8.0;
    span1.reading_order = 0;

    // "$0.00" at x=100, y=927.9, width=30 (value directly below label)
    let mut span2 = make_span_with_width("$0.00", 100.0, 927.9, 30.0);
    span2.span.font_size = 8.0;
    span2.reading_order = 1;

    let result = converter.convert(&[span1, span2], &config).unwrap();
    assert!(
        result.contains("49 $0.00"),
        "Should insert space between stacked box label and value: {:?}",
        result,
    );
}

#[test]
fn test_orphaned_spans_in_table_region_preserved() {
    // Form: table detected by vector lines covers a region with dollar
    // values, but the table's cell text doesn't include all the values.
    // Orphaned spans (in table bbox but not in table cell text) should
    // still appear in the output.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Table covers region x=50..250, y=100..300
    let mut table = Table::new();
    table.bbox = Some(Rect::new(50.0, 100.0, 200.0, 200.0));
    table.col_count = 2;
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Gross revenue".to_string(), false));
    row.add_cell(TableCell::new("".to_string(), false)); // empty cell!
    table.add_row(row);

    // Span BEFORE table
    let mut span_before = make_span("John Doe", 10.0, 400.0);
    span_before.reading_order = 0;

    // Span INSIDE table region - text IS in table cells
    let mut span_in_table = make_span("Gross revenue", 60.0, 250.0);
    span_in_table.reading_order = 1;

    // Span INSIDE table region - text NOT in any cell (orphaned)
    let mut orphan_span = make_span_with_width("85432.50", 150.0, 200.0, 50.0);
    orphan_span.reading_order = 2;

    // Another orphan
    let mut orphan_span2 = make_span_with_width("42716.25", 150.0, 170.0, 50.0);
    orphan_span2.reading_order = 3;

    let result = converter
        .convert_with_tables(
            &[span_before, span_in_table, orphan_span, orphan_span2],
            &[table],
            &config,
        )
        .unwrap();

    assert!(
        result.contains("85432.50"),
        "Orphaned span '85432.50' should appear in output: {:?}",
        result,
    );
    assert!(
        result.contains("42716.25"),
        "Orphaned span '42716.25' should appear in output: {:?}",
        result,
    );
    assert!(
        result.contains("Gross revenue"),
        "Table cell content should appear: {:?}",
        result,
    );
}

#[test]
fn test_orphaned_spans_inserted_at_correct_y_position() {
    // Orphaned spans should be inserted at their correct Y-position in the
    // text flow, not appended at the very end.
    //
    // Layout:
    //   "Header" at y=500 (above table)
    //   Table region y=200..400 containing orphans:
    //     "Value1" at y=350, "Value2" at y=300
    //   "Footer" at y=100 (below table)
    //
    // Expected order: Header, [table], Value1, Value2, Footer
    // NOT:            Header, [table], Footer, Value1, Value2
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Table covers region x=50..250, y=200..400
    let mut table = Table::new();
    table.bbox = Some(Rect::new(50.0, 200.0, 200.0, 200.0));
    table.col_count = 1;
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Label".to_string(), false));
    table.add_row(row);

    // Header span above the table
    let mut span_header = make_span("Header", 10.0, 500.0);
    span_header.reading_order = 0;

    // Span inside table that matches table cell (not orphaned)
    let mut span_label = make_span("Label", 60.0, 380.0);
    span_label.reading_order = 1;

    // Orphaned span at y=350 (inside table region, not in rendered table)
    let mut orphan1 = make_span_with_width("Value1", 150.0, 350.0, 50.0);
    orphan1.reading_order = 2;

    // Orphaned span at y=300 (inside table region, not in rendered table)
    let mut orphan2 = make_span_with_width("Value2", 150.0, 300.0, 50.0);
    orphan2.reading_order = 3;

    // Footer span below the table
    let mut span_footer = make_span("Footer", 10.0, 100.0);
    span_footer.reading_order = 4;

    let result = converter
        .convert_with_tables(
            &[span_header, span_label, orphan1, orphan2, span_footer],
            &[table],
            &config,
        )
        .unwrap();

    assert_eq!(result, "Header\n\nLabel\nValue1 Value2\nFooter\n");
}

/// A value that a table leaves out stands in the middle of a line that was
/// drawn beside the table: it is a word of its own there too.
#[test]
fn test_a_run_a_table_leaves_out_does_not_touch_the_next_word() {
    let mut table = Table::new();
    table.bbox = Some(Rect::new(300.0, 200.0, 200.0, 200.0));
    table.col_count = 1;
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Label".to_string(), false));
    table.add_row(row);

    let runs = [
        make_span_with_width("Label", 310.0, 380.0, 30.0),
        make_span_with_width("first", 50.0, 352.0, 30.0),
        make_span_with_width("second", 50.0, 340.0, 30.0),
        make_span_with_width("Value", 310.0, 352.0, 30.0),
    ];
    let runs: Vec<OrderedTextSpan> = runs
        .into_iter()
        .enumerate()
        .map(|(order, mut run)| {
            run.reading_order = order;
            run
        })
        .collect();

    let text = PlainTextConverter::new()
        .convert_with_tables(&runs, &[table], &TextPipelineConfig::default())
        .unwrap();
    assert_eq!(text, "Label\nfirst Value second\n");
}

#[test]
fn test_orphan_overlapping_fragments_no_spurious_space() {
    // Same overlapping-fragment defect as the main converter path, but in
    // the in-table orphan-recovery path: a value drawn as a Td-chain of
    // runs lands inside a detected table region without matching any cell,
    // so the spans become orphans. Adjacent orphan fragments whose boxes
    // overlap are one continuous run the producer split; joining them with
    // a space would break the word ("DELT" + "A" -> "DELT A").
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Table region x=50..250, y=100..300, with a cell that does NOT contain
    // the fragment text, forcing the fragments to be treated as orphans.
    let mut table = Table::new();
    table.bbox = Some(Rect::new(50.0, 100.0, 200.0, 200.0));
    table.col_count = 1;
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Label".to_string(), false));
    table.add_row(row);

    // "DELT" ends at x = 100 + 30 = 130; "A" starts at 129.5 (overlap),
    // same Y (y=200), both inside the table region.
    let mut frag1 = make_span_with_width("DELT", 100.0, 200.0, 30.0);
    frag1.reading_order = 0;
    let mut frag2 = make_span_with_width("A", 129.5, 200.0, 8.0);
    frag2.reading_order = 1;

    let result = converter
        .convert_with_tables(&[frag1, frag2], &[table], &config)
        .unwrap();

    assert!(result.contains("DELTA"), "overlapping orphan fragments must join: {:?}", result,);
    assert!(
        !result.contains("DELT A"),
        "no spurious space between overlapping orphan fragments: {:?}",
        result,
    );
}

#[test]
fn test_orphan_gapped_fragments_keep_space() {
    // Counterpart to the overlap case: orphan fragments on the same line
    // with a real horizontal gap are distinct tokens and must keep their
    // space ("Field" + wide gap + "Value" -> "Field Value").
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    let mut table = Table::new();
    table.bbox = Some(Rect::new(50.0, 100.0, 400.0, 200.0));
    table.col_count = 1;
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Label".to_string(), false));
    table.add_row(row);

    // "Field" ends at x = 100 + 40 = 140; "Value" starts at 200 (60pt gap).
    let mut frag1 = make_span_with_width("Field", 100.0, 200.0, 40.0);
    frag1.reading_order = 0;
    let mut frag2 = make_span_with_width("Value", 200.0, 200.0, 40.0);
    frag2.reading_order = 1;

    let result = converter
        .convert_with_tables(&[frag1, frag2], &[table], &config)
        .unwrap();

    assert!(
        result.contains("Field Value"),
        "gapped orphan fragments must keep their space: {:?}",
        result,
    );
}

#[test]
fn test_no_extra_space_when_overlapping_spans() {
    // Spans with overlapping/touching bboxes should NOT get an extra space.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // "Hello" at x=100, width=30 -> ends at x=130
    // "World" at x=130           -> gap of 0 (touching)
    let mut span1 = make_span_with_width("Hello ", 100.0, 200.0, 30.0);
    span1.reading_order = 0;
    let mut span2 = make_span_with_width("World", 130.0, 200.0, 30.0);
    span2.reading_order = 1;

    let result = converter.convert(&[span1, span2], &config).unwrap();
    assert_eq!(result, "Hello World\n");
}

#[test]
fn test_split_line_not_misdetected_as_column() {
    // Regression: one line of text is emitted as several spans in distinct
    // reading-order groups, with adjacent spans overlapping by a fraction
    // of a point. Here "ALPHA BETA GAMMA
    // DELT" (group 0) is continued by "A EP" + "SILON" (group 1) on the SAME
    // row. The columnar detector used to treat group 1 (two spans sharing a
    // Y) as a vertical column and interleave it, hoisting "A EP" to the front
    // ("A EP ALPHA ... DELT SILON"). A real column has one cell per row, so a
    // group whose spans share a row must not be a column candidate.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    let mut header = make_span_with_width("Header", 35.0, 634.0, 64.0);
    header.reading_order = 0;
    header.group_id = Some(0);
    // wide span ending at x≈138
    let mut name_a = make_span_with_width("ALPHA BETA GAMMA DELT", 35.0, 622.0, 103.0);
    name_a.reading_order = 1;
    name_a.group_id = Some(0);
    let mut row_c = make_span_with_width("LabelC", 35.0, 606.0, 30.0);
    row_c.reading_order = 2;
    row_c.group_id = Some(0);
    let mut row_d = make_span_with_width("LabelD", 35.0, 578.0, 51.0);
    row_d.reading_order = 3;
    row_d.group_id = Some(0);
    // group 1: two fragments on the SAME row (y=622), overlapping group 0
    let mut frag_a = make_span_with_width("A EP", 137.7, 622.0, 18.4);
    frag_a.reading_order = 4;
    frag_a.group_id = Some(1);
    let mut frag_b = make_span_with_width("SILON", 155.5, 622.0, 15.1);
    frag_b.reading_order = 5;
    frag_b.group_id = Some(1);
    let mut right_c = make_span_with_width("RightC", 167.0, 606.0, 66.0);
    right_c.reading_order = 6;
    right_c.group_id = Some(1);

    let spans = vec![header, name_a, row_c, row_d, frag_a, frag_b, right_c];
    let result = converter.convert(&spans, &config).unwrap();

    // Reconstructed left-to-right, the fragments form one word: DELT + A EP +
    // SILON = "DELTA EPSILON". Order preserved, no spurious mid-word space.
    assert!(
        result.contains("ALPHA BETA GAMMA DELTA EPSILON"),
        "name should read in order with no spurious split: {:?}",
        result,
    );
    assert!(
        !result.contains("A EP ALPHA"),
        "fragment must not be hoisted ahead of the line: {:?}",
        result,
    );
}

#[test]
fn test_overlapping_cross_group_spans_no_spurious_space() {
    // Two same-row spans from different reading-order groups that OVERLAP
    // horizontally are one continuous run the grouping split — they must not
    // get the cross-group "label/value" space.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // "DELT" ends at x = 100 + 30 = 130; "A" starts at 129.5 (overlap).
    let mut s1 = make_span_with_width("DELT", 100.0, 200.0, 30.0);
    s1.reading_order = 0;
    s1.group_id = Some(0);
    let mut s2 = make_span_with_width("A", 129.5, 200.0, 8.0);
    s2.reading_order = 1;
    s2.group_id = Some(1);

    let result = converter.convert(&[s1, s2], &config).unwrap();
    assert!(result.contains("DELTA"), "overlapping fragments must join: {:?}", result);
    assert!(!result.contains("DELT A"), "no spurious cross-group space: {:?}", result);
}

// ============================================================================
// Columnar group reordering tests
// ============================================================================

#[test]
fn test_columnar_groups_merged_into_rows() {
    // Simulates a columnar appointments table:
    //   Group 0 (x=50):  "Name",   "Alice", "Bob",  "Carol"
    //   Group 1 (x=200): "Service", "Checkup", "Consultation", "Follow-up"
    //   Group 2 (x=400): "Date",    "Sep 11, 2025", "Oct 23, 2025", "Nov 17, 2025"
    //
    // Without fix: columns render sequentially (all names, then all services, then all dates).
    // With fix: rows render together (Name Service Date, Alice Checkup Sep 11...).
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Column 1: Names (group_id=0)
    let mut s0 = make_span_with_width("Name", 50.0, 400.0, 60.0);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    let mut s1 = make_span_with_width("Alice", 50.0, 385.0, 40.0);
    s1.reading_order = 1;
    s1.group_id = Some(0);

    let mut s2 = make_span_with_width("Bob", 50.0, 370.0, 40.0);
    s2.reading_order = 2;
    s2.group_id = Some(0);

    let mut s3 = make_span_with_width("Carol", 50.0, 355.0, 40.0);
    s3.reading_order = 3;
    s3.group_id = Some(0);

    // Column 2: Services (group_id=1)
    let mut s4 = make_span_with_width("Service", 200.0, 400.0, 80.0);
    s4.reading_order = 4;
    s4.group_id = Some(1);

    let mut s5 = make_span_with_width("Checkup", 200.0, 385.0, 80.0);
    s5.reading_order = 5;
    s5.group_id = Some(1);

    let mut s6 = make_span_with_width("Consultation", 200.0, 370.0, 100.0);
    s6.reading_order = 6;
    s6.group_id = Some(1);

    let mut s7 = make_span_with_width("Follow-up", 200.0, 355.0, 100.0);
    s7.reading_order = 7;
    s7.group_id = Some(1);

    // Column 3: Dates (group_id=2)
    let mut s8 = make_span_with_width("Date", 400.0, 400.0, 80.0);
    s8.reading_order = 8;
    s8.group_id = Some(2);

    let mut s9 = make_span_with_width("Sep 11, 2025", 400.0, 385.0, 80.0);
    s9.reading_order = 9;
    s9.group_id = Some(2);

    let mut s10 = make_span_with_width("Oct 23, 2025", 400.0, 370.0, 80.0);
    s10.reading_order = 10;
    s10.group_id = Some(2);

    let mut s11 = make_span_with_width("Nov 17, 2025", 400.0, 355.0, 80.0);
    s11.reading_order = 11;
    s11.group_id = Some(2);

    let spans = vec![s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11];
    let result = converter.convert(&spans, &config).unwrap();

    // Verify row-by-row ordering: each header/data row should appear together.
    assert!(
        result.contains("Name") && result.contains("Service") && result.contains("Date"),
        "Should contain all headers: {:?}",
        result,
    );

    // Verify the output is row-by-row by checking each line.
    let lines: Vec<&str> = result.trim().lines().collect();
    assert!(
        lines.len() >= 4,
        "Should have at least 4 lines (header + 3 data rows): {:?}",
        result,
    );

    // Header row: Name, Service, Date all on one line.
    assert!(
        lines[0].contains("Name") && lines[0].contains("Service") && lines[0].contains("Date"),
        "Header row should contain Name, Service, and Date: {:?}",
        lines[0],
    );

    // Data row 1: Alice, Checkup, Sep 11, 2025 all on one line.
    assert!(
        lines[1].contains("Alice")
            && lines[1].contains("Checkup")
            && lines[1].contains("Sep 11, 2025"),
        "Row 1 should contain Alice, Checkup, Sep 11, 2025: {:?}",
        lines[1],
    );

    // Data row 2: Bob, Consultation, Oct 23, 2025 all on one line.
    assert!(
        lines[2].contains("Bob")
            && lines[2].contains("Consultation")
            && lines[2].contains("Oct 23, 2025"),
        "Row 2 should contain Bob, Consultation, Oct 23, 2025: {:?}",
        lines[2],
    );

    // Data row 3: Carol, Follow-up, Nov 17, 2025 all on one line.
    assert!(
        lines[3].contains("Carol")
            && lines[3].contains("Follow-up")
            && lines[3].contains("Nov 17, 2025"),
        "Row 3 should contain Carol, Follow-up, Nov 17, 2025: {:?}",
        lines[3],
    );

    // Verify the output does NOT have the old column-by-column pattern
    // where all names appear before any services.
    let name_pos = result.find("Name").unwrap();
    let alice_pos = result.find("Alice").unwrap();
    let service_pos = result.find("Service").unwrap();
    assert!(
        service_pos < alice_pos,
        "Service (header) should appear before Alice (data): {:?}",
        result,
    );
    assert!(
        name_pos < service_pos,
        "Name should appear before Service on header line: {:?}",
        result,
    );
}

#[test]
fn test_columnar_groups_two_columns() {
    // Minimal case: two columns, two rows each.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    let mut s0 = make_span_with_width("A", 50.0, 200.0, 30.0);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    let mut s1 = make_span_with_width("B", 50.0, 185.0, 30.0);
    s1.reading_order = 1;
    s1.group_id = Some(0);

    let mut s2 = make_span_with_width("C", 200.0, 200.0, 30.0);
    s2.reading_order = 2;
    s2.group_id = Some(1);

    let mut s3 = make_span_with_width("D", 200.0, 185.0, 30.0);
    s3.reading_order = 3;
    s3.group_id = Some(1);

    let spans = vec![s0, s1, s2, s3];
    let result = converter.convert(&spans, &config).unwrap();

    // Should produce: "A C\nB D\n" (row-by-row), not "A B\n\nC D\n" (col-by-col).
    let lines: Vec<&str> = result.trim().lines().collect();
    assert!(lines.len() >= 2, "Should have at least 2 lines: {:?}", result,);
    assert!(
        lines[0].contains('A') && lines[0].contains('C'),
        "First row should have A and C: {:?}",
        result,
    );
    assert!(
        lines[1].contains('B') && lines[1].contains('D'),
        "Second row should have B and D: {:?}",
        result,
    );
}

#[test]
fn test_key_value_pair_merging_in_plain_text() {
    // Simulate the scenario where label and value are in different groups
    // (different columns) but at the same Y-position. After column reordering
    // fails (they don't meet columnar criteria), they appear on separate lines.
    // The post-processing merge should combine them.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Group 0 spans (labels column)
    let mut s0 = make_span("Grand Total", 50.0, 200.0);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    let mut s1 = make_span("Net Amount", 50.0, 185.0);
    s1.reading_order = 1;
    s1.group_id = Some(0);

    // Group 1 spans (values column) - same Y positions
    let mut s2 = make_span("$750.00", 300.0, 200.0);
    s2.reading_order = 2;
    s2.group_id = Some(1);

    let mut s3 = make_span("$250.00", 300.0, 185.0);
    s3.reading_order = 3;
    s3.group_id = Some(1);

    let spans = vec![s0, s1, s2, s3];
    let result = converter.convert(&spans, &config).unwrap();

    // The key-value merge should combine label+value pairs
    assert!(
        result.contains("Grand Total $750.00"),
        "Should merge label with value on same line: {:?}",
        result,
    );
    assert!(
        result.contains("Net Amount $250.00"),
        "Should merge label with value on same line: {:?}",
        result,
    );
}

#[test]
fn test_non_columnar_groups_not_merged() {
    // Groups that are vertically stacked (not side-by-side columns) should
    // NOT be reordered.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Group 0: two spans at x=50, y=400..385
    let mut s0 = make_span_with_width("Title", 50.0, 400.0, 60.0);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    let mut s1 = make_span_with_width("Subtitle", 50.0, 385.0, 60.0);
    s1.reading_order = 1;
    s1.group_id = Some(0);

    // Group 1: two spans at x=50 (same X!), y=300..285
    // This is NOT a column layout — it is stacked vertically.
    let mut s2 = make_span_with_width("Body line 1", 50.0, 300.0, 80.0);
    s2.reading_order = 2;
    s2.group_id = Some(1);

    let mut s3 = make_span_with_width("Body line 2", 50.0, 285.0, 80.0);
    s3.reading_order = 3;
    s3.group_id = Some(1);

    let spans = vec![s0, s1, s2, s3];
    let result = converter.convert(&spans, &config).unwrap();

    // Should keep paragraph break between groups (vertical stacking).
    assert!(
        result.contains("Subtitle\n\nBody line 1"),
        "Vertically stacked groups should have paragraph break: {:?}",
        result,
    );
}

#[test]
fn test_same_y_spans_from_different_groups_on_same_line() {
    // Invoice scenario: "Amount Due" at (x=478, y=134) in group 5
    // and "$1,500.00" at (x=551, y=134) in group 7.
    // They share the same Y-position but are in different reading-order groups.
    // The output should place them on the same line.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Simulate several groups with spans at different Y-positions, plus the
    // cross-group same-Y pair.
    let mut s0 = make_span_with_width("Patient Name", 50.0, 300.0, 100.0);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    let mut s1 = make_span_with_width("John Smith", 50.0, 285.0, 100.0);
    s1.reading_order = 1;
    s1.group_id = Some(0);

    // Group 5: label at y=134
    let mut s2 = make_span_with_width("Amount Due", 478.0, 134.0, 70.0);
    s2.reading_order = 10;
    s2.group_id = Some(5);

    // Group 7: value at y=134 (same Y!)
    let mut s3 = make_span_with_width("$1,500.00", 551.0, 134.0, 55.0);
    s3.reading_order = 20;
    s3.group_id = Some(7);

    let spans = vec![s0, s1, s2, s3];
    let result = converter.convert(&spans, &config).unwrap();

    assert!(
        result.contains("Amount Due $1,500.00"),
        "Same-Y spans from different groups should appear on the same line: {:?}",
        result,
    );
}

#[test]
fn test_same_y_multiple_groups_sorted_by_x() {
    // Three spans at the same Y from three different groups should be
    // sorted by X-position on a single line.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    let mut s0 = make_span_with_width("Left", 50.0, 200.0, 40.0);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    let mut s1 = make_span_with_width("Middle", 200.0, 200.0, 50.0);
    s1.reading_order = 5;
    s1.group_id = Some(2);

    let mut s2 = make_span_with_width("Right", 400.0, 200.0, 50.0);
    s2.reading_order = 10;
    s2.group_id = Some(4);

    let spans = vec![s0, s1, s2];
    let result = converter.convert(&spans, &config).unwrap();

    // All three should be on a single line in L-to-R order.
    let line = result.trim();
    assert!(
        line.contains("Left") && line.contains("Middle") && line.contains("Right"),
        "All three should be on the same line: {:?}",
        result,
    );
    let left_pos = line.find("Left").unwrap();
    let mid_pos = line.find("Middle").unwrap();
    let right_pos = line.find("Right").unwrap();
    assert!(
        left_pos < mid_pos && mid_pos < right_pos,
        "Should be sorted by X: Left < Middle < Right: {:?}",
        result,
    );
}

#[test]
fn test_same_y_merge_preserves_distinct_y_ordering() {
    // Spans at different Y-positions should still maintain top-to-bottom order
    // even when same-Y merging is active.
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Line 1 at y=300
    let mut s0 = make_span_with_width("Header", 50.0, 300.0, 60.0);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    // Line 2 at y=200 - label in group 1, value in group 2
    let mut s1 = make_span_with_width("Amount", 50.0, 200.0, 60.0);
    s1.reading_order = 1;
    s1.group_id = Some(1);

    let mut s2 = make_span_with_width("$100.00", 300.0, 200.0, 50.0);
    s2.reading_order = 5;
    s2.group_id = Some(2);

    // Line 3 at y=100
    let mut s3 = make_span_with_width("Footer", 50.0, 100.0, 60.0);
    s3.reading_order = 10;
    s3.group_id = Some(3);

    let spans = vec![s0, s1, s2, s3];
    let result = converter.convert(&spans, &config).unwrap();

    // "Amount $100.00" should be on the same line
    assert!(
        result.contains("Amount $100.00"),
        "Same-Y pair should be on one line: {:?}",
        result,
    );

    // Order: Header before Amount, Amount before Footer
    let header_pos = result.find("Header").unwrap();
    let amount_pos = result.find("Amount").unwrap();
    let footer_pos = result.find("Footer").unwrap();
    assert!(
        header_pos < amount_pos && amount_pos < footer_pos,
        "Top-to-bottom order should be preserved: {:?}",
        result,
    );
}

/// Bidi-isolation markers (UAX #9 §2.4) are a markdown-only
/// concern (follow-up). Plain-text consumers do not honour
/// UAX #9 — the markers would appear as literal garbage glyphs
/// in terminals, grep output, RAG ingestion. The plain-text
/// converter MUST NOT emit U+2066 / U+2067 / U+2068 / U+2069
/// even for RTL content. This is the contract that the v0.3.55
/// plan's acceptance criterion #2 enshrines.
#[test]
fn plain_text_omits_all_isolation_markers() {
    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();

    // Mix Hebrew with English so both block-direction branches of
    // the (markdown-only) wrapper would have fired.
    let mut s0 = make_span("The article שלום עולם is greetings.", 0.0, 200.0);
    s0.reading_order = 0;
    let mut s1 = make_span("הספר Microsoft חדש", 0.0, 180.0);
    s1.reading_order = 1;

    let result = converter.convert(&[s0, s1], &config).unwrap();
    for marker in ['\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}'] {
        assert!(
            !result.contains(marker),
            "plain-text output must not contain U+{:04X}, got:\n{:?}",
            marker as u32,
            result
        );
    }
}

/// The row of a run is the first begun whose height is near its own, as a look at each of
/// them in turn finds it.
#[test]
fn test_the_first_row_near_a_height_is_found() {
    let mut state = 7_u32;
    let mut next = |below: u32| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (state >> 16) % below
    };
    for count in [1, 2, 3, 7, 200] {
        let heights: Vec<f32> = (0..count)
            .map(|_| match next(20) {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => next(300) as f32 / 4.0 - 20.0,
            })
            .collect();
        let mut rows = FirstRow::among(heights.clone());
        let mut begun: Vec<f32> = Vec::new();
        for height in heights {
            for reach in [0.5, 2.0, 30.0, 1e9] {
                let expected = begun.iter().position(|row| (row - height).abs() < reach);
                assert_eq!(rows.nearer_than(reach, height), expected, "{height} {reach} {begun:?}");
            }
            rows.add(begun.len(), height);
            begun.push(height);
        }
    }
}

/// A page on which each run has a row of its own is put in order in linear time.
#[test]
fn test_very_many_rows_are_told_apart_in_linear_time() {
    const ROWS: usize = 100_000;
    let spans: Vec<OrderedTextSpan> = (0..ROWS)
        .map(|row| make_span("a", 10.0, row as f32 * 14.0))
        .collect();
    let mut sorted: Vec<&OrderedTextSpan> = spans.iter().collect();
    let start = crate::test_clock::thread_cpu();
    PlainTextConverter::merge_same_y_across_groups(&mut sorted, &Default::default());
    let taken = crate::test_clock::thread_cpu().saturating_sub(start);
    assert!(sorted
        .iter()
        .rev()
        .zip(&spans)
        .all(|(a, b)| a.span.bbox.y == b.span.bbox.y));
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}
