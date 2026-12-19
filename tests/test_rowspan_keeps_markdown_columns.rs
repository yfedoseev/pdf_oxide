//! A vertically merged cell does not shift the rows below it in markdown.
//!
//! A cell spanning three rows is written once; the rows it covers carry no
//! cell for its column. Markdown has no rowspan, so the renderer must write an
//! empty cell where the merged one sits — it padded short rows only at their
//! end, so every value in a covered row moved one column left, under the wrong
//! header. The HTML surface writes `rowspan` and was right, so the two
//! surfaces disagreed.

use pdf_oxide::pipeline::converters::{MarkdownOutputConverter, OutputConverter};
use pdf_oxide::pipeline::TextPipelineConfig;
use pdf_oxide::structure::{Table, TableCell, TableRow};

fn row(cells: Vec<TableCell>, is_header: bool) -> TableRow {
    let mut r = TableRow::new(is_header);
    for c in cells {
        r.add_cell(c);
    }
    r
}

fn cell(text: &str) -> TableCell {
    TableCell::new(text.to_string(), false)
}

#[test]
fn test_rows_under_a_rowspan_keep_their_columns() {
    let mut table = Table::new();
    table.has_header = true;
    table.add_row(row(
        vec![
            TableCell::new("Section".into(), true),
            TableCell::new("Item".into(), true),
            TableCell::new("Amount".into(), true),
        ],
        true,
    ));
    table.add_row(row(
        vec![
            cell("Operating").with_rowspan(3),
            cell("Sales"),
            cell("100"),
        ],
        false,
    ));
    table.add_row(row(vec![cell("Costs"), cell("-40")], false));
    table.add_row(row(vec![cell("Tax"), cell("-10")], false));
    table.add_row(row(vec![cell("Investing"), cell("Capex"), cell("-20")], false));

    let md = MarkdownOutputConverter::new()
        .convert_with_tables(&[], &[table], &TextPipelineConfig::default())
        .unwrap();
    let rows: Vec<Vec<String>> = md
        .lines()
        .filter(|l| l.starts_with('|') && !l.contains("---"))
        .map(|l| {
            l.trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect()
        })
        .collect();
    assert_eq!(rows.len(), 5, "{md}");
    assert_eq!(rows[2], ["", "Costs", "-40"], "{md}");
    assert_eq!(rows[3], ["", "Tax", "-10"], "{md}");
    assert_eq!(rows[4], ["Investing", "Capex", "-20"], "{md}");
}
