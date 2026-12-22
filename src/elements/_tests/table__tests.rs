use super::*;

#[test]
fn test_table_content_creation() {
    let mut table = TableContent::new(Rect::new(0.0, 0.0, 400.0, 200.0));

    let header = TableRowContent::header(vec![
        TableCellContent::header("Name"),
        TableCellContent::header("Value"),
    ]);
    table.add_row(header);

    let row = TableRowContent::new(vec![
        TableCellContent::new("Item 1"),
        TableCellContent::new("100"),
    ]);
    table.add_row(row);

    assert_eq!(table.row_count(), 2);
    assert_eq!(table.column_count(), 2);
    assert!(table.has_header());
}

#[test]
fn test_cell_content_builder() {
    let cell = TableCellContent::new("Test")
        .with_colspan(2)
        .with_rowspan(1)
        .with_align(TableCellAlign::Center)
        .with_valign(TableCellVAlign::Middle)
        .with_background(0.9, 0.9, 0.9)
        .with_font_size(12.0)
        .with_bold(true);

    assert_eq!(cell.text, "Test");
    assert_eq!(cell.colspan, 2);
    assert_eq!(cell.align, TableCellAlign::Center);
    assert_eq!(cell.valign, TableCellVAlign::Middle);
    assert!(cell.bold);
    assert_eq!(cell.font_size, Some(12.0));
}

#[test]
fn test_table_get_cell() {
    let mut table = TableContent::default();
    table.add_row(TableRowContent::new(vec![
        TableCellContent::new("A1"),
        TableCellContent::new("B1"),
    ]));
    table.add_row(TableRowContent::new(vec![
        TableCellContent::new("A2"),
        TableCellContent::new("B2"),
    ]));

    assert_eq!(table.get_cell(0, 0).map(|c| c.text.as_str()), Some("A1"));
    assert_eq!(table.get_cell(1, 1).map(|c| c.text.as_str()), Some("B2"));
    assert!(table.get_cell(2, 0).is_none());
}

#[test]
fn test_table_style_presets() {
    let minimal = TableContentStyle::minimal();
    assert!(!minimal.vertical_borders);
    assert!(!minimal.outer_border);

    let bordered = TableContentStyle::bordered();
    assert!(bordered.vertical_borders);
    assert!(bordered.outer_border);

    let striped = TableContentStyle::striped();
    assert!(striped.stripe_background.is_some());
}
