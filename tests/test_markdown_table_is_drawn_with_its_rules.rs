//! A markdown table built into a PDF comes back out of `extract_tables`.
//!
//! The builder draws a GFM table as its cells, one run each. With nothing
//! else on the page, two rows of short cells an em apart are two lines of
//! words: v0.3.78 only found such a table because it painted the markdown
//! source, pipes and `|---|` row included, which the text detector read as
//! a three-row grid. A printed table carries rules — above the header,
//! under it (what the `|---|` row stands for) and under the last row — and
//! the builder now draws them, so a reader finds the grid the source
//! describes.

use pdf_oxide::api::Pdf;

#[test]
fn test_two_row_markdown_table_is_extracted_as_a_table() {
    let mut pdf = Pdf::from_markdown("| Col1 | Col2 |\n|---|---|\n| Val1 | Val2 |").unwrap();
    let tables = pdf.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "no table");
    let cells: Vec<Vec<String>> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    assert_eq!(cells, vec![vec!["Col1", "Col2"], vec!["Val1", "Val2"]]);
}

#[test]
fn test_markdown_table_rules_are_paths_not_text() {
    let mut pdf = Pdf::from_markdown("| A | B |\n|---|---|\n| 1 | 2 |").unwrap();
    let text: String = pdf
        .extract_spans(0)
        .unwrap()
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert!(!text.contains('|') && !text.contains("---"), "{text:?}");
    let lines = pdf.extract_lines(0).unwrap();
    assert_eq!(lines.len(), 3, "top, header and bottom rules");
}
