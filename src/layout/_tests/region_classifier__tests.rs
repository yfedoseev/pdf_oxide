/// A reference entry's number reads in any script's digits.
#[test]
fn test_a_numbered_entry_opens_in_any_scripts_digits() {
    for lead in [
        "12. Title",
        "[12] Title",
        "(3) Title",
        "١٢. عنوان",
        "[١٢] عنوان",
        "१२) शीर्षक",
    ] {
        assert!(starts_numbered_entry(lead), "{lead}");
    }
    for lead in ["Title 12.", "1234. Title", "河水. 题目", ""] {
        assert!(!starts_numbered_entry(lead), "{lead}");
    }
}

use super::*;
use crate::geometry::Rect;

/// Build a minimal span at (left, top) with width/height and given text.
fn span(text: &str, left: f32, top: f32, width: f32, height: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(left, top, width, height),
        font_size: height,
        ..Default::default()
    }
}

/// A line of prose: one wide span ~`chars` characters long at `top`.
fn prose_line(top: f32, left: f32, chars: usize) -> TextSpan {
    let text: String = "x".repeat(chars);
    span(&text, left, top, chars as f32 * 5.0, 10.0)
}

fn classify(spans: &[TextSpan]) -> RegionClass {
    let idx: Vec<usize> = (0..spans.len()).collect();
    classify_region(spans, &idx)
}

#[test]
fn classify_dense_results_is_prose() {
    // 10 wide lines of 40 columns each → over the prose bar, mostly wide.
    let spans: Vec<TextSpan> = (0..10)
        .map(|i| prose_line(i as f32 * 12.0, 0.0, 40))
        .collect();
    assert_eq!(classify(&spans), RegionClass::Prose);
}

#[test]
fn classify_numbered_references_is_reference() {
    // Each line starts "12. Author, Title ..." → numbered entries.
    let spans: Vec<TextSpan> = (0..8)
        .map(|i| {
            let t = format!("{}. Author A, Title of the work, Journal", i + 1);
            span(&t, 0.0, i as f32 * 12.0, 180.0, 10.0)
        })
        .collect();
    assert_eq!(classify(&spans), RegionClass::Reference);
}

#[test]
fn classify_hanging_indent_references_is_reference() {
    // Two-line entries: entry start at x=0, continuation indented to x=15.
    let mut spans = Vec::new();
    for e in 0..4 {
        let base = e as f32 * 24.0;
        spans.push(span("Smith J, Some long reference entry title here", 0.0, base, 200.0, 10.0));
        spans.push(span(
            "continuation of the reference line indented",
            15.0,
            base + 12.0,
            180.0,
            10.0,
        ));
    }
    assert_eq!(classify(&spans), RegionClass::Reference);
}

#[test]
fn classify_table_cells_is_table() {
    // 12 short numeric cells across 6 rows: 8 columns a line, under the bar.
    let mut spans = Vec::new();
    for r in 0..6 {
        spans.push(span("12.3", 0.0, r as f32 * 12.0, 18.0, 10.0));
        spans.push(span("45.6", 60.0, r as f32 * 12.0, 18.0, 10.0));
    }
    assert_eq!(classify(&spans), RegionClass::Table);
}

#[test]
fn classify_form_label_value_is_form() {
    // Label at left, value far right → large interior gap on every line.
    let spans: Vec<TextSpan> = (0..8)
        .map(|i| {
            let mut label = span("Wages, salaries, tips, etc.", 0.0, i as f32 * 12.0, 90.0, 10.0);
            label.text = "Wages, salaries, tips".to_string();
            label
        })
        .collect();
    // Add right-aligned value spans creating the gap.
    let mut all = Vec::new();
    for (i, l) in spans.into_iter().enumerate() {
        all.push(l);
        all.push(span("1,234", 200.0, i as f32 * 12.0, 30.0, 10.0));
    }
    assert_eq!(classify(&all), RegionClass::Form);
}

/// A run's length counts the glyphs that set ink, in columns, as the
/// character count it replaced did: a table row padded with spaces between
/// its cells is as long as its cells, and a stack of such rows is no prose.
#[test]
fn test_a_space_padded_row_is_as_long_as_its_cells() {
    // `Item     Qty   Price`: 20 characters, 12 of them ink, in a face
    // whose box is 120 pt wide at 10 pt.
    let row = |top: f32| span("Item     Qty   Price", 0.0, top, 120.0, 10.0);
    assert_eq!(run_columns(&row(0.0)), 12.0);
    let rows: Vec<TextSpan> = (0..8).map(|i| row(i as f32 * 12.0)).collect();
    assert_ne!(classify(&rows), RegionClass::Prose);
}

/// A line in capitals is as long as the same letters in lower case, as the
/// character count made it: a directory's label beside a name is no line
/// of prose because its capitals are wide.
#[test]
fn test_a_line_in_capitals_measures_its_letters_not_their_width() {
    let rows: Vec<TextSpan> = (0..8)
        .map(|i| span("SECTION LEAD NORTH", 0.0, i as f32 * 12.0, 140.0, 10.0))
        .collect();
    assert_eq!(run_columns(&rows[0]), 16.0);
    assert_ne!(classify(&rows), RegionClass::Prose);
}

/// Lines of twelve ideographs are prose: twenty-four columns each, as long
/// as a line of twenty-four Latin letters, though they hold half as many
/// characters.
#[test]
fn test_lines_of_ideographs_are_prose_by_their_length_in_columns() {
    let spans: Vec<TextSpan> = (0..10)
        .map(|i| span(&"\u{6C34}".repeat(12), 0.0, i as f32 * 14.0, 120.0, 10.0))
        .collect();
    assert_eq!(classify(&spans), RegionClass::Prose);
    // Twelve Latin letters are twelve columns a line: not prose.
    let narrow: Vec<TextSpan> = (0..10)
        .map(|i| span(&"x".repeat(12), 0.0, i as f32 * 14.0, 60.0, 10.0))
        .collect();
    assert_ne!(classify(&narrow), RegionClass::Prose);
}

#[test]
fn classify_single_paragraph_is_mixed() {
    // Only 4 lines → below the 6-line substantiality floor.
    let spans: Vec<TextSpan> = (0..4)
        .map(|i| prose_line(i as f32 * 12.0, 0.0, 40))
        .collect();
    assert_eq!(classify(&spans), RegionClass::Mixed);
}

#[test]
fn classify_empty_or_tiny_is_mixed() {
    assert_eq!(classify(&[]), RegionClass::Mixed);
    let spans: Vec<TextSpan> = (0..3)
        .map(|i| prose_line(i as f32 * 12.0, 0.0, 10))
        .collect();
    assert_eq!(classify(&spans), RegionClass::Mixed);
}
