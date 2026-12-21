//! Reordering a page's runs moves each run into its place: its text keeps
//! the buffer it was built in. A run owns its text, font name and glyph
//! advances, so a copy of each run is four allocations, and a copy written
//! back over the slice (`clone_from`) hands one run's buffer to another.
use super::*;
use crate::geometry::Rect;
use std::collections::HashMap;

fn span(text: &str, x: f32, y: f32, sequence: usize) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, 6.0 * text.len() as f32, 10.0),
        font_size: 10.0,
        font_name: "Helvetica".to_string(),
        char_widths: vec![6.0; text.len()],
        sequence,
        ..TextSpan::default()
    }
}

fn buffers(spans: &[TextSpan]) -> HashMap<String, usize> {
    spans
        .iter()
        .map(|s| (s.text.clone(), s.text.as_ptr() as usize))
        .collect()
}

fn assert_moved(spans: &[TextSpan], before: &HashMap<String, usize>) {
    for s in spans {
        assert_eq!(
            before.get(&s.text).copied(),
            Some(s.text.as_ptr() as usize),
            "the run {:?} was copied, not moved",
            s.text
        );
    }
}

/// Two labels each centred beside the four rows of a data column: the
/// labels are lifted to the head of their rows, and every run keeps its
/// own text.
#[test]
fn test_lifting_rowspan_labels_moves_the_runs() {
    let mut spans = Vec::new();
    for row in 0..8 {
        spans.push(span(&format!("value{row}"), 200.0, 700.0 - 14.0 * row as f32, row));
    }
    spans.push(span("labelA", 50.0, 700.0 - 14.0 * 1.5, 8));
    spans.push(span("labelB", 50.0, 700.0 - 14.0 * 5.5, 9));
    spans.sort_by(|a, b| b.bbox.y.partial_cmp(&a.bbox.y).unwrap());
    let before = buffers(&spans);
    PdfDocument::reorder_rowspan_labels(&mut spans);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let a = order.iter().position(|t| *t == "labelA").unwrap();
    let first = order.iter().position(|t| *t == "value0").unwrap();
    assert!(a < first, "label lifted to its rows: {order:?}");
    assert_moved(&spans, &before);
}

/// One line whose runs were drawn right to left: they are put in reading
/// order, and every run keeps its own text.
#[test]
fn test_putting_a_line_in_reading_order_moves_the_runs() {
    let words = ["alpha", "beta", "gamma", "delta", "omega"];
    let mut spans: Vec<TextSpan> = words
        .iter()
        .enumerate()
        .rev()
        .enumerate()
        .map(|(seq, (k, w))| span(w, 72.0 + 36.0 * k as f32, 700.0, seq))
        .collect();
    let before = buffers(&spans);
    PdfDocument::reorder_same_line_runs(&mut spans);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(order, words, "read left to right");
    assert_moved(&spans, &before);
}
