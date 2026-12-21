use super::*;
use crate::geometry::Rect;
use crate::layout::TextSpan;
use crate::pipeline::ReadingOrderSource;

fn span(text: &str, x: f32, y: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, 20.0, 10.0),
        font_size: 10.0,
        ..TextSpan::default()
    }
}

fn texts(ordered: &[OrderedTextSpan]) -> Vec<String> {
    ordered.iter().map(|o| o.span.text.clone()).collect()
}

#[test]
fn two_column_beads_read_left_column_then_right() {
    // Two bead columns: left bead (x 0..100), right bead (x 200..300).
    // Spans are supplied in a scrambled order; thread order must be the
    // left column top-to-bottom, then the right column top-to-bottom.
    let spans = vec![
        span("R-top", 210.0, 500.0),
        span("L-bot", 10.0, 400.0),
        span("R-bot", 210.0, 400.0),
        span("L-top", 10.0, 500.0),
    ];
    let ctx = ReadingOrderContext::new().with_bead_rects(vec![
        Rect::from_points(0.0, 380.0, 100.0, 520.0), // left column
        Rect::from_points(200.0, 380.0, 300.0, 520.0), // right column
    ]);

    let ordered = ArticleThreadStrategy::new().apply(spans, &ctx).unwrap();
    assert_eq!(texts(&ordered), vec!["L-top", "L-bot", "R-top", "R-bot"]);
    assert!(ordered
        .iter()
        .all(|o| o.order_info.source == ReadingOrderSource::ArticleThread));
}

#[test]
fn spans_outside_all_beads_are_appended_not_dropped() {
    let spans = vec![
        span("in-bead", 10.0, 500.0),
        span("orphan", 400.0, 100.0), // outside every bead
    ];
    let ctx = ReadingOrderContext::new()
        .with_bead_rects(vec![Rect::from_points(0.0, 480.0, 100.0, 520.0)]);

    let ordered = ArticleThreadStrategy::new().apply(spans, &ctx).unwrap();
    let t = texts(&ordered);
    assert_eq!(t.len(), 2, "no span may be dropped");
    assert_eq!(t[0], "in-bead", "bead content comes first");
    assert!(t.contains(&"orphan".to_string()), "orphan must be appended");
}

#[test]
fn no_bead_rects_falls_back_to_geometric() {
    // Empty/absent bead rects → identical to the geometric fallback.
    let spans = vec![span("a", 10.0, 500.0), span("b", 10.0, 400.0)];
    let ctx = ReadingOrderContext::new();
    let ordered = ArticleThreadStrategy::new().apply(spans, &ctx).unwrap();
    assert_eq!(ordered.len(), 2);
}
