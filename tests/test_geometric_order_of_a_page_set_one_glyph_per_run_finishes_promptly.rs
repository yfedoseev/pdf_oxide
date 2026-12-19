//! Geometric reading order of a page set one glyph per run finishes promptly.
//!
//! Finding the left edges where lines begin asked, for each run, whether any
//! other run on its row ends just before it, by scanning every run on the
//! page: tens of thousands of one-glyph runs made that billions of
//! comparisons. Each row's runs are now ordered by x once.

use pdf_oxide::layout::TextSpan;
use pdf_oxide::pipeline::reading_order::{
    GeometricStrategy, ReadingOrderContext, ReadingOrderStrategy,
};

fn glyph(x: f32, y: f32) -> TextSpan {
    TextSpan {
        text: "a".to_string(),
        bbox: pdf_oxide::geometry::Rect::new(x, y, 2.0, 4.0),
        font_size: 4.0,
        ..Default::default()
    }
}

#[test]
fn test_ordering_a_page_of_one_glyph_runs_is_not_quadratic() {
    // Four 100 pt columns with 20 pt gutters; 320 lines of 4 pt type; 50
    // glyphs per line per column: 64,000 runs.
    let mut spans = Vec::with_capacity(64_000);
    for line in 0..320 {
        let y = 760.0 - line as f32 * 2.0;
        for column in 0..4 {
            let left = 20.0 + column as f32 * 120.0;
            for g in 0..50 {
                spans.push(glyph(left + g as f32 * 2.0, y));
            }
        }
    }
    let n = spans.len();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let out = GeometricStrategy::new()
            .apply(spans, &ReadingOrderContext::new())
            .map(|o| o.len());
        let _ = tx.send((start.elapsed(), out));
    });
    let (elapsed, out) = rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("ordering 64,000 one-glyph runs finished within a minute");
    eprintln!("ordered {n} runs in {elapsed:?}");
    assert_eq!(out.expect("ordered"), n, "every run is returned");
}
