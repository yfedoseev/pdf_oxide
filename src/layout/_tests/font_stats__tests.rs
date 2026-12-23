use super::*;
use crate::geometry::Rect;

/// The body size is the size most characters are set in, whatever the
/// count of runs, and a tie goes to the larger size.
#[test]
fn test_the_body_size_is_the_size_most_characters_are_set_in() {
    let mut mass = SizeMass::default();
    for _ in 0..5 {
        mass.add(14.0, 7);
    }
    for _ in 0..3 {
        mass.add(10.0, 40);
    }
    assert_eq!(mass.body_size(), Some(10.0));
    let mut tie = SizeMass::default();
    tie.add(8.0, 6);
    tie.add(10.0, 6);
    assert_eq!(tie.body_size(), Some(10.0));
    assert_eq!(SizeMass::default().body_size(), None);
}

fn span(text: &str, x: f32, y: f32, font: &str, size: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, text.chars().count() as f32 * size * 0.5, size),
        font_name: font.to_string(),
        font_size: size,
        ..Default::default()
    }
}

#[test]
fn empty_spans_returns_default() {
    let stats = PageFontStats::from_spans(&[]);
    assert_eq!(stats.dominant_em, 12.0);
    assert_eq!(stats.dominant_line_height, 14.4);
    assert_eq!(stats.dominant_char_width, 6.0);
    assert!(stats.body_font_name.is_empty());
}

#[test]
fn single_uniform_block_picks_size_and_font() {
    let mut spans = Vec::new();
    let mut y = 720.0;
    for i in 0..20 {
        spans.push(span(&format!("body line {i:02}"), 72.0, y, "Helvetica", 12.0));
        y -= 14.4;
    }
    let stats = PageFontStats::from_spans(&spans);
    assert_eq!(stats.dominant_em, 12.0);
    assert_eq!(stats.body_font_name, "Helvetica");
    // Line height derived from the actual 14.4 pt baseline gap.
    assert!(
        (stats.dominant_line_height - 14.4).abs() < 0.01,
        "expected ~14.4, got {}",
        stats.dominant_line_height
    );
    // Char width ≈ size × 0.5 by our synthetic bbox formula.
    assert!(
        (stats.dominant_char_width - 6.0).abs() < 0.01,
        "expected ~6.0, got {}",
        stats.dominant_char_width
    );
}

// A tie in the size histogram must resolve the same way every run. Both
// sizes carry exactly 50 characters, so `max_by_key` over the backing
// `HashMap` would return whichever bucket the per-process-randomized
// iteration order visited last — this test failed roughly half the time
// before the explicit tie-break. The direction is the LARGER bucket
//the body is larger than its footnotes and references, which
// are the sizes it ties with under character-mass weighting.
#[test]
fn size_histogram_tie_resolves_to_larger_bucket() {
    let mut spans = Vec::new();
    let mut y = 720.0;
    for _ in 0..10 {
        spans.push(span("abcde", 72.0, y, "Helvetica", 10.0));
        y -= 12.0;
    }
    for _ in 0..10 {
        spans.push(span("abcde", 300.0, y, "Helvetica", 14.0));
        y -= 16.0;
    }
    let stats = PageFontStats::from_spans(&spans);
    assert_eq!(
        stats.dominant_em, 14.0,
        "50 chars at 10 pt vs 50 chars at 14 pt must resolve to the larger em"
    );
}

// Same defect on the font histogram: equal character mass in two fonts
// must resolve to the lexicographically smaller name.
#[test]
fn font_histogram_tie_resolves_to_lexicographically_smaller_name() {
    let mut spans = Vec::new();
    let mut y = 720.0;
    for _ in 0..10 {
        spans.push(span("abcde", 72.0, y, "Helvetica", 12.0));
        spans.push(span("vwxyz", 300.0, y, "Arial", 12.0));
        y -= 14.4;
    }
    let stats = PageFontStats::from_spans(&spans);
    assert_eq!(
        stats.body_font_name, "Arial",
        "equal character mass in two fonts must resolve to the smaller name"
    );
}

// The tie-break must not disturb the ordinary case: a clear winner is
// still the clear winner, whichever side of the tie-break it sits on.
#[test]
fn unique_mode_is_unaffected_by_tie_break_direction() {
    let mut spans = Vec::new();
    let mut y = 720.0;
    // Larger size holds strictly more character mass, so it must win even
    // though ties resolve toward the smaller bucket.
    for _ in 0..4 {
        spans.push(span("ab", 72.0, y, "Helvetica", 9.0));
        y -= 11.0;
    }
    for _ in 0..10 {
        spans.push(span("abcdefghij", 300.0, y, "Helvetica", 18.0));
        y -= 21.0;
    }
    let stats = PageFontStats::from_spans(&spans);
    assert_eq!(stats.dominant_em, 18.0);
}

#[test]
fn mode_not_mean_when_outliers_present() {
    // 30 chars of 12 pt body + 1 char of 72 pt heading.
    // Mean would be skewed up; mode-by-char-count stays at 12.
    let mut spans: Vec<TextSpan> = (0..15)
        .map(|i| span("two body line", 72.0, 720.0 - i as f32 * 14.4, "Helvetica", 12.0))
        .collect();
    spans.push(span("X", 72.0, 720.0, "Helvetica", 72.0));
    let stats = PageFontStats::from_spans(&spans);
    assert_eq!(stats.dominant_em, 12.0);
}

#[test]
fn body_font_is_majority_by_char_count() {
    // Body in Helvetica (lots of chars), captions in Times (few chars).
    let mut spans: Vec<TextSpan> = (0..15)
        .map(|i| span("body line text", 72.0, 720.0 - i as f32 * 14.4, "Helvetica", 12.0))
        .collect();
    spans.push(span("Fig 1", 200.0, 400.0, "Times", 9.0));
    spans.push(span("Fig 2", 200.0, 300.0, "Times", 9.0));
    let stats = PageFontStats::from_spans(&spans);
    assert_eq!(stats.body_font_name, "Helvetica");
}

#[test]
fn quantized_size_bucket_collapses_near_duplicates() {
    // Sizes 11.97, 12.00, 12.03 should all bucket to 12.0.
    let spans = vec![
        span("aaaaa", 72.0, 720.0, "Helvetica", 11.97),
        span("bbbbb", 72.0, 706.0, "Helvetica", 12.00),
        span("ccccc", 72.0, 692.0, "Helvetica", 12.03),
        span("ddddd", 72.0, 678.0, "Helvetica", 12.00),
    ];
    let stats = PageFontStats::from_spans(&spans);
    assert!(
        (stats.dominant_em - 12.0).abs() < 0.05,
        "expected 12.0, got {}",
        stats.dominant_em
    );
}

#[test]
fn line_height_falls_back_to_1_2_em_when_unmeasurable() {
    // Single span has no neighbour to measure baseline gap from.
    let spans = vec![span("solo", 72.0, 720.0, "Helvetica", 12.0)];
    let stats = PageFontStats::from_spans(&spans);
    assert!(
        (stats.dominant_line_height - 14.4).abs() < 0.01,
        "fallback expected, got {}",
        stats.dominant_line_height
    );
}

#[test]
fn char_width_uses_dominant_font_only() {
    // Body 12 pt Helvetica with char-width 6.0; an outlier Times
    // span at 9 pt should NOT pull the dominant_char_width away.
    let mut spans: Vec<TextSpan> = (0..15)
        .map(|i| span("body line", 72.0, 720.0 - i as f32 * 14.4, "Helvetica", 12.0))
        .collect();
    spans.push(span("CAPTION CAPTION CAPTION", 200.0, 400.0, "Times", 9.0));
    let stats = PageFontStats::from_spans(&spans);
    assert!(
        (stats.dominant_char_width - 6.0).abs() < 0.01,
        "expected ~6.0, got {}",
        stats.dominant_char_width
    );
}

#[test]
fn wide_column_line_height_measured_correctly() {
    // Spans across a 500pt-wide column. The old x-center sweep with
    // bucket_w = 72pt would split this into ~7 buckets, each with
    // 2-3 spans, producing unreliable gap measurements. The new
    // y-only approach handles it correctly regardless of span width.
    let mut spans = Vec::new();
    let mut y = 720.0f32;
    for i in 0..20 {
        // Varying widths (10-400 pt) all starting at x=72 — same column.
        let w = 10.0 + (i as f32 * 20.0);
        spans.push(TextSpan {
            text: format!("line {i:02}"),
            bbox: crate::geometry::Rect::new(72.0, y, w, 12.0),
            font_name: "Helvetica".into(),
            font_size: 12.0,
            ..Default::default()
        });
        y -= 14.4;
    }
    let stats = PageFontStats::from_spans(&spans);
    assert!(
        (stats.dominant_line_height - 14.4).abs() < 0.5,
        "wide-column line height must be ~14.4, got {}",
        stats.dominant_line_height
    );
}

#[test]
fn two_column_line_height_measured_correctly() {
    // Two columns at x=72 and x=320, same 14.4 pt leading.
    // Cross-column gaps would be paragraph-break sized (> 3em) and
    // must NOT pollute the line-height measurement.
    let mut spans = Vec::new();
    for col_x in [72.0_f32, 320.0] {
        let mut y = 720.0;
        for i in 0..10 {
            spans.push(TextSpan {
                text: format!("col{col_x:.0} line {i:02}"),
                bbox: crate::geometry::Rect::new(col_x, y, 100.0, 12.0),
                font_name: "Helvetica".into(),
                font_size: 12.0,
                ..Default::default()
            });
            y -= 14.4;
        }
    }
    let stats = PageFontStats::from_spans(&spans);
    assert!(
        (stats.dominant_line_height - 14.4).abs() < 0.5,
        "two-column line height must be ~14.4, got {}",
        stats.dominant_line_height
    );
}

#[test]
fn ignores_non_finite_or_zero_size() {
    let spans = vec![
        span("ok", 72.0, 720.0, "Helvetica", 12.0),
        span("zero", 72.0, 700.0, "Helvetica", 0.0),
        TextSpan {
            text: "nan".into(),
            bbox: Rect::new(72.0, 680.0, 10.0, 12.0),
            font_name: "Helvetica".into(),
            font_size: f32::NAN,
            ..Default::default()
        },
    ];
    let stats = PageFontStats::from_spans(&spans);
    // Only the valid 12.0 span counts → dominant_em = 12.
    assert_eq!(stats.dominant_em, 12.0);
}

/// An equal-mass tie between two sizes resolves to the LARGER one
/// (case 2).
///
/// `dominant_em` is meant to be the body em. Headings are larger than the
/// body, but footnotes, bibliographies and captions are smaller, and under
/// character-mass weighting the tie a real page produces is the second
/// kind: 600 characters of 10 pt body beside 600 of 8 pt references.
/// Resolving it to 8 pt tightened `cluster_gap` in `is_multi_column_page`
/// so the genuine two-column page failed the gate and interleaved. The
/// DOCX heading vote already resolves its tie to the larger size; the two
/// paths now agree.
#[test]
fn an_equal_mass_size_tie_resolves_to_the_larger_size() {
    let body = "x".repeat(600);
    let notes = "y".repeat(600);
    let spans = vec![
        span(&body, 50.0, 700.0, "Body", 10.0),
        span(&notes, 320.0, 700.0, "Body", 8.0),
    ];
    let stats = PageFontStats::from_spans(&spans);
    assert_eq!(stats.dominant_em, 10.0, "the body em is the larger of two equal masses");
    // And an unequal mass still wins outright, whichever size carries it.
    let spans = vec![
        span(&"x".repeat(200), 50.0, 700.0, "Body", 10.0),
        span(&"y".repeat(900), 320.0, 700.0, "Body", 8.0),
    ];
    assert_eq!(PageFontStats::from_spans(&spans).dominant_em, 8.0);
}

/// The body size of glyphs is the size most of them are set in, however
/// their sizes alternate: two sizes in turn, a tie, and sizes that are no
/// size.
#[test]
fn test_the_body_size_of_glyphs_counts_each_glyph_once() {
    let of = |sizes: &[f32]| {
        let chars: Vec<TextChar> = sizes
            .iter()
            .map(|&size| {
                TextChar::simple(
                    'a',
                    crate::geometry::Rect::new(0.0, 0.0, 5.0, 10.0),
                    "F".to_string(),
                    size,
                )
            })
            .collect();
        let mut one_by_one = SizeMass::default();
        sizes.iter().for_each(|&size| one_by_one.add(size, 1));
        let em = PageFontStats::dominant_em_of(&chars);
        assert_eq!(em, one_by_one.body_size().unwrap_or(12.0), "{sizes:?}");
        em
    };
    assert_eq!(of(&[]), 12.0);
    assert_eq!(of(&[0.0, f32::NAN, f32::INFINITY]), 12.0);
    assert_eq!(of(&[10.0, 8.0, 10.0, 8.0, 8.0, 10.0]), 10.0);
    assert_eq!(of(&[10.0, 8.0, 8.0, 10.02, f32::NAN, 8.0]), 8.0);
}
