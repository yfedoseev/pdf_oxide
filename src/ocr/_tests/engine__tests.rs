use super::*;

/// A long line outweighs a stray glyph: "Invoice total" at 0.95 and a
/// one-character speck at 0.10 average to about 0.89, not 0.53.
#[test]
fn test_confidence_is_weighted_by_characters() {
    let make_span = |text: &str, confidence: f32| OcrSpan {
        text: text.to_string(),
        polygon: [[0.0, 0.0]; 4],
        confidence,
        char_confidences: vec![],
    };
    let output = OcrOutput {
        spans: vec![make_span("Invoice total", 0.95), make_span("x", 0.10)],
        total_confidence: 0.525,
    };
    let c = output.char_weighted_confidence();
    assert!((c - (0.95 * 13.0 + 0.10) / 14.0).abs() < 1e-6, "{c}");
    let empty = OcrOutput {
        spans: vec![],
        total_confidence: 0.0,
    };
    assert_eq!(empty.char_weighted_confidence(), 0.0);
}

#[test]
fn test_ocr_output_text() {
    let result = OcrOutput {
        spans: vec![
            OcrSpan {
                text: "Hello".to_string(),
                polygon: [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
                confidence: 0.95,
                char_confidences: vec![],
            },
            OcrSpan {
                text: "World".to_string(),
                polygon: [[60.0, 0.0], [110.0, 0.0], [110.0, 20.0], [60.0, 20.0]],
                confidence: 0.92,
                char_confidences: vec![],
            },
        ],
        total_confidence: 0.935,
    };

    assert_eq!(result.text(), "Hello World");
}

/// `Rect::new` takes an origin, a width and a height; the span's box was
/// built from the polygon's two corners, so its width and height were the
/// far corner's coordinates.
#[test]
fn test_an_ocr_span_box_is_its_polygon_scaled() {
    let span = OcrSpan {
        text: "Hello".to_string(),
        polygon: [[10.0, 20.0], [60.0, 20.0], [60.0, 40.0], [10.0, 40.0]],
        confidence: 0.95,
        char_confidences: vec![],
    }
    .to_text_span(0, 2.0);
    assert_eq!(
        (span.bbox.x, span.bbox.y, span.bbox.width, span.bbox.height),
        (5.0, 10.0, 25.0, 10.0)
    );
}

/// Image space has its origin at the image's upper-left with y growing
/// down, and maps to the unit square that the CTM places on the page
/// (ISO 32000-1:2008 §8.9.4). A 1000 × 500 scan drawn at 500 × 250 pt
/// from (50, 100): its top line belongs near the top of that box.
#[test]
fn test_ocr_spans_are_placed_on_the_page_by_the_image_matrix() {
    let line = |text: &str, y0: f32, y1: f32| OcrSpan {
        text: text.to_string(),
        polygon: [[100.0, y0], [300.0, y0], [300.0, y1], [100.0, y1]],
        confidence: 0.9,
        char_confidences: vec![],
    };
    let output = OcrOutput {
        spans: vec![line("bottom", 300.0, 350.0), line("top", 50.0, 100.0)],
        total_confidence: 0.9,
    };
    let spans = output.to_page_spans(1000, 500, [500.0, 0.0, 0.0, 250.0, 50.0, 100.0]);
    assert_eq!(spans[0].text, "top", "reading order starts at the top of the scan");
    let b = spans[0].bbox;
    assert_eq!((b.x, b.y, b.width, b.height), (100.0, 300.0, 100.0, 25.0));
    let b = spans[1].bbox;
    assert_eq!((b.x, b.y, b.width, b.height), (100.0, 175.0, 100.0, 25.0));
}

#[test]
fn test_an_ocr_span_declares_no_marked_content_and_no_settled_direction() {
    // Recognised from pixels, so it belongs to no BDC sequence and its
    // direction was not settled from glyph positions.
    let span = OcrSpan {
        text: "Hello".to_string(),
        polygon: [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
        confidence: 0.95,
        char_confidences: vec![],
    }
    .to_text_span(3, 2.0);
    assert_eq!(span.sequence, 3);
    assert_eq!(span.bdc_seq, 0);
    assert!(!span.bidi_settled);
    assert_eq!(span.font_name, "OCR");
}

// The boxes that made the old pairwise comparator intransitive (and the
// sort panic, aborting the host process): near-aligned labels whose
// neighbours fall in and out of a fixed band. Reading order now sorts on
// keys, so any boxes, including degenerate ones, come out as a
// permutation without a panic.
#[test]
fn test_reading_order_places_every_span_once_for_near_aligned_boxes() {
    let poly = |x: f32, y: f32| [[x, y], [x + 5.0, y], [x + 5.0, y + 2.0], [x, y + 2.0]];
    let make = |text: &str, polygon| OcrSpan {
        text: text.to_string(),
        polygon,
        confidence: 0.9,
        char_confidences: vec![],
    };
    let polygons = [
        poly(10.0, 0.0),
        poly(5.0, 8.0),
        poly(0.0, 16.0),
        poly(0.0, 0.0),
        poly(100.0, 1.0),
        poly(50.0, 9.0),
        poly(7.0, 23.0),
        poly(7.0, 24.0),
        poly(7.0, 25.0),
        [[f32::NAN, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        [[0.0, 0.0]; 4],
    ];
    let output = OcrOutput {
        spans: polygons
            .iter()
            .enumerate()
            .map(|(i, p)| make(&format!("s{i}"), *p))
            .collect(),
        total_confidence: 0.9,
    };
    let text = output.text_in_reading_order();
    for i in 0..polygons.len() {
        let name = format!("s{i}");
        assert_eq!(text.split_whitespace().filter(|t| *t == name).count(), 1, "{text}");
    }
    assert_eq!(output.to_text_spans(1.0).len(), polygons.len());
}

/// Small print is small: the size follows the box, with no floor. A
/// receipt line 7 pt high is a 5.25 pt font, not the 6 pt the old clamp
/// made of every line below it.
#[test]
fn test_the_font_size_follows_the_box_without_a_floor() {
    let span = |top: f32, bottom: f32| OcrSpan {
        text: "tiny".to_string(),
        polygon: [[0.0, top], [40.0, top], [40.0, bottom], [0.0, bottom]],
        confidence: 0.9,
        char_confidences: vec![],
    };
    let small = span(0.0, 7.0).to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
    assert_eq!(small.expect("a box with height").font_size, 5.25);
    let large = span(0.0, 400.0).to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
    assert_eq!(large.expect("a box with height").font_size, 300.0);
    // Per the scale, too.
    assert_eq!(span(0.0, 28.0).to_text_span(0, 4.0).font_size, 5.25);
}

/// The size is the line's thickness as the page shows it: a long line
/// turned a quarter, or squeezed by a non-uniform matrix, does not take
/// the size of its length.
#[test]
fn test_the_font_size_is_the_thickness_of_the_line_on_the_page() {
    let line = OcrSpan {
        text: "a long line of text".to_string(),
        polygon: [[100.0, 80.0], [900.0, 80.0], [900.0, 120.0], [100.0, 120.0]],
        confidence: 0.9,
        char_confidences: vec![],
    };
    // 1000 x 200 samples over 600 x 300 pt turned a quarter: the line is
    // 40 / 200 of the 300 pt across the page.
    let turned = line.to_page_span(0, 1000, 200, [0.0, 600.0, -300.0, 0.0, 400.0, 100.0]);
    let span = turned.expect("a box");
    assert!((span.font_size - 45.0).abs() < 1e-3, "{}", span.font_size);
    assert!(span.bbox.height > span.bbox.width * 4.0, "{:?}", span.bbox);
    // Upright, the thickness is the box's height: 40 / 200 of 100 pt.
    let upright = line.to_page_span(0, 1000, 200, [500.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
    assert!((upright.expect("a box").font_size - 15.0).abs() < 1e-3);
}

/// A lone digit or a page number is a box taller than wide holding
/// horizontal text: its size is its height, as the page shows it.
#[test]
fn test_a_tall_box_of_horizontal_text_is_sized_by_its_height() {
    let digit = OcrSpan {
        text: "7".to_string(),
        polygon: [[0.0, 0.0], [12.0, 0.0], [12.0, 40.0], [0.0, 40.0]],
        confidence: 0.9,
        char_confidences: vec![],
    };
    let upright = digit.to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
    assert!((upright.expect("a box").font_size - 30.0).abs() < 1e-3);
    assert!((digit.to_text_span(0, 1.0).font_size - 30.0).abs() < 1e-3);
}

/// Lines tilted by a few degrees, set close and long, stay two lines in
/// order and keep the size of their thickness: the hull of a tilted box
/// is taller than the line by the tilt over its length.
#[test]
fn test_adjacent_tilted_lines_stay_two_lines_of_the_right_size() {
    let tilt = 5.0f32.to_radians();
    let (sin, cos) = tilt.sin_cos();
    // A 1000 x 30 line whose left end is at (x0, y0), tilted clockwise.
    let tilted = |text: &str, x0: f32, y0: f32| {
        let at = |u: f32, v: f32| [x0 + u * cos - v * sin, y0 + u * sin + v * cos];
        OcrSpan {
            text: text.to_string(),
            polygon: [
                at(0.0, 0.0),
                at(1000.0, 0.0),
                at(1000.0, 30.0),
                at(0.0, 30.0),
            ],
            confidence: 0.9,
            char_confidences: vec![],
        }
    };
    // Listed in the wrong order, 60 samples apart across the lines.
    let lower = tilted("second line", 100.0 - 60.0 * sin, 300.0 + 60.0 * cos);
    let upper = tilted("first line", 100.0, 300.0);
    let output = OcrOutput {
        spans: vec![lower, upper],
        total_confidence: 0.9,
    };
    assert_eq!(output.text_in_reading_order(), "first line\nsecond line");
    let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
    assert_eq!(spans.len(), 2);
    for span in &spans {
        assert!((span.font_size - 22.5).abs() < 0.1, "size {}", span.font_size);
        // The hull would be 30 * cos + 1000 * sin = 117 high.
        assert!(span.bbox.height < 40.0, "{:?}", span.bbox);
    }
    let (a, b) = (spans[0].bbox, spans[1].bbox);
    assert!(a.y > b.y + b.height - 1.0 || b.y > a.y + a.height - 1.0, "{a:?} overlaps {b:?}");
    // The first line is the upper one; on the page y grows upward.
    assert_eq!(spans[0].text, "first line");
    assert!(a.y > b.y, "{a:?} {b:?}");
}

/// Scales that place nothing place nothing.
#[test]
fn test_a_scale_that_is_not_positive_and_finite_places_no_spans() {
    let output = fixed_pitch_page(&RECEIPT);
    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(output.to_text_spans(scale).is_empty(), "scale {scale}");
    }
    assert_eq!(output.to_text_spans(1.0).len(), RECEIPT.len());
}

/// A singular matrix flattens every box to a line: no width, no span.
#[test]
fn test_a_matrix_that_flattens_the_box_to_a_line_gives_no_page_span() {
    let span = OcrSpan {
        text: "squashed".to_string(),
        polygon: [[0.0, 0.0], [40.0, 0.0], [40.0, 10.0], [0.0, 10.0]],
        confidence: 0.9,
        char_confidences: vec![],
    };
    // The image's width collapses: x is the same for every point.
    assert!(span
        .to_page_span(0, 100, 100, [0.0, 0.0, 0.0, 100.0, 5.0, 0.0])
        .is_none());
    assert!(span
        .to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 0.0, 0.0, 5.0])
        .is_none());
}

/// A box with no extent on the page has no size to give its text.
#[test]
fn test_a_box_without_extent_gives_no_page_span() {
    let ctm = [100.0, 0.0, 0.0, 100.0, 0.0, 0.0];
    let flat = OcrSpan {
        text: "flat".to_string(),
        polygon: [[0.0, 5.0], [40.0, 5.0], [40.0, 5.0], [0.0, 5.0]],
        confidence: 0.9,
        char_confidences: vec![],
    };
    assert!(flat.to_page_span(0, 100, 100, ctm).is_none());
    let broken = OcrSpan {
        polygon: [[f32::NAN, 0.0], [40.0, 0.0], [40.0, 9.0], [0.0, 9.0]],
        ..flat.clone()
    };
    assert!(broken.to_page_span(0, 100, 100, ctm).is_none());
    assert!(flat.to_page_span(0, 0, 100, ctm).is_none(), "an image without samples");
}

/// Lines set in a fixed pitch: every character is 0.6 line heights wide
/// and the box has a margin of 1.5 line heights.
fn fixed_pitch_page(texts: &[&str]) -> OcrOutput {
    let spans = texts
        .iter()
        .enumerate()
        .map(|(row, text)| {
            let top = row as f32 * 30.0;
            let width = (text.chars().count() as f32 * 0.6 + 1.5) * 20.0;
            OcrSpan {
                text: text.to_string(),
                polygon: [
                    [10.0, top],
                    [10.0 + width, top],
                    [10.0 + width, top + 20.0],
                    [10.0, top + 20.0],
                ],
                confidence: 0.9,
                char_confidences: vec![],
            }
        })
        .collect();
    OcrOutput {
        spans,
        total_confidence: 0.9,
    }
}

/// Whether any line of `output` is judged fixed-pitch.
fn any_fixed_pitch(output: &OcrOutput) -> bool {
    output.fixed_pitch_lines().iter().any(|flag| *flag)
}

const RECEIPT: [&str; 8] = [
    "STORE NO 4411 MAIN STREET",
    "2 x Coffee beans 500g",
    "Subtotal and tax included",
    "Card payment accepted ok",
    "Thank you for shopping",
    "Items sold 14",
    "Total due paid in full today",
    "Please keep this receipt",
];

#[test]
fn test_lines_whose_width_follows_their_character_count_are_fixed_pitch() {
    let output = fixed_pitch_page(&RECEIPT);
    assert!(any_fixed_pitch(&output));
    let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
    assert!(!spans.is_empty() && spans.iter().all(|s| s.is_monospace));
    assert!(output.to_text_spans(1.0).iter().all(|s| s.is_monospace));
}

/// Guard: ordinary text is not monospace. Widths here vary with the
/// letters the way a proportional face makes them.
#[test]
fn test_lines_of_uneven_letters_are_not_fixed_pitch() {
    let mut output = fixed_pitch_page(&RECEIPT);
    let wobble = [1.0f32, 0.93, 1.08, 0.97, 1.1, 0.9, 1.05, 0.95];
    for (span, f) in output.spans.iter_mut().zip(wobble) {
        let width = span.polygon[1][0] - span.polygon[0][0];
        let right = span.polygon[0][0] + width * f;
        span.polygon[1][0] = right;
        span.polygon[2][0] = right;
    }
    assert!(!any_fixed_pitch(&output));
    let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
    assert!(spans.iter().all(|s| !s.is_monospace));
}

/// Only the lines that took part in the judgement are marked: a short
/// label or a line in another script beside a receipt is not made
/// monospace by the lines around it.
#[test]
fn test_only_the_lines_that_took_part_in_the_fit_are_marked_fixed_pitch() {
    let mut texts: Vec<&str> = RECEIPT.to_vec();
    texts.push("ok");
    texts.push("0123456789");
    let output = fixed_pitch_page(&texts);
    let flags = output.fixed_pitch_lines();
    assert!(flags[..RECEIPT.len()].iter().all(|f| *f), "{flags:?}");
    assert!(flags[RECEIPT.len()..].iter().all(|f| !*f), "{flags:?}");
    let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
    for span in spans {
        assert_eq!(span.is_monospace, RECEIPT.contains(&span.text.as_str()), "{}", span.text);
    }
}

#[test]
fn test_too_few_lines_digits_or_non_ascii_text_are_not_judged() {
    assert!(!any_fixed_pitch(&fixed_pitch_page(&RECEIPT[..5])), "too few lines");
    let digits = [
        "1234567890",
        "123456789012",
        "12345678901234",
        "123456789",
        "1234567890123",
        "12345678901",
    ];
    assert!(!any_fixed_pitch(&fixed_pitch_page(&digits)), "digits are tabular in many faces");
    let wide: Vec<String> = (8..14)
        .map(|n| {
            (0..n)
                .map(|k| char::from_u32(0x65E5 + k).unwrap())
                .collect()
        })
        .collect();
    let wide: Vec<&str> = wide.iter().map(String::as_str).collect();
    assert!(!any_fixed_pitch(&fixed_pitch_page(&wide)), "not plain ASCII");
    // Equal lengths leave no way to tell pitch from margin.
    let same = ["abcdefghij"; 8];
    assert!(!any_fixed_pitch(&fixed_pitch_page(&same)));
}

#[test]
fn test_an_ocr_line_is_a_line_of_text() {
    let line = |text: &str, top: f32| OcrSpan {
        text: text.to_string(),
        polygon: [
            [0.0, top],
            [50.0, top],
            [50.0, top + 20.0],
            [0.0, top + 20.0],
        ],
        confidence: 0.9,
        char_confidences: vec![],
    };
    let output = OcrOutput {
        spans: vec![line("b", 25.0), line("a", 0.0), line("c", 50.0)],
        total_confidence: 0.9,
    };
    assert_eq!(output.text_in_reading_order(), "a\nb\nc");
    assert_eq!(output.text(), "b a c", "the flat join keeps its meaning");
}

#[test]
fn test_ocr_output_reading_order() {
    let result = OcrOutput {
        spans: vec![
            // Second line
            OcrSpan {
                text: "Line2".to_string(),
                polygon: [[0.0, 50.0], [50.0, 50.0], [50.0, 70.0], [0.0, 70.0]],
                confidence: 0.9,
                char_confidences: vec![],
            },
            // First line
            OcrSpan {
                text: "Line1".to_string(),
                polygon: [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
                confidence: 0.9,
                char_confidences: vec![],
            },
        ],
        total_confidence: 0.9,
    };

    // Should sort by Y position (top to bottom)
    assert_eq!(result.text_in_reading_order(), "Line1\nLine2");
}

#[test]
fn test_ocr_span() {
    let span = OcrSpan {
        text: "Test".to_string(),
        polygon: [[10.0, 20.0], [110.0, 20.0], [110.0, 60.0], [10.0, 60.0]],
        confidence: 0.98,
        char_confidences: vec![0.99, 0.97, 0.98, 0.99],
    };

    assert_eq!(span.text, "Test");
    assert!(span.confidence > 0.9);
}
