//! Labels placed one by one on a drawing are words of their own.
//!
//! ISO 32000-1:2008 §9.4.4: each label is placed by its own matrix, and only
//! geometry says what stands next to what. Two labels in one face and size whose
//! advances overlap by more than a kern, on baselines further apart than a script
//! is ever raised, are drawn one across the other: no word's glyphs stand so. The
//! geometry below is invented, with the small type and tight spacing of a schematic.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 5.0;

/// `(first, x, second, x, drop)`: each pair overlaps along the line in Helvetica at
/// [`SIZE`], the second on a baseline `drop` lower.
const PAIRS: [(&str, f32, &str, f32, f32); 5] = [
    // Overlap of over 1 pt: `3R` ends at 206.39.
    ("3R", 200.0, "PWM", 204.5, 3.2),
    // Overlap under 1 pt, past a kern.
    ("9K", 300.0, "CLK", 305.2, 3.2),
    // A wide overlap, under half the shorter label.
    ("47n", 400.0, "NET", 404.5, 3.2),
    // No letter at the seam of the second.
    ("61", 100.0, "#RST", 104.2, 3.2),
    // No letter at the seam of the first.
    ("A+", 200.0, "OUT", 204.0, 3.2),
];

fn page(reversed: bool) -> PdfDocument {
    let mut content = String::new();
    for (row, (first, x1, second, x2, drop)) in PAIRS.iter().enumerate() {
        let y = 650.0 - 60.0 * row as f32;
        let one = format!("BT /F1 {SIZE} Tf 1 0 0 1 {x1} {y} Tm ({first}) Tj ET\n");
        let two = format!("BT /F1 {SIZE} Tf 1 0 0 1 {x2} {} Tm ({second}) Tj ET\n", y - drop);
        if reversed {
            content += &two;
            content += &one;
        } else {
            content += &one;
            content += &two;
        }
    }
    PdfDocument::from_bytes(common::one_page(&content)).expect("open")
}

fn assert_labels_stand_alone(doc: &PdfDocument) {
    let words: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .into_iter()
        .map(|w| w.text)
        .collect();
    let options = ConversionOptions::default();
    let surfaces = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ];
    for (first, _, second, _, _) in PAIRS {
        for label in [first, second] {
            assert!(words.iter().any(|w| w == label), "{label:?} in {words:?}");
            for (surface, read) in &surfaces {
                let tokens: Vec<&str> = read
                    .split(|c: char| c.is_whitespace() || c == '<' || c == '>' || c == '\\')
                    .collect();
                assert!(tokens.contains(&label), "{surface}: {label:?} in {read:?}");
            }
        }
    }
}

#[test]
fn test_drawing_labels_stay_separate_in_page_order() {
    assert_labels_stand_alone(&page(false));
}

#[test]
fn test_drawing_labels_stay_separate_drawn_second_first() {
    assert_labels_stand_alone(&page(true));
}

/// The same pair of labels, drawn sideways on a page turned to show them upright.
#[test]
fn test_drawing_labels_stay_separate_on_a_turned_page() {
    let content = "BT /F1 5 Tf 0 1 -1 0 300 200 Tm (3R) Tj ET\n\
                   BT /F1 5 Tf 0 1 -1 0 303.2 204.5 Tm (PWM) Tj ET\n";
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 90 /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
    ] {
        assert!(!read.contains("3RPWM"), "{surface}: {read:?}");
        assert!(!read.contains("PWM3R"), "{surface}: {read:?}");
    }
}

/// Two fonts, `/F1` and `/F2`, with `content` drawn in them.
fn two_fonts(content: &str, second: &str) -> PdfDocument {
    let font = |name: &str| {
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding >>")
            .into_bytes()
    };
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, font("Helvetica")),
        (6, 0, font(second)),
    ]);
    PdfDocument::from_bytes(pdf).expect("open")
}

/// A sign in another font set over what follows, overlapping it past a kern: a
/// radical hanging from its top. Every condition but the font is met.
#[test]
fn test_a_sign_in_another_font_overlapping_what_follows_stays_with_it() {
    let doc = two_fonts(
        "BT /F2 5 Tf 1 0 0 1 100 503.2 Tm (r) Tj ET\n\
         BT /F1 5 Tf 1 0 0 1 101 500 Tm (2) Tj ET",
        "Courier",
    );
    let text = doc.extract_text(0).expect("text");
    assert!(!text.contains("r 2"), "{text:?}");
}

/// Two signs, no letter or digit either side of the seam, overlapping on baselines
/// apart, in one font: the pieces of a tall bracket. Every other condition is met.
#[test]
fn test_two_signs_overlapping_on_baselines_apart_stay_together() {
    let doc = PdfDocument::from_bytes(common::one_page(
        "BT /F1 5 Tf 1 0 0 1 100 503.2 Tm (\\() Tj ET\n\
         BT /F1 5 Tf 1 0 0 1 100.5 500 Tm (\\() Tj ET",
    ))
    .expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(!text.contains("( ("), "{text:?}");
}

/// A kern's width of overlap, or a kern's width of gap, on a baseline raised most of
/// a line is no sign of two labels: a plot's mathematical text is drawn so.
#[test]
fn test_a_kern_at_a_seam_on_another_baseline_stays_one_word() {
    for x in [105.40, 105.56, 105.75] {
        let doc = PdfDocument::from_bytes(common::one_page(&format!(
            "BT /F1 5 Tf 1 0 0 1 100 500 Tm (ab) Tj ET\n\
             BT /F1 5 Tf 1 0 0 1 {x} 503 Tm (cd) Tj ET"
        )))
        .expect("open");
        let text = doc.extract_text(0).expect("text");
        assert!(text.contains("abcd"), "at {x}: {text:?}");
    }
}

/// A written space is the only space.
#[test]
fn test_a_written_space_before_an_overlapping_run_is_the_only_space() {
    let doc = PdfDocument::from_bytes(common::one_page(
        "BT /F1 5 Tf 1 0 0 1 100 503.2 Tm (mark ) Tj ET\n\
         BT /F1 5 Tf 1 0 0 1 110 500 Tm (word) Tj ET",
    ))
    .expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(!text.contains("mark  word"), "{text:?}");
}

/// A combining mark in a run of its own, set over its base on another baseline, is
/// part of its cluster on every surface. Thai, Arabic and Latin alike.
#[test]
fn test_a_mark_in_its_own_run_over_its_base_takes_no_space() {
    use common::scripts::type0_page_from_stream;
    for (base, mark) in [
        ("\u{0E01}", "\u{0E34}"),
        ("\u{0628}", "\u{064E}"),
        ("e", "\u{0301}"),
    ] {
        let stream = format!(
            "BT /F1 10 Tf 1 0 0 1 100 500 Tm \u{27E8}{base}\u{27E9} Tj ET\n\
             BT /F1 10 Tf 1 0 0 1 101 507 Tm \u{27E8}{mark}\u{27E9} Tj ET\n"
        );
        let doc = PdfDocument::from_bytes(type0_page_from_stream(&stream, false)).expect("open");
        let options = ConversionOptions::default();
        for (surface, read) in [
            ("text", doc.extract_text(0).expect("text")),
            ("markdown", doc.to_markdown(0, &options).expect("markdown")),
            ("html", doc.to_html(0, &options).expect("html")),
        ] {
            let spaced = format!("{base} {mark}");
            assert!(!read.contains(&spaced), "{surface}: {read:?}");
        }
    }
}

/// Vertical writing advances down a column: x says nothing of an overlap there.
#[test]
fn test_runs_of_vertical_writing_take_no_space_from_the_label_rule() {
    use common::scripts::type0_page_from_stream;
    let stream = "BT /F1 10 Tf 1 0 0 1 100 500 Tm \u{27E8}\u{65E5}\u{672C}\u{27E9} Tj ET\n\
                  BT /F1 10 Tf 1 0 0 1 100 480 Tm \u{27E8}\u{8A9E}\u{6587}\u{27E9} Tj ET\n";
    let doc = PdfDocument::from_bytes(type0_page_from_stream(stream, true)).expect("open");
    let options = ConversionOptions::default();
    let markdown = doc.to_markdown(0, &options).expect("markdown");
    // The column reads top to bottom, its glyphs in order, and the rule puts no space
    // between its runs.
    let at: Vec<usize> = ['\u{65E5}', '\u{672C}', '\u{8A9E}', '\u{6587}']
        .iter()
        .map(|c| {
            markdown
                .find(*c)
                .unwrap_or_else(|| panic!("{c:?} in {markdown:?}"))
        })
        .collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{markdown:?}");
    assert!(!markdown.contains("\u{672C} \u{8A9E}"), "{markdown:?}");
}

/// A wrapped line under tight leading starts inside the line above and runs under
/// most of it: a line, not a label.
#[test]
fn test_a_tightly_led_wrapped_line_stays_a_line_of_its_own() {
    let doc = PdfDocument::from_bytes(common::one_page(
        "BT /F1 8 Tf 1 0 0 1 100 500 Tm (Several words on a heading that wraps round) Tj ET\n\
         BT /F1 8 Tf 1 0 0 1 110 493 Tm (and goes on under it here) Tj ET",
    ))
    .expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(!text.contains("round and"), "{text:?}");
}

/// The same labels on a page drawn upside down and turned upright by `/Rotate 180`:
/// read in the displayed frame, they stand as on an upright page, and stay apart.
#[test]
fn test_drawing_labels_stay_separate_on_a_page_drawn_upside_down() {
    let mut content = String::new();
    for (row, (first, x1, second, x2, drop)) in PAIRS.iter().enumerate() {
        let y = 650.0 - 60.0 * row as f32;
        // A negative size draws from the origin leftwards and upside down: the
        // displayed start of a label at (x, y) is its origin at (612 - x, 792 - y).
        content +=
            &format!("BT /F1 -{SIZE} Tf 1 0 0 1 {} {} Tm ({first}) Tj ET\n", 612.0 - x1, 792.0 - y);
        content += &format!(
            "BT /F1 -{SIZE} Tf 1 0 0 1 {} {} Tm ({second}) Tj ET\n",
            612.0 - x2,
            792.0 - (y - drop)
        );
    }
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 180 /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ]);
    assert_labels_stand_alone(&PdfDocument::from_bytes(pdf).expect("open"));
}

/// The extract_text assembler meets two runs drawn across each other in its own arm
/// for a wide overlap, and keeps its newline for a run far back on the next line.
#[test]
fn test_a_run_far_back_on_the_next_line_is_still_a_new_line() {
    let doc = PdfDocument::from_bytes(common::one_page(
        "BT /F1 8 Tf 1 0 0 1 72 500 Tm (A long first line of words that runs far across the page to here) Tj ET\n\
         BT /F1 8 Tf 1 0 0 1 80 495 Tm (Next) Tj ET",
    ))
    .expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("here\nNext"), "{text:?}");
}

/// A subscript and the superscript stacked over it, after their base, stand across
/// each other as two labels do: they are set smaller than the run before them, and
/// are one word with it.
#[test]
fn test_a_script_stack_after_its_base_is_no_pair_of_labels() {
    let b = 0.667 * 10.0;
    let v = 0.667 * 7.0;
    let content = format!(
        "BT /F1 10 Tf 1 0 0 1 100 500 Tm (B) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 {} 497.6 Tm (V) Tj ET\n\
         BT /F1 5 Tf 1 0 0 1 {} 495.35 Tm (m) Tj ET\n\
         BT /F1 5 Tf 1 0 0 1 {} 500 Tm (T) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 {} 500 Tm ( and more) Tj ET",
        100.0 + b,
        100.0 + b + v,
        100.0 + b + v + 3.0,
        100.0 + b + v + 3.0 + 0.611 * 5.0 + 1.0,
    );
    let doc = PdfDocument::from_bytes(common::one_page(&content)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("BVmT"), "{text:?}");
}

/// A fraction set small after a sign: its numerator and denominator stand across
/// each other as two labels do, and are no pair of them.
#[test]
fn test_a_small_fraction_after_a_sign_is_no_pair_of_labels() {
    let start = 100.0 + (0.5 + 0.278 + 0.584) * 12.0 + 3.85;
    let numerator_end = start + 0.556 * 16.0;
    let content = format!(
        "BT /F1 12 Tf 1 0 0 1 100 500 Tm (x \\226) Tj ET\n\
         BT /F1 8 Tf 1 0 0 1 {start} 495.88 Tm (pq) Tj ET\n\
         BT /F1 8 Tf 1 0 0 1 {} 500 Tm (w) Tj ET\n\
         BT /F1 8 Tf 1 0 0 1 {} 495.88 Tm (s\\)) Tj ET\n\
         BT /F1 12 Tf 1 0 0 1 {} 500 Tm (if more) Tj ET",
        numerator_end - 1.6,
        numerator_end - 1.6 + 0.722 * 8.0,
        numerator_end - 1.6 + 0.722 * 8.0 + 0.833 * 8.0 + 4.0,
    );
    let doc = PdfDocument::from_bytes(common::one_page(&content)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("pqws)"), "{text:?}");
}
