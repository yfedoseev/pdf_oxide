//! Two ways of positioning a glyph at one place read alike.
//!
//! ISO 32000-1:2008 §9.4.4 moves the text point by the same displacement
//! whether a `TJ` adjustment or a new text object places the next glyph, and
//! §9.10 has no space to report where the stream shows none. A pair of digits
//! was split at half of half a space glyph (0.07 em in Helvetica) when the
//! second digit came in another text object, while a `TJ` adjustment of the
//! same size was tracking. Letter-spaced numbers came out as `1 0`.
//!
//! The geometry: Helvetica at 12 pt, the `1` 6.672 pt wide.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 12.0;
const ONE_ADVANCE: f32 = 6.672;

/// `10` with the `0` set `em` em after the `1`'s advance, by one `TJ`.
fn by_one_tj(em: f32) -> PdfDocument {
    let content = format!("BT /F1 {SIZE} Tf 1 0 0 1 72 700 Tm [(1) {:.2} (0)] TJ ET", -em * 1000.0);
    PdfDocument::from_bytes(common::one_page(&content)).expect("open")
}

/// The same, with the `0` in a text object of its own.
fn by_two_text_objects(em: f32) -> PdfDocument {
    let content = format!(
        "BT /F1 {SIZE} Tf 1 0 0 1 72 700 Tm (1) Tj ET \
         BT /F1 {SIZE} Tf 1 0 0 1 {:.3} 700 Tm (0) Tj ET",
        72.0 + ONE_ADVANCE + em * SIZE
    );
    PdfDocument::from_bytes(common::one_page(&content)).expect("open")
}

/// What text, spans, words, lines, Markdown and HTML read, each trimmed.
fn read(doc: &PdfDocument) -> Vec<(&'static str, String)> {
    let options = ConversionOptions::default();
    let join = |v: Vec<String>| v.join(" ");
    vec![
        ("text", doc.extract_text(0).expect("text").trim().to_string()),
        (
            "spans",
            join(
                doc.extract_spans(0)
                    .expect("spans")
                    .into_iter()
                    .map(|s| s.text)
                    .collect(),
            ),
        ),
        (
            "words",
            join(
                doc.extract_words(0)
                    .expect("words")
                    .into_iter()
                    .map(|w| w.text)
                    .collect(),
            ),
        ),
        (
            "lines",
            join(
                doc.extract_text_lines(0)
                    .expect("lines")
                    .into_iter()
                    .map(|l| l.text)
                    .collect(),
            ),
        ),
        (
            "markdown",
            doc.to_markdown(0, &options)
                .expect("markdown")
                .trim()
                .to_string(),
        ),
    ]
}

#[test]
fn test_digits_a_tracking_gap_apart_read_as_one_number_by_either_encoding() {
    for em in [0.03, 0.0833, 0.095, 0.11, 0.119] {
        for (how, doc) in [
            ("TJ", by_one_tj(em)),
            ("text objects", by_two_text_objects(em)),
        ] {
            for (surface, text) in read(&doc) {
                assert_eq!(text, "10", "{how} at {em} em, {surface}");
            }
            let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
            assert!(html.contains("10"), "{how} at {em} em, html: {html:?}");
        }
    }
}

#[test]
fn test_digits_a_word_gap_apart_stay_two_numbers_by_either_encoding() {
    for em in [0.13, 0.28, 0.5] {
        for (how, doc) in [
            ("TJ", by_one_tj(em)),
            ("text objects", by_two_text_objects(em)),
        ] {
            for (surface, text) in read(&doc) {
                assert_eq!(text, "1 0", "{how} at {em} em, {surface}");
            }
        }
    }
}

/// A page with one simple font of the given `/Widths` over codes 48-57 (the digits)
/// and code 32 (the space), drawing `content`.
fn with_widths(space: u32, digit: u32, content: &str, base_font: &str) -> PdfDocument {
    use common::{build_pdf_from_objects, stream_body};
    let mut widths: Vec<String> = vec![space.to_string()];
    widths.extend(std::iter::repeat_n("0".to_string(), 15));
    widths.extend(std::iter::repeat_n(digit.to_string(), 10));
    let font = format!(
        "<< /Type /Font /Subtype /TrueType /BaseFont /{base_font} /Encoding /WinAnsiEncoding \
         /FirstChar 32 /LastChar 57 /Widths [{}] >>",
        widths.join(" ")
    );
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, font.into_bytes()),
    ]);
    PdfDocument::from_bytes(pdf).expect("open")
}

fn both_encodings(space: u32, digit: u32, em: f32, base_font: &str) -> [(String, String); 2] {
    let advance = digit as f32 / 1000.0 * SIZE;
    let one = format!("BT /F1 {SIZE} Tf 1 0 0 1 72 700 Tm [(1) {:.2} (0)] TJ ET", -em * 1000.0);
    let two = format!(
        "BT /F1 {SIZE} Tf 1 0 0 1 72 700 Tm (1) Tj ET \
         BT /F1 {SIZE} Tf 1 0 0 1 {:.3} 700 Tm (0) Tj ET",
        72.0 + advance + em * SIZE
    );
    [one, two].map(|c| {
        let doc = with_widths(space, digit, &c, base_font);
        (c, doc.extract_text(0).expect("text").trim().to_string())
    })
}

#[test]
fn test_a_wide_space_glyph_does_not_move_the_digit_bar() {
    for em in [0.05, 0.11] {
        for (how, read) in both_encodings(600, 600, em, "SampleMono") {
            assert_eq!(read, "10", "{em} em by {how}");
        }
    }
    for (how, read) in both_encodings(600, 600, 0.13, "SampleMono") {
        assert_eq!(read, "1 0", "0.13 em by {how}");
    }
}

#[test]
fn test_a_narrow_space_glyph_does_not_move_the_digit_bar() {
    for em in [0.05, 0.09, 0.11] {
        for (how, read) in both_encodings(150, 500, em, "SampleNarrow") {
            assert_eq!(read, "10", "{em} em by {how}");
        }
    }
}

/// §9.4.4 scales a `TJ` adjustment by the horizontal scaling, so a digit pair placed
/// at the same adjustment under `Tz` has a gap scaled alike.
#[test]
fn test_horizontal_scaling_scales_the_digit_bar() {
    for (tz, em, expected) in [
        (50.0_f32, 0.11_f32, "10"),
        (200.0, 0.11, "10"),
        (50.0, 0.13, "1 0"),
    ] {
        let scale = tz / 100.0;
        let advance = ONE_ADVANCE * scale;
        let by_tj = format!(
            "BT {tz} Tz /F1 {SIZE} Tf 1 0 0 1 72 700 Tm [(1) {:.2} (0)] TJ ET",
            -em * 1000.0
        );
        let by_objects = format!(
            "BT {tz} Tz /F1 {SIZE} Tf 1 0 0 1 72 700 Tm (1) Tj ET \
             BT {tz} Tz /F1 {SIZE} Tf 1 0 0 1 {:.3} 700 Tm (0) Tj ET",
            72.0 + advance + em * SIZE * scale
        );
        for content in [by_tj, by_objects] {
            let doc = PdfDocument::from_bytes(common::one_page(&content)).expect("open");
            let read = doc.extract_text(0).expect("text");
            assert_eq!(read.trim(), expected, "{content}");
        }
    }
}

/// A figure's row of single-digit cells drawn as one string, tracked far past the
/// widest a letter-spaced line is set: every digit is its own cell, with or without
/// a small kern between some of them.
#[test]
fn test_a_row_of_cells_tracked_as_one_string_reads_as_cells() {
    for content in [
        "BT /F1 8 Tf 16.2 Tc 1 0 0 1 72 700 Tm (31415) Tj ET",
        "BT /F1 8 Tf 16.2 Tc 1 0 0 1 72 700 Tm [(314) -70 (15)] TJ ET",
    ] {
        let doc = PdfDocument::from_bytes(common::one_page(content)).expect("open");
        let read = doc.extract_text(0).expect("text");
        assert_eq!(read.trim(), "3 1 4 1 5", "{content}");
    }
}

/// A number letter-spaced within the widest tracking stays one number.
#[test]
fn test_a_number_tracked_by_a_little_stays_one_number() {
    let doc = PdfDocument::from_bytes(common::one_page(
        "BT /F1 8 Tf 1.2 Tc 1 0 0 1 72 700 Tm (31415) Tj ET",
    ))
    .expect("open");
    assert_eq!(doc.extract_text(0).expect("text").trim(), "31415");
}

/// A row of cells tracked as one string, with a space of its own between two groups:
/// one space there, not two.
#[test]
fn test_a_space_inside_a_tracked_row_of_cells_stays_one_space() {
    let doc = PdfDocument::from_bytes(common::one_page(
        "BT /F1 8 Tf 16.2 Tc 1 0 0 1 72 700 Tm (31 41) Tj ET",
    ))
    .expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(text.trim(), "3 1 4 1", "{spans:?}");
    for span in &spans {
        assert_eq!(span.char_widths.len(), span.text.chars().count(), "{span:?}");
    }
}
