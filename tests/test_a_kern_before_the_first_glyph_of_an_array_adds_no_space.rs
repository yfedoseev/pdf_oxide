//! A number before the first string of a `TJ` array places that string; it
//! stands between no two glyphs of the array and is no word space.
//!
//! A chapter header set in small capitals draws a word in pieces: its first
//! capital, then a piece in its own text object, then the rest from the
//! line's origin with a `TJ` array opening on a large number that moves the
//! pen past the glyphs already drawn (`[-1415 (G)]`, ISO 32000-1:2008
//! §9.4.3). The number was read as a word gap and a space was put at the
//! pen before the move, the line's origin, which sorted it in after the
//! word's first capital (`G ROUND`). Where the next glyph lands next
//! to the last one drawn, the geometry says there is no gap, and that is
//! what decides. A leading number drawn on from where the text before the
//! array ends is a word gap, as it always was: a citation's year set in an
//! array of its own after the author's name (`Name 2014`), each word's
//! space a number opening the next array, keeps its spaces.

mod common;

use common::text_pages::width;
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 9.0;
const ORIGIN: f32 = 250.0;
const BASE: f32 = 748.0;

/// `GROUND RULES`: the `G` alone, `RO` in a text object of its own, then
/// `UND RULES` from the line's origin, placed by a leading number.
fn page() -> Vec<u8> {
    let tm = |x: f32| format!("9 0 0 9 {x} {BASE} Tm");
    let after_g = ORIGIN + width("G", SIZE);
    let after_ro = after_g + width("RO", SIZE);
    // The number moves the pen from the origin to the end of `GRO`, in
    // thousandths of an em of text space.
    let kern = -(after_ro - ORIGIN) / SIZE * 1000.0;
    let content = format!(
        "/F1 1 Tf\n\
         BT {} (G) Tj ET\n\
         BT {} (RO) Tj ET\n\
         BT {} [{kern} (UND RULES)] TJ ET\n\
         BT /F1 10 Tf 1 0 0 1 72 700 Tm (The body of the chapter starts here.) Tj ET\n",
        tm(ORIGIN),
        tm(after_g),
        tm(ORIGIN)
    );
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// Words each set in an array of their own, the word space a number opening
/// the next array, drawn on from where the word before ends.
fn page_of_words_in_arrays() -> Vec<u8> {
    let content = "BT /F1 9 Tf 1 0 0 1 72 700 Tm (\\(Author) Tj [-333 (2014\\);)] TJ \
                   [-333 (see)] TJ [-333 (the)] TJ [-333 (convexity.)] TJ ET\n";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// Words each set in an array of their own, run on in one font and size,
/// each word's space only the number opening the next array: 0.14 em, past
/// the extractor's word-gap number and under the line assembly's word-space
/// bar, so the space the number puts in is the only one the line gets.
fn page_of_tightly_set_words_in_arrays() -> Vec<u8> {
    let content = "BT /F1 9 Tf 1 0 0 1 72 700 Tm [(\\(Author)] TJ [-140 (2014\\);)] TJ \
                   [-140 (see)] TJ [-140 (the)] TJ [-140 (convexity.)] TJ ET\n";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// A contents line: its title, then its leader dots and page number in an
/// array set from the line's origin, the number opening it moving the pen
/// to where the title ends. The leaders are no letters of the title: the
/// number before them keeps its space.
fn page_with_a_contents_line() -> Vec<u8> {
    let title = "Choosing a school.";
    let kern = -width(title, SIZE) / SIZE * 1000.0;
    let content = format!(
        "BT /F1 {SIZE} Tf 1 0 0 1 72 700 Tm ({title}) Tj ET\n\
         BT /F1 {SIZE} Tf 1 0 0 1 72 700 Tm [{kern} (....................5)] TJ ET\n\
         BT /F1 10 Tf 1 0 0 1 72 650 Tm (The body of the page starts here.) Tj ET\n"
    );
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

fn flat(s: &str) -> String {
    let mut plain = String::new();
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                plain.push(' ');
            },
            _ if in_tag => {},
            '*' | '#' => {},
            _ => plain.push(c),
        }
    }
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_word_piece_placed_by_a_leading_kern_reads_with_its_word_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        if !flat(&out).contains("GROUND RULES") {
            missed.push(format!("{surface}: {out:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

/// No space run stands at the pen the leading number moves from.
#[test]
fn test_a_leading_kern_puts_no_space_run_at_the_line_origin() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let blank_at_origin = spans
        .iter()
        .any(|s| s.text.trim().is_empty() && (s.bbox.x - ORIGIN).abs() < 0.5);
    assert!(
        !blank_at_origin,
        "{:?}",
        spans
            .iter()
            .map(|s| (&s.text, s.bbox.x))
            .collect::<Vec<_>>()
    );
}

/// A number opening an array drawn on from the word before it is that
/// word's space, on every surface. A guard: on this page the gap between
/// the separate runs is also wide enough for the line assembly to read as a
/// space, so the test holds with or without the space the number puts in.
/// The text extractor's module test of the leading number pins that space.
#[test]
fn test_a_leading_kern_after_the_word_before_the_array_is_a_word_space() {
    let doc = PdfDocument::from_bytes(page_of_words_in_arrays()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        if !flat(&out).contains("(Author 2014); see the convexity.") {
            missed.push(format!("{surface}: {out:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

/// A number opening an array, run on from the word before it in one font
/// and size and narrower than the line assembly's word-space bar, is that
/// word's space on every surface: the space it puts in is the only one.
#[test]
fn test_a_tight_leading_kern_after_the_word_before_the_array_is_its_only_word_space() {
    let doc = PdfDocument::from_bytes(page_of_tightly_set_words_in_arrays()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        if !flat(&out).contains("(Author 2014); see the convexity.") {
            missed.push(format!("{surface}: {out:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

/// A contents line's title and its leader dots, set from the line's origin
/// by a number opening the leaders' array, keep the space between them on
/// every surface.
#[test]
fn test_a_contents_lines_leaders_set_from_the_line_origin_keep_their_space() {
    let doc = PdfDocument::from_bytes(page_with_a_contents_line()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        if flat(&out).contains("school....") {
            missed.push(format!("{surface}: {out:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}
