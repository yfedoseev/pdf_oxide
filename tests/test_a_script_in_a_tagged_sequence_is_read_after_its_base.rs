//! A tagged page whose whole content is one marked-content sequence: the
//! sequence's glyphs are read by their places. Within a visual line a glyph
//! further right is read after one further left, whatever its baseline, so a
//! raised or lowered script follows its base; a small glyph a full line
//! lower still opens a line of its own, and separate lines keep their
//! top-to-bottom order. All text is invented.

mod common;

use common::stream_page::{tagged_page, Font};
use pdf_oxide::PdfDocument;

/// Every printable ASCII character at one advance, mapped to itself.
const GLYPHS: &[(u32, f32, &str)] = &[
    (32, 500.0, " "),
    (40, 500.0, "("),
    (41, 500.0, ")"),
    (50, 500.0, "2"),
    (61, 500.0, "="),
    (72, 500.0, "H"),
    (75, 500.0, "K"),
    (79, 500.0, "O"),
    (80, 500.0, "P"),
    (97, 500.0, "a"),
    (98, 500.0, "b"),
    (99, 500.0, "c"),
    (100, 500.0, "d"),
    (101, 500.0, "e"),
    (103, 500.0, "g"),
    (104, 500.0, "h"),
    (105, 500.0, "i"),
    (107, 500.0, "k"),
    (108, 500.0, "l"),
    (109, 500.0, "m"),
    (110, 500.0, "n"),
    (111, 500.0, "o"),
    (112, 500.0, "p"),
    (114, 500.0, "r"),
    (115, 500.0, "s"),
    (116, 500.0, "t"),
    (117, 500.0, "u"),
    (118, 500.0, "v"),
    (119, 500.0, "w"),
    (120, 500.0, "x"),
    (121, 500.0, "y"),
    (124, 500.0, "|"),
];

fn font(name: &'static str, face: &'static str) -> Font {
    Font {
        name,
        face,
        cid: false,
        glyphs: GLYPHS,
        flags: 32,
        italic: 0.0,
        ascent: 720.0,
        descent: -210.0,
        cap: 700.0,
        bbox: [-50.0, -210.0, 1000.0, 900.0],
    }
}

/// The text of a tagged page whose shows are one marked-content sequence.
fn extract(shows: &str) -> String {
    let stream = format!("/P << /MCID 0 >> BDC\nBT\n{shows}ET\nEMC\n");
    let pdf = tagged_page(
        &stream,
        &[None],
        &[font("F1", "PlainSans"), font("F2", "PlainSerif")],
        [0.0, 0.0, 612.0, 792.0],
    );
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .expect("text")
}

fn squeezed(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// `v y² = |y|`: a stand-in sign, its base `y` set 1.5 pt lower, the `2`
/// raised back to the sign's height after the `y`, then the rest on the
/// base's line. The sign sits at the script's height.
fn raised_equation() -> String {
    extract(
        "/F2 10 Tf 1 0 0 1 300 452 Tm (v) Tj\n\
         /F1 10 Tf 1 0 0 1 308 450.5 Tm (y) Tj\n\
         /F1 7 Tf 1 0 0 1 314 452 Tm (2) Tj\n\
         /F1 10 Tf 1 0 0 1 320 450.5 Tm (= |y|) Tj\n",
    )
}

#[test]
fn test_a_superscript_in_a_tagged_sequence_is_read_after_its_base() {
    let out = raised_equation();
    let got = squeezed(&out);
    let (base, sup) = (got.find('y'), got.find('2'));
    assert!(
        matches!((base, sup), (Some(b), Some(s)) if b < s),
        "the superscript follows its base: {out:?}"
    );
}

#[test]
fn test_a_raised_equation_in_a_tagged_sequence_reads_left_to_right_on_one_line() {
    let out = raised_equation();
    assert_eq!(squeezed(&out), "vy2=|y|", "read by x: {out:?}");
    assert!(!out.trim_end().contains('\n'), "a small rise is no line break: {out:?}");
}

#[test]
fn test_a_superscript_binds_to_the_glyph_at_its_advance_edge() {
    let out = raised_equation();
    assert!(
        !squeezed(&out).contains("v2"),
        "the superscript belongs to the base before it, not the sign: {out:?}"
    );
}

#[test]
fn test_a_subscript_in_a_tagged_sequence_is_read_after_its_base() {
    let out = extract(
        "/F1 10 Tf 1 0 0 1 100 200 Tm (K) Tj\n\
         /F1 7 Tf 1 0 0 1 105 198.5 Tm (2) Tj\n\
         /F2 10 Tf 1 0 0 1 109 200 Tm (P) Tj\n",
    );
    let got = squeezed(&out);
    assert!(got == "K2P" || got == "K\u{2082}P", "a subscript follows its base: {out:?}");
}

#[test]
fn test_a_small_glyph_a_full_line_below_opens_its_own_line() {
    let out = extract(
        "/F1 10 Tf 1 0 0 1 100 300 Tm (north) Tj\n\
         /F1 7 Tf 1 0 0 1 125 288 Tm (2) Tj\n\
         /F1 10 Tf 1 0 0 1 130 288 Tm (south) Tj\n",
    );
    let lines: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2, "a line's drop is a line break: {out:?}");
    assert!(!lines[0].contains('2'), "the digit opens the second line: {out:?}");
}

#[test]
fn test_a_line_drawn_right_word_first_is_read_by_place() {
    let out = extract(
        "/F1 10 Tf 1 0 0 1 200 400 Tm (west) Tj\n\
         /F1 10 Tf 1 0 0 1 100 400 Tm (east) Tj\n",
    );
    assert_eq!(squeezed(&out), "eastwest", "read by x, not by drawing order: {out:?}");
}

#[test]
fn test_three_lines_in_one_tagged_sequence_read_top_to_bottom() {
    let out = extract(
        "/F1 10 Tf 1 0 0 1 100 300 Tm (three) Tj\n\
         /F1 10 Tf 1 0 0 1 100 324 Tm (one) Tj\n\
         /F1 10 Tf 1 0 0 1 100 312 Tm (two) Tj\n",
    );
    let lines: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(lines, vec!["one", "two", "three"], "top to bottom: {out:?}");
}
