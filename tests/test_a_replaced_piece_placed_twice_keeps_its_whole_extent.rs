//! Open: the tests are ignored. The rule that kept a replacement open across
//! the pen moves between its glyphs also split words in a tagged article
//! and an Arabic word, and was taken out.
//!
//! A replacement text (`/ActualText`) whose glyphs are placed by two text
//! matrices takes the extent of all of them, so a letter-spaced line set in
//! such pieces reads without gaps inside its words.
//!
//! A running header is set in small capitals, letter-spaced (`Tc`), each run
//! of lowercase letters drawn as capitals inside a marked-content sequence
//! whose `/ActualText` gives the lowercase. Some of those sequences place
//! their first glyph with one `Tm` and the rest with a second `Tm` and `Td`.
//! The replacement run ended where its first glyph did: the pen moves were
//! read as the end of the run, so the glyphs after them gave it no extent.
//! The next piece of the word then stood the width of those glyphs away,
//! which read as a word space (`Shif ting`). ISO 32000-1:2008 §14.9.4 makes
//! the replacement stand for the whole sequence; its extent is that of every
//! glyph the sequence draws on its line.

mod common;

use common::text_pages::width;
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 9.0;
/// The header's tracking, `0.08 Tc` in text space: 0.72 pt per glyph.
const TRACK: f32 = 0.08 * SIZE;
const ORIGIN: f32 = 66.0;
const BASE: f32 = 750.0;

/// The advance of `glyphs` at the header's size and tracking.
fn advance(glyphs: &str) -> f32 {
    width(glyphs, SIZE) + TRACK * glyphs.chars().count() as f32
}

/// One header line: plain capitals, then pieces whose lowercase is given by
/// `/ActualText`, some placed with one `Tm`, some with two.
fn page() -> Vec<u8> {
    let tm = |x: f32| format!("9 0 0 9 {x} {BASE} Tm");
    // Back to the line's origin, then a `Td` in text space to `x` (the
    // second placement the producer uses).
    let from_origin = |x: f32| format!("9 0 0 9 {ORIGIN} {BASE} Tm {} 0 Td", (x - ORIGIN) / SIZE);
    let mut content = String::from("/F1 1 Tf 0.08 Tc\n");
    let mut x = ORIGIN;
    let plain = |content: &mut String, x: &mut f32, glyphs: &str| {
        *content += &format!("BT {} ({glyphs}) Tj ET\n", tm(*x));
        *x += advance(glyphs);
    };
    // Two placements: the first glyph by its own `Tm`, the rest from the
    // origin.
    let twice = |content: &mut String, x: &mut f32, lower: &str, glyphs: &str| {
        let (head, tail) = glyphs.split_at(1);
        let at = *x + advance(head);
        *content += &format!(
            "BT /Span <</ActualText ({lower})>> BDC {} ({head}) Tj {} ({tail}) Tj EMC ET\n",
            tm(*x),
            from_origin(at)
        );
        *x = at + advance(tail);
    };
    let once = |content: &mut String, x: &mut f32, lower: &str, glyphs: &str| {
        *content +=
            &format!("BT /Span <</ActualText ({lower})>> BDC {} ({glyphs}) Tj EMC ET\n", tm(*x));
        *x += advance(glyphs);
    };
    plain(&mut content, &mut x, "PATHS S");
    twice(&mut content, &mut x, "hif", "HIF");
    once(&mut content, &mut x, "ting", "TING");
    plain(&mut content, &mut x, " G");
    twice(&mut content, &mut x, "rou", "ROU");
    once(&mut content, &mut x, "nd", "ND");
    plain(&mut content, &mut x, " A");
    twice(&mut content, &mut x, "he", "HE");
    once(&mut content, &mut x, "ad", "AD");
    content += "BT /F1 10 Tf 0 Tc 1 0 0 1 66 700 Tm (The body of the page starts under the header.) Tj ET\n";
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
#[ignore = "open: a replacement placed by a second matrix still ends at its first glyph"]
fn test_a_letter_spaced_header_of_replaced_pieces_reads_whole_words_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        assert!(flat(&out).contains("PATHS Shifting Ground Ahead"), "{surface}: {out:?}");
    }
}

/// The replacement run reaches as far as the last glyph it stands for.
#[test]
#[ignore = "open: a replacement placed by a second matrix still ends at its first glyph"]
fn test_a_replacement_placed_twice_spans_every_glyph_it_stands_for() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let start = ORIGIN + advance("PATHS S");
    let end = start + advance("HIF");
    let run = spans
        .iter()
        .find(|s| s.text.contains("hif"))
        .unwrap_or_else(|| panic!("{:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>()));
    // The run may hold the plain capitals before it as well; it must reach
    // the end of the last glyph it replaces.
    let right = run.bbox.x + run.bbox.width;
    assert!(run.bbox.x <= start + 0.1, "{run:?}");
    assert!(right >= end - 0.5, "right {right} end {end}: {run:?}");
}
