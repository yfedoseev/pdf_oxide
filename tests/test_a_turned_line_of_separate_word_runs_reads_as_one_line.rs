//! A line turned a quarter and drawn a word at a time, an em between the
//! words, reads as one line (open: the test is ignored until every surface
//! measures a turned line's gaps along it).
//!
//! A drawing's margin note is set up the page, turned 90° (ISO 32000-1:2008
//! §9.4.2: the text matrix turns the line), each word a text object of its
//! own and an em of space between one word's end and the next one's start.
//! The words share their baseline, which runs up the page; how far apart two
//! lines are is measured across it. Measured up the page, the length of a
//! word put each next word a line away, and every word came out on a line
//! of its own. An upright line drawn the same way, and two upright lines one
//! above the other, read as they always did.

mod common;

use common::text_pages::width;
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 10.0;
const WORDS: [&str; 3] = ["Quell", "dravin", "sopet"];

/// The runs of `words`, each starting an em past the end of the one before,
/// from `(x, y)` along an upright line or one turned up the page
/// (`0 1 -1 0`).
fn line(words: &[&str], x: f32, y: f32, upright: bool) -> String {
    let mut out = String::new();
    let mut at = 0.0;
    for w in words {
        let (px, py, m) = if upright {
            (x + at, y, "1 0 0 1")
        } else {
            (x, y + at, "0 1 -1 0")
        };
        out += &format!("BT /F1 {SIZE} Tf {m} {px} {py} Tm ({w}) Tj ET\n");
        at += width(w, SIZE) + SIZE;
    }
    out
}

fn page() -> Vec<u8> {
    let mut content = String::new();
    // Two upright lines of body text, a line apart.
    content += "BT /F1 10 Tf 1 0 0 1 120 700 Tm (The first line of the body text.) Tj ET\n";
    content += "BT /F1 10 Tf 1 0 0 1 120 688 Tm (The second line of the body text.) Tj ET\n";
    // An upright line drawn a word at a time.
    content += &line(&["Brindle", "carto", "fesk"], 120.0, 650.0, true);
    // The turned margin note.
    content += &line(&WORDS, 40.0, 300.0, false);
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

/// The surface's text with markup taken out, a line per line.
fn lines(out: &str) -> Vec<String> {
    let mut plain = String::new();
    let mut in_tag = false;
    for c in out.chars() {
        match c {
            '<' => {
                in_tag = true;
                plain.push('\n');
            },
            '>' if in_tag => in_tag = false,
            _ if in_tag => {},
            '*' | '#' => {},
            _ => plain.push(c),
        }
    }
    plain
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect()
}

fn surfaces() -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// Open: every surface measures the distance between two lines on the
/// page's y and the space between two runs on the page's x, so on a line
/// turned a quarter the next word stands a line away. Reading it as one
/// line needs the gap along the turned line at every converter's spacing
/// site as well as at its line break; changing the line break alone glued
/// side-by-side turned labels into one word.
#[test]
#[ignore = "open: converters measure a turned line's word gaps on the page's x"]
fn test_a_turned_line_drawn_a_word_at_a_time_reads_as_one_line_on_every_surface() {
    let whole = WORDS.join(" ");
    let mut missed = Vec::new();
    for (surface, out) in surfaces() {
        if !lines(&out).iter().any(|l| l == &whole) {
            missed.push(format!("{surface}: {out:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

/// The upright text on the page reads as before: the line drawn a word at a
/// time is one line on every surface, and the text surface keeps the two
/// body lines two.
#[test]
fn test_upright_lines_beside_a_turned_note_read_as_before() {
    let mut missed = Vec::new();
    for (surface, out) in surfaces() {
        let ls = lines(&out);
        let has = |t: &str| ls.iter().any(|l| l.contains(t));
        let one_line = ls.iter().any(|l| l.contains("Brindle carto fesk"));
        let two_lines = has("The first line of the body text.")
            && has("The second line of the body text.")
            && (surface != "text" || !ls.iter().any(|l| l.contains("body text. The second")));
        if !(one_line && two_lines) {
            missed.push(format!("{surface}: {out:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}
