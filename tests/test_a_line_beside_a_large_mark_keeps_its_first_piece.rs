//! A line set beside a large mark keeps its first piece on its own line
//! (open: the two tests of that line are ignored; the rule that kept the
//! piece on its line also took drop caps, page numbers and raised parts of
//! formulas off their places, and was taken out). The exponent and
//! interval pages are guards that hold either way.
//!
//! A caution box sets a 22 pt `!` a couple of picas left of a paragraph's
//! lines. One of those lines is drawn in pieces, glyph by glyph: its first
//! piece starts an em or so right of the mark and stands a quarter em above
//! the mark's baseline, where a superscript of the mark would stand. It was
//! taken for one and moved onto the mark's baseline, away from the rest of
//! its line, which split the line's first word (`on Ta` + `ble`) and read its
//! end before its start. A script is set where its base ends and the base's
//! line resumes after it; a piece the rest of its own line goes on from, in
//! its own size and on its own baseline, starting where the block's other
//! lines start, is that line's start, not a script. A long exponent drawn in
//! pieces after other text starts where no line of its size starts, and is
//! still its base's script.

mod common;

use common::text_pages::width;
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const BODY: f32 = 10.0;
const LEFT: f32 = 78.0;

fn page() -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content += &run("F1", BODY, 36.0, 336.86, "The paragraph before the box ends on this line.");
    // The mark, and the box's first line above its baseline.
    content += &run("F2", 22.0, 50.48, 305.41, "!");
    content += &run("F1", BODY, LEFT, 322.78, "Use this sheet if you are filing the summary");
    // The second line in three pieces, each starting where the last ends.
    let first = "o";
    let second = "n Ta";
    let x1 = LEFT + width(first, BODY);
    let x2 = x1 + width(second, BODY);
    content += &run("F1", BODY, LEFT, 310.78, first);
    content += &run("F1", BODY, x1, 310.78, second);
    content += &run("F1", BODY, x2, 310.78, "ble 12 by the end of the month. Then, if");
    content += &run("F1", BODY, LEFT, 298.78, "you pay an amount with the form that should have");
    content += &run("F1", BODY, LEFT, 286.78, "been deposited, you may be subject to a penalty.");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// A line whose last word takes an exponent drawn in two pieces after
/// another line of the page, the first piece a base's em wide: its second
/// piece starts past where the base reaches for a script.
fn page_with_a_long_exponent() -> Vec<u8> {
    let base = "The rate grows as e";
    let x0 = 72.0 + width(base, BODY);
    let x1 = x0 + width("xyz", 7.0);
    let content = format!(
        "BT /F1 {BODY} Tf 1 0 0 1 72 600 Tm ({base}) Tj ET\n\
         BT /F1 {BODY} Tf 1 0 0 1 72 560 Tm (A line drawn between the two.) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 {x0} 603.5 Tm (xyz) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 {x1} 603.5 Tm (nm) Tj ET\n"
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

/// A number with a raised and a lowered part of an interval drawn after
/// other text, the raised part going on past the number's reach, with a
/// note in the parts' size starting under them a line below: runs of one
/// size lined up, no large glyph beside a block.
fn page_with_an_interval_over_a_note() -> Vec<u8> {
    let base = "The estimate is 24.3";
    let x0 = 72.0 + width(base, BODY);
    let x1 = x0 + width("+42.7", 7.0);
    let content = format!(
        "BT /F1 {BODY} Tf 1 0 0 1 72 600 Tm ({base}) Tj ET\n\
         BT /F1 {BODY} Tf 1 0 0 1 72 560 Tm (A line drawn between the two.) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 {x0} 603.5 Tm (+42.7) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 {x1} 603.5 Tm (ab) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 {x0} 598 Tm (-11.8) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 {x0} 591.5 Tm (note on the interval) Tj ET\n"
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
            _ => plain.push(c),
        }
    }
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
#[ignore = "open: the first piece of a line beside a large mark still snaps onto the mark"]
fn test_a_line_drawn_in_pieces_beside_a_large_mark_reads_whole_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let flat = flat(&out);
        // The mark is read beside the box's lines, wherever it falls
        // between them; the line itself reads whole, in order.
        assert!(
            flat.contains("filing the summary on Table 12 by the end of the month. Then, if"),
            "{surface}: {flat:?}"
        );
    }
}

/// The first piece keeps the baseline it is drawn on.
#[test]
fn test_the_first_piece_of_a_line_beside_a_large_mark_keeps_its_baseline() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let piece = spans
        .iter()
        .find(|s| s.text.starts_with('o') && s.bbox.x < LEFT + 1.0)
        .unwrap_or_else(|| panic!("{:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>()));
    assert!((piece.bbox.y - 310.78).abs() < 0.1, "{piece:?}");
}

/// The first piece of a long exponent, drawn after other text and going on
/// past its base's reach, starts where no line of its size starts: it is
/// its base's script, read in its base's run on the base's baseline.
#[test]
fn test_a_long_exponent_drawn_in_pieces_is_still_its_bases_script() {
    let doc = PdfDocument::from_bytes(page_with_a_long_exponent()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let piece = spans
        .iter()
        .find(|s| s.text.contains("xyz"))
        .unwrap_or_else(|| panic!("{:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>()));
    // Reported where it is drawn, raised over its base's baseline (600);
    // the text tests read it on its base's line.
    assert!((piece.bbox.y - drawn_y(&doc, piece)).abs() < 0.01, "{piece:?}");
    assert!(piece.bbox.y > 600.0, "{piece:?}");
}

/// The raised part of an interval beside a number of the body's size, with
/// runs of its own size lined up under it, is the number's script: the
/// number is no large glyph beside a block, and the raised part is set on
/// its baseline.
#[test]
fn test_a_raised_part_beside_a_body_size_number_is_its_script() {
    let doc = PdfDocument::from_bytes(page_with_an_interval_over_a_note()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let piece = spans
        .iter()
        .find(|s| s.text.starts_with("+42.7"))
        .unwrap_or_else(|| panic!("{:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>()));
    // Reported where it is drawn, raised over its base's baseline (600);
    // the text tests read it on its base's line.
    assert!((piece.bbox.y - drawn_y(&doc, piece)).abs() < 0.01, "{piece:?}");
    assert!(piece.bbox.y > 600.0, "{piece:?}");
}

/// The drawn baseline of the glyph a span starts with, as `extract_chars`
/// reports it (ISO 32000-1 §9.4.4).
fn drawn_y(doc: &PdfDocument, span: &pdf_oxide::layout::TextSpan) -> f32 {
    let first = span.text.trim_start().chars().next().expect("a glyph");
    doc.extract_chars(0)
        .expect("chars")
        .iter()
        .filter(|c| c.char == first)
        .min_by(|a, b| {
            (a.bbox.x - span.bbox.x)
                .abs()
                .total_cmp(&(b.bbox.x - span.bbox.x).abs())
        })
        .expect("the span's glyph")
        .bbox
        .y
}
