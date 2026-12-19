//! Labels turned a quarter and set side by side across the page are read as
//! their own words, and a sign set at the end of a turned label in another
//! font is read with it.
//!
//! A package drawing labels its pins with words turned 90°, each up its own
//! turned line, the lines 19.5 pt apart across the page, all starting at one
//! height. Each run's stored box runs up the page from its origin, so the box
//! of a label as long as the lines are apart ends where the next label's box
//! starts, and the two read as one word (`OUTQNA`). Across the page the
//! labels' drawn boxes stand 12.75 pt apart: they are two lines of the turned
//! text. A `±` drawn in another font right where its label's advance ends,
//! on the label's own turned line, is the same word (`REF±`); it came out on
//! a line of its own.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 6.75;

/// A label turned a quarter (`0 1 -1 0` text matrix, ISO 32000-1:2008
/// §9.4.2), its baseline at `x`, starting at height `y`.
fn turned(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 {SIZE} Tf 0 1 -1 0 {x} {y} Tm ({text}) Tj ET\n")
}

fn page() -> Vec<u8> {
    let mut content = String::new();
    // A row of labels up the top of the drawing, 19.5 pt apart across it.
    // `OUTQ` advances (778 + 722 + 611 + 778) / 1000 em = 19.5 pt.
    for (k, label) in ["NA", "OUTQ", "NA", "REF+", "NA"].iter().enumerate() {
        content += &turned(270.95 + 19.5 * k as f32, 701.13, label);
    }
    // A row at the bottom: `REF` and then, in another font, the `±` set where
    // its advance ((722 + 667 + 611) / 1000 em = 13.5 pt) ends.
    content += &turned(270.95, 512.93, "NA");
    content += &format!(
        "BT /F1 {SIZE} Tf 0 1 -1 0 288.95 504.67 Tm (REF) Tj /F2 {SIZE} Tf 13.5 0 Td (\\261) Tj ET\n"
    );
    content += &turned(306.95, 512.93, "NA");
    // An upright caption under the drawing.
    content += "BT /F1 9 Tf 1 0 0 1 200 470 Tm (Pin assignments of the package, top view) Tj ET\n";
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
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// Two labels of a figure set up one turned line, the second a word gap
/// and a half on from the end of the first: two labels, not one word.
fn page_with_two_labels_up_one_line() -> Vec<u8> {
    let first = "liquid water";
    let gap = 0.4 * SIZE;
    // Helvetica advances of `liquid water`, in thousandths of an em.
    let advance = (222.0
        + 556.0
        + 556.0
        + 222.0
        + 222.0
        + 556.0
        + 278.0
        + 722.0
        + 556.0
        + 278.0
        + 556.0
        + 333.0)
        / 1000.0
        * SIZE;
    let mut content = turned(200.0, 400.0, first);
    content += &turned(200.0, 400.0 + advance + gap, "gaseous water");
    content += "BT /F1 9 Tf 1 0 0 1 72 300 Tm (A caption under the figure.) Tj ET\n";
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

/// The drawing's top row of labels above a page set in two columns of
/// prose, the row standing over the gutter between them.
fn page_over_two_columns() -> Vec<u8> {
    let mut content = String::new();
    for (k, label) in ["NA", "OUTQ", "NA", "REF+", "NA"].iter().enumerate() {
        content += &turned(270.95 + 19.5 * k as f32, 701.13, label);
    }
    for row in 0..14 {
        let y = 620.0 - 12.0 * row as f32;
        content += &format!(
            "BT /F1 9 Tf 1 0 0 1 72 {y} Tm (left column line of running prose text) Tj ET\n\
             BT /F1 9 Tf 1 0 0 1 365 {y} Tm (right column line of running prose text) Tj ET\n"
        );
    }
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
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

fn tokens(s: &str) -> Vec<String> {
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
            '|' => plain.push(' '),
            _ => plain.push(c),
        }
    }
    plain.split_whitespace().map(str::to_string).collect()
}

#[test]
fn test_quarter_turned_labels_side_by_side_are_separate_words_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let words = tokens(&out);
        assert!(words.iter().any(|w| w == "OUTQ"), "{surface}: {words:?}");
        assert!(words.iter().any(|w| w == "REF+"), "{surface}: {words:?}");
        assert_eq!(words.iter().filter(|w| *w == "NA").count(), 5, "{surface}: {words:?}");
    }
}

#[test]
fn test_a_sign_in_another_font_at_the_end_of_a_turned_label_is_read_with_it_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let words = tokens(&out);
        if !words.iter().any(|w| w == "REF\u{b1}") {
            missed.push(format!("{surface}: {words:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

/// Over a page set in columns, where the page's same-line runs that cross
/// the gutter are stitched, the turned labels are still their own words:
/// their stored boxes run up the page, and two of them meeting along those
/// boxes are no line crossing a gutter. Each label is drawn whole, so only
/// the gutter stitch can join two of them.
#[test]
fn test_quarter_turned_labels_over_a_gutter_are_separate_words_on_every_surface() {
    let doc = PdfDocument::from_bytes(page_over_two_columns()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let words = tokens(&out);
        let apart = words.iter().any(|w| w == "OUTQ")
            && words.iter().any(|w| w == "REF+")
            && words.iter().filter(|w| *w == "NA").count() == 3;
        if !apart {
            missed.push(format!("{surface}: {words:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

/// Two labels up one turned line a gap apart are not joined into one word on
/// any surface.
#[test]
fn test_two_labels_up_one_turned_line_a_gap_apart_stay_apart() {
    let doc = PdfDocument::from_bytes(page_with_two_labels_up_one_line()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let flat: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
        if flat.contains("watergaseous") || !flat.contains("gaseous water") {
            missed.push(format!("{surface}: {out:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}
