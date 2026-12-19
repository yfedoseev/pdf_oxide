//! A composite font nothing identifies (Identity-H, no /ToUnicode, no font
//! program, no descriptor) has its codes read as Unicode code points, a
//! reported guess. When such a run is drawn over a line whose characters are
//! known (a placed copy of the page's own text), it is a copy of that line,
//! not more text: the line reads once and the guessed characters not at all.
//! Drawn on its own, with nothing known beneath it, the guess is its only
//! reading and its text is kept.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LINES: [&str; 3] = [
    "Harbour ledger line one of the page",
    "Harbour ledger line two of the page",
    "Harbour ledger line three of the page",
];

/// A page in a Helvetica body font F1 and an unidentified Identity-H font
/// F2, with `content` as its stream.
fn page(content: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 8];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type0 /BaseFont /Ledger /Encoding /Identity-H \
         /DescendantFonts [7 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Ledger \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 500 >>",
    );
    write_xref(&mut buf, &off);
    buf
}

/// The body lines in F1, then a copy of each in F2 at the same place: its
/// codes count up from U+0100 and read, by guess, as Latin Extended letters.
fn copied_page() -> Vec<u8> {
    let mut c = String::from("BT /F1 9 Tf\n");
    for (k, line) in LINES.iter().enumerate() {
        c.push_str(&format!("1 0 0 1 60 {} Tm ({line}) Tj\n", 700 - 16 * k));
    }
    c.push_str("ET\n/PlacedPDF BDC\nBT /F2 9 Tf\n");
    for k in 0..LINES.len() {
        let codes: String = (0x0100..0x0118).map(|u| format!("{u:04X}")).collect();
        c.push_str(&format!("1 0 0 1 60 {} Tm <{codes}> Tj\n", 700 - 16 * k));
    }
    c.push_str("ET\nEMC\n");
    page(c.as_bytes())
}

/// As [`copied_page`], the body and its copy each set by its own text
/// matrix's turn (`a b c d`), each line at the same origin.
fn turned_copied_page(body_turn: &str, copy_turn: &str) -> Vec<u8> {
    let mut c = String::from("BT /F1 9 Tf\n");
    for (k, line) in LINES.iter().enumerate() {
        c.push_str(&format!("{body_turn} 400 {} Tm ({line}) Tj\n", 700 - 16 * k));
    }
    c.push_str("ET\n/PlacedPDF BDC\nBT /F2 9 Tf\n");
    for k in 0..LINES.len() {
        let codes: String = (0x0100..0x0118).map(|u| format!("{u:04X}")).collect();
        c.push_str(&format!("{copy_turn} 400 {} Tm <{codes}> Tj\n", 700 - 16 * k));
    }
    c.push_str("ET\nEMC\n");
    page(c.as_bytes())
}

/// Only F2, its codes the code points of a line of Latin text.
fn alone_page() -> Vec<u8> {
    let codes: String = "Quill Works"
        .chars()
        .map(|ch| format!("{:04X}", ch as u32))
        .collect();
    page(format!("BT /F2 12 Tf 1 0 0 1 60 700 Tm <{codes}> Tj ET").as_bytes())
}

fn surfaces(bytes: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let options = ConversionOptions::default();
    vec![
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ]
}

#[test]
fn test_a_guessed_copy_over_known_text_is_dropped() {
    for (surface, out) in surfaces(copied_page()) {
        assert!(
            !out.chars().any(|c| ('\u{0100}'..='\u{0117}').contains(&c)),
            "{surface}: the guessed copy is read as letters: {out:?}"
        );
        for line in LINES {
            assert_eq!(out.matches(line).count(), 1, "{surface}: {line:?} once: {out:?}");
        }
    }
}

#[test]
fn test_a_guessed_font_alone_keeps_its_text() {
    for (surface, out) in surfaces(alone_page()) {
        assert!(out.contains("Quill Works"), "{surface}: the text is kept: {out:?}");
    }
}

/// The copy's matrix rounds a little differently from the body's: the two
/// are one turn to within a fraction of a degree, and the copy is dropped.
#[test]
fn test_a_guessed_copy_turned_as_its_text_to_within_rounding_is_dropped() {
    let page =
        turned_copied_page("0.7071 0.7071 -0.7071 0.7071", "0.70711 0.70712 -0.70712 0.70711");
    for (surface, out) in surfaces(page) {
        assert!(
            !out.chars().any(|c| ('\u{0100}'..='\u{0117}').contains(&c)),
            "{surface}: the guessed copy is read as letters: {out:?}"
        );
    }
}

/// Upside down: the body set at a half turn, its copy a tenth of a degree
/// short of it, the other side of the half turn. They are one turn, and the
/// copy is dropped.
#[test]
fn test_a_guessed_copy_upside_down_as_its_text_is_dropped() {
    let page = turned_copied_page("-1 0 0 -1", "-0.99999848 -0.00174533 0.00174533 -0.99999848");
    for (surface, out) in surfaces(page) {
        assert!(
            !out.chars().any(|c| ('\u{0100}'..='\u{0117}').contains(&c)),
            "{surface}: the guessed copy is read as letters: {out:?}"
        );
    }
}
