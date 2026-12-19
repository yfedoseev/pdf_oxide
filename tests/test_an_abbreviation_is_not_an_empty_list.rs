//! An abbreviated name at the head of a line is text, not a list.
//!
//! `is_ordered_list_marker` accepts `"J. "` — one letter, a period, a space —
//! because that is also the shape of an `a.` enumerator. The HTML surface
//! opened a list on it, `strip_list_marker` reduced the span to nothing, and
//! the element closed with no item: `<ol>\n</ol>`, with the `J.` gone from the
//! output altogether. §9.4.3 (`docs/spec/pdf.md`:17306) makes a shown string a
//! string the surface has to carry; a marker the list never used is not a
//! marker, and only the end of the list can tell.
//!
//! The genuine list is here too, so the fix cannot be "never open a list on a
//! bare marker": a producer that sets the enumerator as its own span is
//! ordinary, and that list must still be `<ol><li>…`.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One `Tj` per row, at `x`/`y`, in 11 pt of the named font. `/F1` is
/// Helvetica and `/F2` Helvetica-Oblique: the real citation line sets the
/// journal name in italic, which is what keeps `J. ` a span of its own
/// instead of letting the assembler join the whole line into one run.
fn lines(rows: &[(&str, f32, f32, &str)]) -> String {
    let mut s = String::new();
    for (font, x, y, text) in rows {
        s.push_str(&format!("BT /{font} 11 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"));
    }
    s
}

/// One US-Letter page with a roman and an oblique font.
fn two_font_page(content: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, content.as_bytes());
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

fn surfaces(content: &str) -> (String, String) {
    let doc = PdfDocument::from_bytes(two_font_page(content)).expect("parse");
    let opts = ConversionOptions::default();
    (doc.extract_text(0).expect("text"), doc.to_html_all(&opts).expect("html"))
}

#[test]
fn test_a_journal_abbreviation_keeps_its_initial() {
    // The citation line is split by the producer exactly where the defect
    // needs it: `J. ` is its own span, the rest follows on the same baseline.
    let (text, html) = surfaces(&lines(&[
        ("F1", 72.0, 700.0, "J. "),
        ("F2", 81.0, 700.0, "Appl. Cryst. "),
        ("F1", 138.0, 700.0, "\\(1974\\). 7, 222"),
        ("F1", 72.0, 680.0, "A Comparative Study of Huang Scattering"),
    ]));

    assert!(text.contains("J. Appl. Cryst."), "the text surface lost the initial: {text}");
    assert!(
        html.contains("J."),
        "the html surface dropped the initial the page draws: {html}"
    );
    assert!(
        !html.contains("<ol>\n</ol>"),
        "an ordered list with no item was emitted: {html}"
    );
    assert!(!html.contains("<ol>"), "an abbreviated name opened a list: {html}");
}

#[test]
fn test_a_real_enumerated_list_is_still_a_list() {
    let (_text, html) = surfaces(&lines(&[
        ("F1", 72.0, 700.0, "1. Wash the sample twice"),
        ("F1", 72.0, 680.0, "2. Dry it under nitrogen"),
        ("F1", 72.0, 660.0, "3. Weigh the residue"),
    ]));

    assert!(html.contains("<ol>"), "the enumerated list is gone: {html}");
    assert_eq!(html.matches("<li>").count(), 3, "expected three items: {html}");
    assert!(html.contains("Wash the sample twice"), "an item lost its body: {html}");
}

#[test]
fn test_a_marker_in_its_own_span_still_opens_its_item() {
    // The enumerator and its body are separate spans on one baseline — the
    // shape the orphan buffer must not mistake for an abbreviation.
    let (_text, html) = surfaces(&lines(&[
        ("F1", 72.0, 700.0, "1. "),
        ("F2", 85.0, 700.0, "Wash the sample twice"),
        ("F1", 72.0, 680.0, "2. "),
        ("F2", 85.0, 680.0, "Dry it under nitrogen"),
    ]));

    assert!(
        html.contains("Wash the sample twice") && html.contains("Dry it under nitrogen"),
        "an item body was dropped: {html}"
    );
    assert!(
        !html.contains("<ol>\n</ol>"),
        "an ordered list with no item was emitted: {html}"
    );
}

/// A document whose last span is a bare marker has no following paragraph to
/// carry the recovered text, which is the second way it was lost.
#[test]
fn test_a_trailing_bare_marker_is_not_dropped() {
    let (_text, html) = surfaces(&lines(&[
        ("F1", 72.0, 700.0, "Written by W. Schmatz and B. C. Larson"),
        ("F2", 72.0, 680.0, "K. "),
    ]));

    assert!(
        html.contains("K."),
        "a bare marker at the end of the document was dropped: {html}"
    );
}
