//! A header band split by the columns' gutter is read before the columns.
//!
//! A data sheet's first page heads its two columns with a band: the
//! document-type word large at the top right, the title and a one-line
//! subtitle at the left, set on the left column's edge. No run of the band
//! crosses the gutter, so the page cuts into two columns from the top, and
//! the document-type word was read with the right column — after the whole
//! left column. The columns start together below the band: the left
//! column's first paragraph and the right column's first heading share a
//! line, and everything above that line is the band.
//! The footer is cut in two the same way, its date read with the left
//! column and its copyright with the right.
//! The page: the band; a left column of twenty lines of prose; a right
//! column of a heading and bulleted lines; a footer of two runs on one
//! baseline, at the left and at the right.
//! Expected: the document-type word, the title and the subtitle come before
//! either column, and the footer's two runs after both, in text and
//! Markdown.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const WORDS: [&str; 6] = ["amber", "basalt", "cobalt", "dune", "ember", "fjord"];

fn prose(k: usize) -> String {
    let words: Vec<&str> = (0..6).map(|i| WORDS[(k + i) % WORDS.len()]).collect();
    format!("Left{k:02} {}", words.join(" "))
}

fn bullet(k: usize) -> String {
    format!("Right{k:02} {} {}", WORDS[k % 6], WORDS[(k + 2) % 6])
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    // The band: the document-type word at the top right, the title and the
    // subtitle on the left column's edge.
    c.push_str("BT /F1 16 Tf 390 735 Td (Product Brief) Tj ET\n");
    c.push_str("BT /F1 14 Tf 48 702 Td (QX420) Tj ET\n");
    c.push_str("BT /F1 10 Tf 48 682 Td (Signal Conditioning Controller) Tj ET\n");
    // The left column: prose from y 645 on a 13 pt leading.
    for k in 0..20 {
        let y = 645.0 - 13.0 * k as f32;
        c.push_str(&format!("BT /F1 10 Tf 48 {y} Td ({}) Tj ET\n", prose(k)));
    }
    // The right column: a heading on the same line, then bullets.
    c.push_str("BT /F1 13 Tf 311 645 Td (Features) Tj ET\n");
    for k in 0..12 {
        let y = 625.0 - 18.0 * k as f32;
        c.push_str(&format!("BT /F1 6 Tf 311 {y} Td (-) Tj ET\n"));
        c.push_str(&format!("BT /F1 10 Tf 322 {y} Td ({}) Tj ET\n", bullet(k)));
    }
    // The footer: a date at the left and a copyright at the right, on one
    // baseline.
    c.push_str("BT /F1 10 Tf 48 36 Td (Mar 03, 2025) Tj ET\n");
    c.push_str("BT /F1 10 Tf 421 36 Td (Copyright Example Labs) Tj ET\n");
    common::one_page(&c)
}

#[test]
fn test_a_band_over_two_columns_split_by_their_gutter_is_read_first() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let text = doc.extract_text(0).expect("text");
    for (surface, out) in [("text", &text), ("markdown", &md)] {
        let at = |s: &str| {
            out.find(s)
                .unwrap_or_else(|| panic!("{surface}: `{s}` is missing: {out}"))
        };
        let first_column_line = at(&prose(0)).min(at("Features"));
        for band in ["Product Brief", "QX420", "Signal Conditioning Controller"] {
            assert!(
                at(band) < first_column_line,
                "{surface}: `{band}` comes after a column: {out}"
            );
        }
        assert!(
            at(&prose(19)) < at(&bullet(0)),
            "{surface}: the left column is read whole first: {out}"
        );
        for footer in ["Mar 03, 2025", "Copyright Example Labs"] {
            assert!(
                at(footer) > at(&bullet(11)),
                "{surface}: `{footer}` comes before a column ends: {out}"
            );
        }
    }
}

/// The same band over two short columns — three lines of prose at the left,
/// a heading and two items at the right, their text set in from the
/// heading — too few lines for the page's gutter to be measured: the
/// document-type word is still read first.
#[test]
fn test_a_band_over_two_short_columns_is_read_first() {
    let mut c = String::from("BT /F1 16 Tf 390 786 Td (Product Brief) Tj ET\n");
    for k in 0..3 {
        let y = 698.0 - 13.0 * k as f32;
        c.push_str(&format!("BT /F1 10 Tf 48 {y} Td ({}) Tj ET\n", prose(k)));
    }
    c.push_str("BT /F1 13 Tf 311 698 Td (Features) Tj ET\n");
    c.push_str(&format!("BT /F1 10 Tf 322 679 Td ({}) Tj ET\n", bullet(0)));
    c.push_str(&format!("BT /F1 10 Tf 322 650 Td ({}) Tj ET\n", bullet(1)));
    let doc = PdfDocument::from_bytes(common::one_page(&c)).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let text = doc.extract_text(0).expect("text");
    for (surface, out) in [("text", &text), ("markdown", &md)] {
        let at = |s: &str| {
            out.find(s)
                .unwrap_or_else(|| panic!("{surface}: `{s}` is missing: {out}"))
        };
        assert!(
            at("Product Brief") < at(&prose(0)),
            "{surface}: the band comes after a column: {out}"
        );
    }
}
