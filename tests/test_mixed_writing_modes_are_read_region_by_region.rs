//! A page that sets some text in vertical writing mode and some in horizontal
//! is read region by region: the columns of vertical writing right to left and
//! top to bottom, the horizontal lines left to right, neither dragged through
//! the other's order by the page's majority.

mod common;

use common::scripts::type0_page_from_stream;
use pdf_oxide::PdfDocument;

const COL_A: &str = "一二三四五六七八九十";
const COL_B: &str = "甲乙丙丁戊己庚辛壬癸";
const COL_C: &str = "子丑寅卯辰巳午未申酉";

fn flat(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn at(text: &str, needle: &str) -> usize {
    text.find(needle)
        .unwrap_or_else(|| panic!("{needle:?} is missing from {text:?}"))
}

/// Three columns of vertical writing, one run each, right to left at the top
/// of the page; four short horizontal runs along the foot.
fn vertical_page_with_a_horizontal_folio() -> Vec<u8> {
    let mut s = String::new();
    for (x, col) in [(520.0, COL_A), (490.0, COL_B), (460.0, COL_C)] {
        s.push_str(&format!("BT /F1 12 Tf 1 0 0 1 {x} 720 Tm \u{27E8}{col}\u{27E9} Tj ET\n"));
    }
    s.push_str("BT /F2 10 Tf 1 0 0 1 100 40 Tm (Vol) Tj ET\n");
    s.push_str("BT /F2 10 Tf 1 0 0 1 140 40 Tm (IV) Tj ET\n");
    s.push_str("BT /F2 10 Tf 1 0 0 1 280 40 Tm (Page) Tj ET\n");
    s.push_str("BT /F2 10 Tf 1 0 0 1 320 40 Tm (12) Tj ET\n");
    type0_page_from_stream(&s, true)
}

#[test]
fn test_a_horizontal_folio_on_a_vertical_page_keeps_its_left_to_right_order() {
    let doc = PdfDocument::from_bytes(vertical_page_with_a_horizontal_folio()).unwrap();
    let text = flat(&doc.extract_text(0).unwrap());
    assert!(text.contains("Vol IV Page 12"), "the folio reads left to right: {text:?}");
    assert!(
        at(&text, COL_A) < at(&text, COL_B) && at(&text, COL_B) < at(&text, COL_C),
        "columns read right to left: {text:?}"
    );
}

/// Five lines of horizontal text, each in two runs, with a headline of ten
/// vertical glyphs drawn one to a show operator down the left margin.
fn horizontal_page_with_a_vertical_headline() -> Vec<u8> {
    let mut s = String::new();
    let lines = [
        ("Alpha beta gamma", "delta epsilon zeta"),
        ("Eta theta iota", "kappa lambda mu"),
        ("Nu xi omicron", "pi rho sigma"),
        ("Tau upsilon phi", "chi psi omega"),
        ("One two three", "four five six"),
    ];
    for (i, (left, right)) in lines.iter().enumerate() {
        let y = 700 - 24 * i;
        s.push_str(&format!("BT /F2 11 Tf 1 0 0 1 150 {y} Tm ({left}) Tj ET\n"));
        s.push_str(&format!("BT /F2 11 Tf 1 0 0 1 330 {y} Tm ({right}) Tj ET\n"));
    }
    for (i, g) in COL_A.chars().enumerate() {
        let y = 700 - 12 * i;
        s.push_str(&format!("BT /F1 12 Tf 1 0 0 1 100 {y} Tm \u{27E8}{g}\u{27E9} Tj ET\n"));
    }
    type0_page_from_stream(&s, true)
}

#[test]
fn test_a_vertical_headline_on_a_horizontal_page_does_not_turn_its_lines() {
    let doc = PdfDocument::from_bytes(horizontal_page_with_a_vertical_headline()).unwrap();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &Default::default()).unwrap()),
    ] {
        let text = flat(&out);
        // The markdown surface reads the two runs of a line as two columns of
        // the body; the plain text reads the line across.
        let lines: &[&str] = if surface == "text" {
            &[
                "Alpha beta gamma delta epsilon zeta",
                "Eta theta iota kappa lambda mu",
                "Tau upsilon phi chi psi omega",
                "One two three four five six",
            ]
        } else {
            &[
                "Alpha beta gamma",
                "delta epsilon zeta",
                "One two three",
                "four five six",
            ]
        };
        for line in lines {
            assert!(text.contains(line), "{surface}: {line:?} is read whole: {text:?}");
        }
        let headline: String = text.chars().filter(|c| COL_A.contains(*c)).collect();
        assert_eq!(headline, COL_A, "{surface}: the headline reads top to bottom: {text:?}");
        let first = at(&text, "一");
        let last = at(&text, "十");
        let between = &text[first..last];
        assert!(
            !between.contains("Alpha") && !between.contains("One"),
            "{surface}: the headline is one block: {text:?}"
        );
    }
}

/// Lines of horizontal text and, down the right margin, two columns of
/// vertical writing.
fn horizontal_page_with_a_vertical_sidebar() -> Vec<u8> {
    let mut s = String::new();
    for i in 0..6 {
        let y = 700 - 20 * i;
        s.push_str(&format!(
            "BT /F2 11 Tf 1 0 0 1 72 {y} Tm (Body line number {i} of the running text) Tj ET\n"
        ));
    }
    for (x, col) in [(560.0, COL_B), (535.0, COL_C)] {
        s.push_str(&format!("BT /F1 12 Tf 1 0 0 1 {x} 700 Tm \u{27E8}{col}\u{27E9} Tj ET\n"));
    }
    type0_page_from_stream(&s, true)
}

#[test]
fn test_a_vertical_sidebar_on_a_horizontal_page_reads_its_columns_right_to_left() {
    let doc = PdfDocument::from_bytes(horizontal_page_with_a_vertical_sidebar()).unwrap();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &Default::default()).unwrap()),
    ] {
        let text = flat(&out);
        assert!(
            at(&text, COL_B) < at(&text, COL_C),
            "{surface}: the right column is read first: {text:?}"
        );
        for i in 0..6 {
            assert!(
                text.contains(&format!("Body line number {i} of the running text")),
                "{surface}: body line {i} is whole: {text:?}"
            );
        }
    }
}

/// Columns of ideographs drawn with a horizontal font one glyph to a line,
/// `T*` after each glyph and a fresh text object for each column to the left.
fn columns_drawn_glyph_by_glyph_in_a_horizontal_font() -> Vec<u8> {
    let mut s = String::new();
    for (x, col) in [(520.0, COL_A), (490.0, COL_B), (460.0, COL_C)] {
        s.push_str(&format!("BT /F1 12 Tf 12 TL {x} 720 Td\n"));
        for g in col.chars() {
            s.push_str(&format!("\u{27E8}{g}\u{27E9} Tj T*\n"));
        }
        s.push_str("ET\n");
    }
    type0_page_from_stream(&s, false)
}

#[test]
fn test_columns_drawn_glyph_by_glyph_in_a_horizontal_font_read_down_each_column() {
    let doc = PdfDocument::from_bytes(columns_drawn_glyph_by_glyph_in_a_horizontal_font()).unwrap();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &Default::default()).unwrap()),
    ] {
        let text: String = out.split_whitespace().collect();
        assert!(
            text.contains(&format!("{COL_A}{COL_B}{COL_C}")),
            "{surface}: each column reads down, columns right to left: {out:?}"
        );
    }
}

/// A header cell in vertical writing at the top left, another at the foot on
/// the right, and between them the body in horizontal lines of two runs each.
fn body_between_two_vertical_cells() -> Vec<u8> {
    let mut s = String::new();
    s.push_str(&format!("BT /F1 12 Tf 1 0 0 1 40 740 Tm \u{27E8}{COL_A}\u{27E9} Tj ET\n"));
    s.push_str(&format!("BT /F1 12 Tf 1 0 0 1 560 140 Tm \u{27E8}{COL_B}\u{27E9} Tj ET\n"));
    for i in 0..6 {
        let y = 600 - 40 * i;
        s.push_str(&format!(
            "BT /F2 11 Tf 1 0 0 1 120 {y} Tm (Left part number {i}) Tj ET\n\
             BT /F2 11 Tf 1 0 0 1 320 {y} Tm (right part number {i}) Tj ET\n"
        ));
    }
    // A folio under the lower cell, outside the box that holds both cells.
    s.push_str("BT /F2 10 Tf 1 0 0 1 300 5 Tm (Page 1) Tj ET\n");
    type0_page_from_stream(&s, true)
}

#[test]
fn test_separate_vertical_cells_do_not_turn_the_body_between_them_into_columns() {
    let doc = PdfDocument::from_bytes(body_between_two_vertical_cells()).unwrap();
    let text = flat(&doc.extract_text(0).unwrap());
    for i in 0..6 {
        let line = format!("Left part number {i} right part number {i}");
        assert!(text.contains(&line), "line {i} is read across: {text:?}");
    }
    assert!(text.contains(COL_A) && text.contains(COL_B), "{text:?}");
    // The upper cell is read first, the body next, the lower cell last.
    assert!(at(&text, COL_A) < at(&text, "Left part number 0"), "{text:?}");
    assert!(at(&text, "Left part number 5") < at(&text, COL_B), "{text:?}");
}
