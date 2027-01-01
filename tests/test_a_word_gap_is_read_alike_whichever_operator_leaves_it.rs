//! ISO 32000-1:2008 Table 108 gives `Tm` and `Td` one effect on the text
//! position, and §9.4.4 makes a `TJ` number one more move of it. The same gap
//! between the same two words was a word space after `Td`, after a `TJ`
//! number and in a new text object, and none after `Tm`.

mod common;

use common::raw_pdf::{one_page, HELVETICA};
use pdf_oxide::PdfDocument;

/// `Page` ends 23.35 pt after its start in Helvetica at 10 pt.
const PAGE_END: f32 = 63.35;

fn text_of(content: &str) -> String {
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let pdf = one_page(fonts, content, HELVETICA, Vec::new());
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
        .trim_end()
        .to_string()
}

/// `first`, 23.35 pt wide, and `second`, `gap` after it, placed in four ways.
fn placed(first: &str, second: &str, gap: f32) -> [String; 4] {
    let x = PAGE_END + gap;
    [
        format!("BT /F1 10 Tf 1 0 0 1 40 90 Tm [({first}){}({second})] TJ ET", -100.0 * gap),
        format!(
            "BT /F1 10 Tf 1 0 0 1 40 90 Tm ({first}) Tj ET \
             BT /F1 10 Tf 1 0 0 1 {x} 90 Tm ({second}) Tj ET"
        ),
        format!("BT /F1 10 Tf 1 0 0 1 40 90 Tm ({first}) Tj 1 0 0 1 {x} 90 Tm ({second}) Tj ET"),
        format!("BT /F1 10 Tf 1 0 0 1 40 90 Tm ({first}) Tj {} 0 Td ({second}) Tj ET", x - 40.0),
    ]
}

#[test]
fn test_a_gap_of_a_fifth_of_an_em_is_a_word_space_after_every_operator() {
    for content in placed("Page", "No: 12", 2.2) {
        assert_eq!(text_of(&content), "Page No: 12", "{content}");
    }
}

#[test]
fn test_a_gap_between_small_letters_is_read_alike_after_tm_and_td() {
    for gap in [0.5, 1.0, 1.5, 2.0, 2.2, 2.4, 2.8] {
        let [_, _, tm, td] = placed("Page", "no: 12", gap);
        assert_eq!(text_of(&tm), text_of(&td), "a gap of {gap} pt");
    }
}

#[test]
fn test_a_kern_after_tm_splits_no_word() {
    for gap in [-0.3, 0.0, 0.4, 0.8] {
        for content in placed("Page", "Number", gap) {
            assert_eq!(text_of(&content), "PageNumber", "{content}");
        }
    }
}

/// The matrix holds the size: `1 Tf` under `10 0 0 10`.
#[test]
fn test_the_gap_is_measured_in_the_size_the_matrix_gives() {
    let x = PAGE_END + 2.2;
    let content =
        format!("BT /F1 1 Tf 10 0 0 10 40 90 Tm (Page) Tj 10 0 0 10 {x} 90 Tm (No: 12) Tj ET");
    assert_eq!(text_of(&content), "Page No: 12");
}
