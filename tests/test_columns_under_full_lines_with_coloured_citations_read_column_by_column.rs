//! Two columns under lines set across the whole measure, each with a
//! citation drawn in another fill colour. The colour change cuts each full
//! line into pieces; the pieces of one line are that line, and the page's
//! gutter stays found: the left column is read whole before the right.

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 10 Tf 1 0 0 1 72 720 Tm (A line set across the whole measure of the page, cited as ) Tj 0 0 1 rg ([12]) Tj 0 g ( and running on to the far right edge here.) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 708 Tm (A second such line also crossing the middle of the page, see ) Tj 0 0 1 rg ([7]) Tj 0 g ( and then on to its right end.) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 690 Tm (Left column line 0 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 690 Tm (Right column line 0 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 678 Tm (Left column line 1 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 678 Tm (Right column line 1 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 666 Tm (Left column line 2 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 666 Tm (Right column line 2 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 654 Tm (Left column line 3 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 654 Tm (Right column line 3 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 642 Tm (Left column line 4 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 642 Tm (Right column line 4 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 630 Tm (Left column line 5 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 630 Tm (Right column line 5 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 618 Tm (Left column line 6 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 618 Tm (Right column line 6 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 606 Tm (Left column line 7 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 606 Tm (Right column line 7 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 594 Tm (Left column line 8 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 594 Tm (Right column line 8 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 582 Tm (Left column line 9 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 582 Tm (Right column line 9 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 570 Tm (Left column line 10 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 570 Tm (Right column line 10 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 558 Tm (Left column line 11 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 558 Tm (Right column line 11 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 546 Tm (Left column line 12 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 546 Tm (Right column line 12 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 534 Tm (Left column line 13 of words) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 320 534 Tm (Right column line 13 of words) Tj ET",
    )
}

#[test]
fn test_columns_under_full_lines_with_coloured_citations_read_column_by_column() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let left_end = text
        .find("Left column line 13")
        .unwrap_or_else(|| panic!("{text:?}"));
    let right_start = text
        .find("Right column line 0")
        .unwrap_or_else(|| panic!("{text:?}"));
    assert!(left_end < right_start, "the columns were read across: {text:?}");
}
