//! Two columns of body text set larger than the many small labels around them
//! are read one column after the other.
//!
//! A page whose median text is small (a figure's labels) makes every line of
//! text "larger than body", and lines of larger type that follow one another
//! are gathered as a wrapped heading. Sorted by row, the lines of two columns
//! alternate, and a left line followed by the right line on its row and the
//! right lines below it was gathered as one heading, so the right column's
//! first lines were read among the left column's.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::new();
    // The left column: a paragraph, then two short lines, then a second
    // paragraph, so that one of its lines stands level with the right
    // column's fourth line and its neighbours do not.
    let left: [(&str, f32); 9] = [
        ("Left line one of the first column of text", 728.0),
        ("Left line two of the first column of text", 714.0),
        ("Left line three of the first column of text", 700.0),
        ("Left line four of the first column of text", 686.0),
        ("Left line five of the first column of text", 658.0),
        ("Left line six of the first column of text", 644.0),
        ("Left line seven of the first column of text", 616.0),
        ("Left line eight of the first column of text", 602.0),
        ("Left line nine of the first column of text", 588.0),
    ];
    // The right column's baselines lie a couple of points off the left's.
    let right: [(&str, f32); 6] = [
        ("Right line one of the second column here", 686.2),
        ("Right line two of the second column here", 673.0),
        ("Right line three of the second column here", 660.0),
        ("Right line four of the second column here", 646.6),
        ("Right line five of the second column here", 633.4),
        ("Right line six of the second column here", 620.2),
    ];
    for (l, y) in left {
        c.push_str(&format!("BT /F1 11 Tf 58 {y} Td ({l}) Tj ET\n"));
    }
    for (l, y) in right {
        c.push_str(&format!("BT /F1 11 Tf 325 {y} Td ({l}) Tj ET\n"));
    }
    // A figure's small labels, many more than the lines of text.
    for k in 0..120 {
        let (x, y) = (60.0 + 5.0 * (k % 40) as f32, 400.0 - 9.0 * (k / 40) as f32);
        c.push_str(&format!("BT /F1 5 Tf {x} {y} Td (L{k}) Tj ET\n"));
    }
    one_page(&c)
}

#[test]
fn test_the_second_column_is_read_whole_beside_a_first_column_with_gaps() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let at = |needle: &str| {
        text.find(needle)
            .unwrap_or_else(|| panic!("{needle} missing: {text}"))
    };
    let (first_right, last_right) = (at("Right line one"), at("Right line six"));
    for left in [
        "Left line five",
        "Left line six",
        "Left line seven",
        "Left line eight",
    ] {
        let l = at(left);
        assert!(
            l < first_right || l > last_right,
            "{left} is read among the right column's lines:\n{text}"
        );
    }
}
