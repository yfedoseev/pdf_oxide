//! A form's row of ruled boxes, each a label over the space for its entry,
//! is a table.
//!
//! A form closes with a box of fields in one ruled row — a name, a
//! signature, a date, a check box, an identifier — each label set at the
//! top of its box and the space under it left for the entry. One row of
//! boxes tight around their text is a strip (words highlighted within a
//! line, a chart's scale), not a table; this row's boxes are a label over a
//! field each, and it came out as loose lines, two of them after the
//! page's footer.
//! The page: a heading set beside the row, the row of five boxes 24 pt
//! tall with 7 pt labels at their tops (the check box's two lines fill
//! its box), a second ruled row of wider fields under it, and a footer.
//! Expected: the labels of the first row's closed boxes stand in one row of
//! a Markdown table, in their order, and the label of the box left open on
//! the page's edge is read once.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The labels of the boxes ruled on all sides, in order; the last box,
/// open on the page's edge, holds `Code`.
const LABELS: [&str; 4] = ["Agent's name", "Agent's signature", "Date", "Check if"];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    // The row of boxes: rules above and below, and a rule at each side.
    for (x0, x1) in [
        (86.2f32, 245.1f32),
        (244.6, 396.3),
        (395.8, 461.1),
        (460.5, 518.6),
        (518.2, 576.3),
    ] {
        c.push_str(&format!("{x0} 108 m {x1} 108 l S {x0} 84 m {x1} 84 l S\n"));
    }
    for x in [86.4f32, 244.8, 396.0, 460.8, 518.4] {
        c.push_str(&format!("{x} 83.7 m {x} 108.3 l S\n"));
    }
    c.push_str("491.6 97.5 8 8 re S\n");
    // The row of wider fields under it.
    c.push_str("86.2 72 m 461.1 72 l S 460.5 72 m 576.2 72 l S\n");
    c.push_str("86.4 59.5 m 86.4 84 l S 460.8 59.5 m 460.8 84 l S\n");
    c.push_str("1 w 35.8 60 m 576.3 60 l S 0.5 w\n");
    for (x, t) in [
        (90.4, LABELS[0]),
        (247.8, LABELS[1]),
        (400.0, LABELS[2]),
        (522.4, "Code"),
    ] {
        c.push_str(&format!("BT /F1 7 Tf {x} 100 Td ({t}) Tj ET\n"));
    }
    c.push_str("BT /F1 7 Tf 466.8 97.6 Td (Check if) Tj ET\n");
    c.push_str("BT /F1 7 Tf 466.8 89.2 Td (on own account) Tj ET\n");
    c.push_str("BT /F1 11 Tf 38 93.9 Td (Agent) Tj ET\n");
    c.push_str("BT /F1 7 Tf 89.4 74.5 Td (Office name) Tj ET\n");
    c.push_str("BT /F1 7 Tf 466.8 74.5 Td (Office number) Tj ET\n");
    c.push_str("BT /F1 7 Tf 89.4 62.5 Td (Office address) Tj ET\n");
    c.push_str("BT /F1 8 Tf 36 50.3 Td (See the notes for this form.) Tj ET\n");
    common::one_page(&c)
}

#[test]
fn test_a_form_row_of_labelled_boxes_is_a_table_row() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let row = md
        .lines()
        .find(|l| l.starts_with('|') && l.contains(LABELS[0]))
        .unwrap_or_else(|| panic!("the labels are not a table row: {md}"));
    let mut at = 0;
    for label in LABELS {
        let i = row[at..]
            .find(label)
            .unwrap_or_else(|| panic!("`{label}` is not in order in `{row}`"));
        at += i + label.len();
    }
    assert_eq!(md.matches("Code").count(), 1, "`Code` not read once: {md}");
}
