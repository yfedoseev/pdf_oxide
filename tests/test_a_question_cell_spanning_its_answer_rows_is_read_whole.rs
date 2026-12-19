//! A survey table whose first two columns — the item number and the question
//! — span the rows of the answers beside them is read with each spanning
//! cell whole: the question's lines are one cell's text, written once, and
//! none of them is left in the page's flow or read again after the table.
//!
//! The row rules between the answers are drawn only across the answer
//! columns, starting at the divider; the spanning cells' sides run the full
//! height. ISO 32000-1:2008 §14.8.4.3.4 (Table 348, `RowSpan`): one cell may
//! span several rows.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Dividers: number, question, answer, count, share.
const XS: [f32; 6] = [72.0, 120.0, 230.0, 330.0, 400.0, 480.0];
/// Row lines, top first: header, three answer rows, total.
const YS: [f32; 6] = [700.0, 676.0, 652.0, 628.0, 584.0, 564.0];

const QUESTION: [&str; 4] = ["How often do", "you practise", "these skills", "each week?"];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    // Header bottom, table top and bottom, and the total row's top: full width.
    for y in [YS[0], YS[1], YS[4], YS[5]] {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[5]));
    }
    // Between the answers: from the answer column's divider only.
    for y in [YS[2], YS[3]] {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[2], XS[5]));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", YS[0], YS[5]));
    }
    let header = ["No.", "Question", "Answer", "Count", "Share"];
    for (i, h) in header.iter().enumerate() {
        c.push_str(&format!("BT /F1 9 Tf {} 685 Td ({h}) Tj ET\n", XS[i] + 4.0));
    }
    c.push_str(&format!("BT /F1 9 Tf {} 630 Td (1) Tj ET\n", XS[0] + 4.0));
    for (k, line) in QUESTION.iter().enumerate() {
        let y = 660.0 - 11.0 * k as f32;
        c.push_str(&format!("BT /F1 9 Tf {} {y} Td ({line}) Tj ET\n", XS[1] + 4.0));
    }
    for (k, (a, n, sh)) in [
        ("Always", "12", "40 %"),
        ("Sometimes", "8", "26.66 %"),
        ("Never", "10", "33.33 %"),
    ]
    .iter()
    .enumerate()
    {
        let y = [661.0, 637.0, 602.0][k];
        for (i, t) in [(2, a), (3, n), (4, sh)] {
            c.push_str(&format!("BT /F1 9 Tf {} {y} Td ({t}) Tj ET\n", XS[i] + 4.0));
        }
    }
    c.push_str(&format!("BT /F1 9 Tf {} 571 Td (Total) Tj ET\n", XS[0] + 4.0));
    c.push_str(&format!("BT /F1 9 Tf {} 571 Td (30) Tj ET\n", XS[3] + 4.0));
    c.push_str(&format!("BT /F1 9 Tf {} 571 Td (100%) Tj ET\n", XS[4] + 4.0));
    one_page(&c)
}

#[test]
fn test_the_question_is_one_cell_of_the_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table");
    let cells: Vec<String> = tables[0]
        .rows
        .iter()
        .flat_map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.split_whitespace().collect::<Vec<_>>().join(" "))
        })
        .collect();
    let whole = QUESTION.join(" ");
    assert!(cells.contains(&whole), "the question is not one cell: {cells:?}");
}

#[test]
fn test_each_line_of_the_question_is_read_once() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        for line in QUESTION {
            assert_eq!(out.matches(line).count(), 1, "{surface}: {line:?} once: {out}");
        }
    }
}
