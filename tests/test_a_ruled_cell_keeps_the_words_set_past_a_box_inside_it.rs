//! A ruled cell keeps the words of its lines that run on past a box of entry
//! squares drawn inside it.
//!
//! Page: a form of two ruled rows, four cells each, and a row below them.
//! The last cell of each row holds three lines of instructions, and at its
//! foot a box of entry squares that begins partway across the cell. The box
//! lends the grid a column boundary at its left side. Above the box in the
//! second row the page draws no cell, and the lines run on across that
//! boundary into the open space, which the row's rules close above and
//! below and the form's outer edge closes on the right.
//!
//! Expected: every word of both cells is in the table and in the Markdown,
//! in its cell. The words past the box's left side are not dropped for
//! standing where the row draws no cell of their own.
//!
//! ISO 32000-1:2008 §8.5.2–8.5.3: the rules and boxes are stroked path
//! segments; §9.4.4: each glyph is placed where the text matrix puts it,
//! whatever the rules beside it. Every glyph the page shows is text of the
//! page (§9.10), and a line set inside a cell is that cell's text.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Cell sides, left to right: signature, date, occupation, instructions.
const XS: [f32; 5] = [91.6, 273.6, 324.0, 460.8, 576.0];
/// Row lines, top first: the two rows of the form, then the row below.
const YS: [f32; 4] = [330.0, 300.0, 270.0, 258.0];
/// Where the box of entry squares begins inside the last cell.
const BOX_X: f32 = 504.0;

/// The instruction lines of each row's last cell, a word at a time.
const LINES: [[&str; 3]; 2] = [
    [
        "When a code was issued to you",
        "type the code in the squares",
        "(as the guide shows)",
    ],
    [
        "When a code was issued to the other",
        "type the code in the squares",
        "(as the guide shows)",
    ],
];

/// One line of text set from `x` at baseline `y` in 7 pt.
fn line(x: f32, y: f32, text: &str) -> String {
    let escaped = text.replace('(', "\\(").replace(')', "\\)");
    format!("BT /F1 7 Tf {x:.2} {y:.2} Td ({escaped}) Tj ET\n")
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    for r in 0..2 {
        let (top, bottom) = (YS[r], YS[r + 1]);
        // The cells are white boxes, ruled at their foot and sides.
        for k in 0..4 {
            c += &format!("1 g {} {bottom} {} {} re f\n", XS[k], XS[k + 1] - XS[k], top - bottom);
        }
        c += &format!("0 G 0.5 w {} {bottom} m {} {bottom} l S\n", XS[0], XS[4]);
        // The form's sides, its outer edge among them, are ruled down the row.
        for x in &XS[1..5] {
            c += &format!("{x} {bottom} m {x} {top} l S\n");
        }
        // The box of entry squares at the foot of the last cell.
        c += &format!("1 w {} {} {} 11 re S\n", BOX_X + 0.5, bottom + 0.5, XS[4] - BOX_X - 1.0);
        for k in 1..6 {
            let x = BOX_X + 12.0 * k as f32;
            c += &format!("{x} {} m {x} {} l S\n", bottom + 0.5, bottom + 11.0);
        }
        c += &format!("0.5 w {} {top} m {} {top} l S\n", XS[0], XS[4]);
    }
    // The row below: a phone cell and a wide cell.
    c += &format!("1 g {} {} {} 12 re f\n", XS[1], YS[3], XS[4] - XS[1]);
    c += &format!("0 G 0.5 w {} {} m {} {} l S\n", XS[0], YS[3], XS[4], YS[3]);
    c += &format!("{} {} m {} {} l S\n", XS[1], YS[3], XS[1], YS[2]);
    c += "0 g\n";
    for (r, labels) in [
        ["Signer one", "Date", "Trade of signer one"],
        ["Signer two", "Date", "Trade of signer two"],
    ]
    .iter()
    .enumerate()
    {
        for (k, label) in labels.iter().enumerate() {
            c += &line(XS[k] + 4.0, YS[r] - 8.0, label);
        }
        for (j, text) in LINES[r].iter().enumerate() {
            c += &line(XS[3] + 4.0, YS[r] - 7.5 - 8.5 * j as f32, text);
        }
    }
    c += &line(XS[0] + 9.0, YS[2] - 9.0, "Call number");
    c += &line(XS[1] + 4.0, YS[2] - 9.0, "Mail box");
    one_page(&c)
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

#[test]
fn test_every_word_of_the_instruction_cells_is_in_the_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let cells: Vec<String> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.clone())
        .collect();
    assert!(!cells.is_empty(), "the form is a table");
    for lines in LINES {
        let want = words(&lines.join(" "));
        assert!(
            cells.iter().any(|c| words(c) == want),
            "a cell reads its three lines whole, {want:?}: {cells:?}"
        );
    }
}

#[test]
fn test_every_word_of_the_instruction_cells_is_in_the_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for word in ["other", "type", "code", "squares"] {
        let drawn = LINES
            .iter()
            .flat_map(|l| l.iter())
            .flat_map(|l| l.split(' '))
            .filter(|w| *w == word)
            .count();
        let read = md
            .split_whitespace()
            .filter(|w| w.trim_matches('|') == word)
            .count();
        assert!(read >= drawn, "{word:?} drawn {drawn} times, read {read}: {md}");
    }
}
