//! A ruled table whose value columns are set as one run per row — the
//! values separated by spaces that word spacing (`Tw`) widens to the column
//! pitch — is read once: the run's values are the cells' text, and the run
//! is not printed again after the table.
//!
//! ISO 32000-1:2008 §9.3.3: word spacing is added to each space. The run
//! ends with a space as wide as a column, so its box reached past the cell
//! holding its last value and no cell was found to own it.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const XS: [f32; 5] = [100.0, 310.0, 380.0, 450.0, 530.0];
const ROWS: [[&str; 4]; 4] = [
    ["Substance", "to air", "to water", "to land"],
    ["Alpha", "-", "1", "1"],
    ["Beta", "1", "1", "1"],
    ["Gamma", "-", "1", "-"],
];

fn page() -> Vec<u8> {
    let ys: Vec<f32> = (0..5).map(|k| 700.0 - 18.0 * k as f32).collect();
    let mut c = String::from("0.5 w\n");
    for y in &ys {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[4]));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", ys[0], ys[4]));
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = ys[k] - 12.0;
        c.push_str(&format!("BT /F1 8 Tf {} {y} Td ({} ) Tj ET\n", XS[0] + 4.0, row[0]));
        if k == 0 {
            for (x, t) in XS[1..].iter().zip(&row[1..]) {
                c.push_str(&format!("BT /F1 8 Tf {} {y} Td ({t}) Tj ET\n", x + 4.0));
            }
        } else {
            c.push_str(&format!(
                "BT /F1 8 Tf {} {y} Td 66 Tw ({} {} {} ) Tj ET\n",
                XS[1] + 10.0,
                row[1],
                row[2],
                row[3]
            ));
        }
    }
    one_page(&c)
}

#[test]
fn test_the_values_are_the_cells_text() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1);
    let row: Vec<&str> = tables[0].rows[1]
        .cells
        .iter()
        .map(|c| c.text.trim())
        .collect();
    assert_eq!(row, ["Alpha", "-", "1", "1"]);
}

#[test]
fn test_no_row_of_values_is_read_twice() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        // Anywhere on the page, before the table or after it: each label once,
        // and as many values as the table holds — six `1`s and three `-`.
        for label in ["Alpha", "Beta", "Gamma"] {
            assert_eq!(out.matches(label).count(), 1, "{surface}: {label}: {out}");
        }
        let words: Vec<&str> = out
            .split(|c: char| c.is_whitespace() || c == '|' || c == '<' || c == '>')
            .collect();
        assert_eq!(words.iter().filter(|w| **w == "1").count(), 6, "{surface}: {out}");
        assert_eq!(words.iter().filter(|w| **w == "-").count(), 3, "{surface}: {out}");
    }
}
