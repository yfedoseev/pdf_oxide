//! A ruled table keeps the digits that are its values when it strips form
//! line numbers.
//!
//! A form numbers its lines with a digit at the left of each field, and the
//! ruled-grid reader drops that number. It took a row for numbered when the
//! same digit opened two of its cells, so a label "1 Wages" beside a range
//! "1 9" (minimum and maximum as two runs) lost both ones, and then every
//! cell left holding one digit was cleared: the "9" of the range, and a value
//! "5" in a cell of its own. Only content marked as an artifact may be left
//! out of extracted text (ISO 32000-1:2008 §14.8.2.2); a digit the page shows
//! is content. Numbering counts its lines — 1, 2, 3 down the rows at one x —
//! and only such a sequence is stripped, and only the number itself.

mod common;

use pdf_oxide::PdfDocument;

/// A ruled grid at `cols` with one row per entry of `rows`; each cell is a
/// list of runs `(dx, text)` set `dx` points into the cell, 8 pt type.
fn ruled_table(cols: &[f32], rows: &[Vec<Vec<(f32, &str)>>]) -> Vec<u8> {
    let (top, pitch) = (700.0f32, 16.0f32);
    let mut c = String::from("0.5 w\n");
    for k in 0..=rows.len() {
        let y = top - pitch * k as f32;
        c.push_str(&format!("{} {y} m {} {y} l S\n", cols[0], cols[cols.len() - 1]));
    }
    for x in cols {
        c.push_str(&format!("{x} {} m {x} {top} l S\n", top - pitch * rows.len() as f32));
    }
    for (k, row) in rows.iter().enumerate() {
        let y = top - pitch * (k + 1) as f32 + 4.0;
        for (cell, x) in row.iter().zip(cols) {
            for (dx, text) in cell {
                c.push_str(&format!("BT /F1 8 Tf {} {y} Td ({text}) Tj ET\n", x + dx));
            }
        }
    }
    common::one_page(&c)
}

/// The tokens of the extracted line that holds `name`.
fn line_tokens(text: &str, name: &str) -> Vec<String> {
    let line = text
        .lines()
        .find(|l| l.contains(name))
        .unwrap_or_else(|| panic!("no line for {name}: {text}"));
    line.split(|c: char| c.is_whitespace() || c == '|')
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

#[test]
fn test_form_numbering_strip_keeps_a_range_in_a_row_without_a_sequence() {
    let cols = [72.0f32, 220.0, 320.0];
    let rows = vec![
        vec![vec![(4.0, "Item")], vec![(4.0, "Range")]],
        vec![
            vec![(4.0, "1"), (24.0, "Wages")],
            vec![(4.0, "1"), (40.0, "9")],
        ],
        vec![vec![(4.0, "Hours")], vec![(4.0, "4"), (40.0, "8")]],
    ];
    let text = PdfDocument::from_bytes(ruled_table(&cols, &rows))
        .expect("open")
        .extract_text(0)
        .expect("text");
    let tokens = line_tokens(&text, "Wages");
    assert!(
        tokens.iter().filter(|t| *t == "1").count() == 2 && tokens.contains(&"9".to_string()),
        "the label's 1 and the range 1 9 are kept: {tokens:?} in {text}"
    );
}

#[test]
fn test_form_numbering_strip_keeps_a_one_digit_value_in_a_numbered_row() {
    let cols = [72.0f32, 220.0, 320.0, 390.0];
    let rows = vec![
        vec![
            vec![(4.0, "Field")],
            vec![(4.0, "Amount")],
            vec![(4.0, "Code")],
        ],
        vec![
            vec![(4.0, "1"), (24.0, "Wages")],
            vec![(4.0, "1"), (24.0, "$14.60")],
            vec![(4.0, "5")],
        ],
        vec![
            vec![(4.0, "2"), (24.0, "Tips")],
            vec![(4.0, "2"), (24.0, "$3.00")],
            vec![(4.0, "7")],
        ],
    ];
    let text = PdfDocument::from_bytes(ruled_table(&cols, &rows))
        .expect("open")
        .extract_text(0)
        .expect("text");
    for (name, amount, code) in [("Wages", "$14.60", "5"), ("Tips", "$3.00", "7")] {
        let tokens = line_tokens(&text, name);
        assert!(
            tokens.contains(&amount.to_string()) && tokens.contains(&code.to_string()),
            "{name} keeps {amount} and the value {code}: {tokens:?} in {text}"
        );
    }
}
