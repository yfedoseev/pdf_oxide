//! Two ruled tables stacked on a page are read top first in plain text,
//! whether a line of text below both brings them in at once or no text on
//! the page brings them in at all.
//!
//! A line below both tables sits below the top of each; the lower table
//! was the one taken first, and the page printed its tables bottom up.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// A ruled 2 × 2 grid whose top edge is at `top`, its cells `word1`…`word4`.
fn table(top: f32, word: &str) -> String {
    let mut c = format!("0.5 w 72 {} 200 40 re S\n", top - 40.0);
    c.push_str(&format!("172 {top} m 172 {} l S\n", top - 40.0));
    c.push_str(&format!("72 {} m 272 {} l S\n", top - 20.0, top - 20.0));
    for (k, (x, y)) in [
        (76.0, top - 14.0),
        (176.0, top - 14.0),
        (76.0, top - 34.0),
        (176.0, top - 34.0),
    ]
    .iter()
    .enumerate()
    {
        c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({word}{}) Tj ET\n", k + 1));
    }
    c
}

fn page(note: bool) -> Vec<u8> {
    let mut c = format!("{}{}", table(700.0, "upper"), table(500.0, "lower"));
    if note {
        c.push_str("BT /F1 9 Tf 72 300 Td (A note set below both tables.) Tj ET\n");
    }
    one_page(&c)
}

#[test]
fn test_the_upper_table_is_read_first() {
    for note in [true, false] {
        let doc = PdfDocument::from_bytes(page(note)).unwrap();
        assert_eq!(doc.extract_tables(0).unwrap().len(), 2, "note={note}");
        let text = doc.extract_text(0).unwrap();
        let upper = text.find("upper1").expect("upper table");
        let lower = text.find("lower1").expect("lower table");
        assert!(upper < lower, "note={note}: {text}");
        if note {
            assert!(lower < text.find("A note").unwrap(), "{text}");
        }
    }
}
