//! Bulleted items set in two columns, each item a line and its continuation,
//! are read down the first column and then down the second on every surface.

mod layout_support;

use layout_support::{in_order, page, run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

#[test]
fn test_bulleted_items_in_two_columns_read_down_each_column() {
    let mut runs = Vec::new();
    for c in 0..2usize {
        let x = if c == 0 { 72.0 } else { 330.0 };
        for n in 0..10 {
            let y = 700.0 - 26.0 * n as f32;
            runs.push(run(x, y, 10.0, "\u{2022}"));
            runs.push(run(
                x + 12.0,
                y,
                10.0,
                &format!("Item C{c}N{n:02} first line of the bullet"),
            ));
            runs.push(run(x + 12.0, y - 12.0, 10.0, &format!("continues here C{c}N{n:02}b")));
        }
    }
    for (what, out) in surfaces(page(&runs)) {
        if let Err(e) = in_order(&out, &["C0N00", "C0N09b", "C1N00", "C1N09b"]) {
            panic!("{what}: {e}");
        }
    }
}
