//! Bulleted columns read down each column and two narrow blocks side by
//! side are each read whole. The text is running prose set to a measure, so that no layout is a table by accident.

mod layout_support;

use layout_support::{in_order, page, prose_line, run, Run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

#[test]
fn test_bulleted_items_in_two_columns_read_down_each_column() {
    let mut runs: Vec<Run> = Vec::new();
    for (c, x) in [(1usize, 72.0f32), (2, 330.0)] {
        for n in 0..8 {
            let y = 700.0 - 30.0 * (n + n / 3 * usize::from(c == 2)) as f32;
            runs.push(run(x, y, 10.0, "\u{2022}"));
            runs.push(run(x + 12.0, y, 10.0, &prose_line(c, 2 * n, 10.0, 200.0)));
            runs.push(run(x + 12.0, y - 12.0, 10.0, &prose_line(c, 2 * n + 1, 10.0, 120.0)));
        }
    }
    let first = prose_line(1, 0, 10.0, 200.0);
    let last = prose_line(1, 15, 10.0, 120.0);
    let other = prose_line(2, 0, 10.0, 200.0);
    let other_last = prose_line(2, 15, 10.0, 120.0);
    for (what, out) in surfaces(page(&runs)) {
        if let Err(e) = in_order(&out, &[&first, &last, &other, &other_last]) {
            panic!("{what}: {e}");
        }
    }
}

#[test]
fn test_two_narrow_blocks_of_unequal_length_side_by_side_are_each_read_whole() {
    let mut runs: Vec<Run> = Vec::new();
    for n in 0..4 {
        runs.push(run(72.0, 600.0 - 11.0 * n as f32, 9.0, &prose_line(1, n, 9.0, 110.0)));
    }
    for n in 0..6 {
        runs.push(run(250.0, 600.0 - 11.0 * n as f32, 9.0, &prose_line(2, n, 9.0, 130.0)));
    }
    let (a0, a3) = (prose_line(1, 0, 9.0, 110.0), prose_line(1, 3, 9.0, 110.0));
    let (b0, b5) = (prose_line(2, 0, 9.0, 130.0), prose_line(2, 5, 9.0, 130.0));
    for (what, out) in surfaces(page(&runs)) {
        if let Err(e) = in_order(&out, &[&a0, &a3, &b0, &b5]) {
            panic!("{what}: {e}");
        }
    }
}
