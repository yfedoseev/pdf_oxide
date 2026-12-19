//! A title drawn across the gutter of a two-column page over the text of both
//! columns is no part of either: each column is read whole on every surface.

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

/// Line `n` of the column `col`: running text filling a 222 pt measure.
fn line(col: usize, n: usize) -> String {
    prose_line(col, n, 10.0, 222.0)
}

/// `count` lines of the column at `x`, the first at `top`.
fn column(runs: &mut Vec<Run>, col: usize, x: f32, top: f32, count: usize) {
    for n in 0..count {
        runs.push(run(x, top - 13.0 * (n + n / (5 + col)) as f32, 10.0, &line(col, n)));
    }
}

#[test]
fn test_a_watermark_across_the_gutter_does_not_interleave_the_columns() {
    let mut runs = vec![
        run(
            72.0,
            740.0,
            10.0,
            "Abstract line one runs across the full width of the page above both columns",
        ),
        run(
            72.0,
            727.0,
            10.0,
            "Abstract line two runs across the full width of the page above both columns",
        ),
    ];
    column(&mut runs, 1, 72.0, 690.0, 25);
    column(&mut runs, 2, 330.0, 690.0, 26);
    // A light three-line title drawn across the gutter.
    for (i, w) in ["Draft Copy For", "Review Purposes", "Do Not Cite"]
        .iter()
        .enumerate()
    {
        runs.push(run(250.0, 500.0 - 30.0 * i as f32, 28.0, w));
    }
    let mut failed = Vec::new();
    for (what, out) in surfaces(page(&runs)) {
        // Each column reads whole: the last line of the left column comes
        // before the first of the right one, except for the watermark.
        let stripped: String = out
            .lines()
            .filter(|l| {
                !l.contains("Draft Copy")
                    && !l.contains("Review Purposes")
                    && !l.contains("Do Not Cite")
            })
            .collect::<Vec<_>>()
            .join("\n");
        if in_order(&stripped, &[&line(1, 0), &line(1, 24), &line(2, 0), &line(2, 25)]).is_err() {
            failed.push(what);
        }
    }
    assert!(failed.is_empty(), "these surfaces interleave the columns: {failed:?}");
}
