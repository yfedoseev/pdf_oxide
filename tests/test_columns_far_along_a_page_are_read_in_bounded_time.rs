//! Two columns far from the origin, or far from each other, are read in
//! bounded time.
//!
//! The search for the gutter steps across the page by a point or so. Far from
//! the origin such a step is lost in the rounding of the place, and a search
//! that counts on it to arrive never ends.

mod common;

use std::sync::mpsc;
use std::time::Duration;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Twelve rows of two columns, their left edges at `left` and `right`.
fn page(left: f64, right: f64) -> Vec<u8> {
    let content: String = (0..12)
        .flat_map(|row| [(left, "left", row), (right, "right", row)])
        .map(|(x, side, row)| {
            let y = 700 - 12 * row;
            format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({side} line {row} of this column) Tj ET\n")
        })
        .collect();
    common::sized_page(&content, (right + 300.0, 792.0), "", "", &[])
}

/// The page's text, Markdown and HTML, or a failure when they take too long.
fn read(bytes: Vec<u8>) -> [String; 3] {
    let (done, result) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(bytes).expect("the page opens");
        let options = ConversionOptions::default();
        let _ = done.send([
            doc.extract_text(0).unwrap(),
            doc.to_markdown(0, &options).unwrap(),
            doc.to_html(0, &options).unwrap(),
        ]);
    });
    result
        .recv_timeout(Duration::from_secs(20))
        .expect("the page is read in bounded time, and without a panic")
}

#[test]
fn test_columns_far_along_a_page_are_read_one_after_the_other() {
    let column = |side: &str, between: &str| {
        let lines = (0..12).map(|row| format!("{side} line {row} of this column"));
        lines.collect::<Vec<_>>().join(between)
    };
    let (left, right) = (column("left", " "), column("right", " "));
    let expected = [
        format!("{}\n\n\n{}", column("left", "\n"), column("right", "\n")),
        format!("{left}\n\n{right}\n"),
        format!("<p>{left}</p>\n<p>{right}</p>\n"),
    ];
    // At home, far from the origin, and far from each other.
    for (from, to) in [
        (72.0, 320.0),
        (1.7e7, 1.7e7 + 248.0),
        (2e8, 2e8 + 248.0),
        (72.0, 1e9),
    ] {
        assert_eq!(read(page(from, to)), expected, "columns at {from:e} and {to:e}");
    }
}
