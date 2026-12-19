//! The text OCR returns for a page keeps the page's lines and columns.
//!
//! The detector returns one box per line. The page text used to be those
//! boxes sorted into 10-sample bands and joined by spaces: no line breaks,
//! words of one line split across bands when their heights differed, a
//! two-column page read across both columns row by row, and a scan at twice
//! the resolution read differently from the same scan at half of it.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::ocr::{ocr_page, OcrExtractOptions};
use pdf_oxide::PdfDocument;

/// A one-image page, the image `samples` wide and `samples / 2` high.
fn recognised(samples: u32, scale: f32, boxes: &[(&str, f32, f32, f32, f32)]) -> String {
    let page = scan_page(
        "",
        &[Placed::upright(
            samples,
            samples / 2,
            50.0,
            100.0,
            500.0,
            250.0,
            200,
        )],
    );
    let doc = PdfDocument::from_bytes(page).expect("open");
    let spans = boxes
        .iter()
        .map(|(t, l, tp, r, b)| line(t, l * scale, tp * scale, r * scale, b * scale))
        .collect();
    let engine = Scripted::new(vec![(200, spans)]);
    ocr_page(&doc, 0, &engine, &OcrExtractOptions::default()).expect("recognised")
}

#[test]
fn test_each_detected_line_is_a_line_of_the_page_text() {
    let text = recognised(
        1000,
        1.0,
        &[
            ("third line", 40.0, 200.0, 300.0, 220.0),
            ("first line", 40.0, 100.0, 300.0, 120.0),
            ("second line", 40.0, 130.0, 300.0, 150.0),
        ],
    );
    assert_eq!(text, "first line\nsecond line\nthird line");
}

#[test]
fn test_words_of_one_line_stay_together_when_their_boxes_differ_in_height() {
    // "gamma" sits 6 samples higher than "alpha" (a taller box), which put
    // it in the band above; the two are one line.
    let text = recognised(
        1000,
        1.0,
        &[
            ("alpha", 0.0, 100.0, 120.0, 116.0),
            ("gamma", 300.0, 94.0, 420.0, 114.0),
            ("beta", 150.0, 98.0, 270.0, 114.0),
            ("below", 0.0, 130.0, 120.0, 146.0),
        ],
    );
    assert_eq!(text, "alpha beta gamma\nbelow");
}

#[test]
fn test_the_text_does_not_depend_on_the_resolution_of_the_scan() {
    let boxes = [
        ("alpha", 0.0, 100.0, 120.0, 116.0),
        ("gamma", 300.0, 94.0, 420.0, 114.0),
        ("below", 0.0, 130.0, 120.0, 146.0),
    ];
    let coarse = recognised(500, 0.5, &boxes);
    let fine = recognised(2000, 2.0, &boxes);
    let finer = recognised(4000, 4.0, &boxes);
    assert_eq!(coarse, "alpha gamma\nbelow");
    assert_eq!(fine, coarse);
    assert_eq!(finer, coarse);
}

#[test]
fn test_a_page_in_two_columns_is_read_one_column_after_the_other() {
    let mut boxes = Vec::new();
    for (row, y) in [100.0f32, 130.0, 160.0, 190.0].iter().enumerate() {
        boxes.push((format!("left {row}"), 20.0, *y, 220.0, y + 20.0));
        boxes.push((format!("right {row}"), 280.0, *y + 2.0, 480.0, y + 22.0));
    }
    let borrowed: Vec<(&str, f32, f32, f32, f32)> = boxes
        .iter()
        .map(|(t, a, b, c, d)| (t.as_str(), *a, *b, *c, *d))
        .collect();
    let text = recognised(1000, 1.0, &borrowed);
    assert_eq!(text, "left 0\nleft 1\nleft 2\nleft 3\n\nright 0\nright 1\nright 2\nright 3");
}
