//! OCR reads every image a page draws, not only the largest.
//!
//! A scan is often stored in horizontal strips, and a page can hold several
//! figures with text. Only the image with the most samples was recognised, so
//! most of a stripped page, or every figure but one, was silently missing.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::ocr::{ocr_page, ocr_page_spans, OcrExtractOptions};
use pdf_oxide::PdfDocument;

fn open(images: &[Placed]) -> PdfDocument {
    PdfDocument::from_bytes(scan_page("", images)).expect("open")
}

/// A page scanned in three strips, 612 x 100 pt each, stacked from the top.
fn strips() -> PdfDocument {
    open(&[
        Placed::upright(1224, 200, 0.0, 692.0, 612.0, 100.0, 201),
        Placed::upright(1224, 200, 0.0, 592.0, 612.0, 100.0, 202),
        Placed::upright(1224, 210, 0.0, 492.0, 612.0, 100.0, 203),
    ])
}

fn strip_engine() -> Scripted {
    let one = |text: &str| vec![line(text, 100.0, 60.0, 900.0, 120.0)];
    Scripted::new(vec![
        (201, one("text of the top strip")),
        (202, one("text of the middle strip")),
        (203, one("text of the bottom strip")),
    ])
}

#[test]
fn test_the_text_of_every_strip_of_a_scan_is_read_top_to_bottom() {
    let doc = strips();
    let engine = strip_engine();
    let text = ocr_page(&doc, 0, &engine, &OcrExtractOptions::default()).expect("recognised");
    assert_eq!(
        text,
        "text of the top strip\ntext of the middle strip\ntext of the bottom strip"
    );
    assert_eq!(engine.calls().len(), 3, "each strip is handed to the recogniser");
}

#[test]
fn test_the_spans_of_every_strip_lie_in_their_own_strip() {
    let doc = strips();
    let engine = strip_engine();
    let spans = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(spans.len(), 3);
    // Strips span y 692..792, 592..692 and 492..592; each line sits in the
    // upper half of its strip, 60..120 of 200 samples down.
    for (span, strip_top) in spans.iter().zip([792.0f32, 692.0, 592.0]) {
        let top = span.bbox.y + span.bbox.height;
        assert!(top <= strip_top && top > strip_top - 100.0, "{span:?} in strip {strip_top}");
    }
    assert!(spans[0].bbox.y > spans[1].bbox.y && spans[1].bbox.y > spans[2].bbox.y);
}

/// One image painted twice is recognised once and placed twice.
#[test]
fn test_an_image_drawn_twice_is_recognised_once_and_placed_twice() {
    let same = |y| Placed::upright(1000, 250, 50.0, y, 500.0, 125.0, 210);
    let doc = open(&[same(600.0), same(300.0)]);
    let engine = Scripted::new(vec![(210, vec![line("stamp", 100.0, 50.0, 300.0, 100.0)])]);
    let spans = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(spans.len(), 2, "{spans:?}");
    assert_eq!(engine.calls().len(), 1);
    assert!((spans[0].bbox.y - spans[1].bbox.y).abs() > 100.0);
}

/// Hostile input: a page that draws hundreds of images does not make
/// hundreds of recognition passes.
#[test]
fn test_a_page_of_hundreds_of_images_is_bounded() {
    let images: Vec<Placed> = (0..300u32)
        .map(|n| {
            // Distinct contents so none is taken for a repeat.
            Placed::upright(
                40 + n % 50,
                20 + n / 50,
                10.0,
                10.0 + n as f32,
                30.0,
                10.0,
                1 + (n % 250) as u8,
            )
        })
        .collect();
    let doc = open(&images);
    let engine = Scripted::new(vec![]);
    let started = std::time::Instant::now();
    let _ = ocr_page(&doc, 0, &engine, &OcrExtractOptions::default());
    assert!(engine.calls().len() <= 64, "{} passes", engine.calls().len());
    assert!(started.elapsed().as_secs() < 60);
}
