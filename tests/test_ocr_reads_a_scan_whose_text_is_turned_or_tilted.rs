//! A scan whose text is turned a quarter or tilted a few degrees is read.
//!
//! The recognition model reads horizontal text only. When the first reading
//! of an image shows sideways text (boxes taller than wide) the image is
//! read turned either way, and when its lines are tilted it is read
//! straightened; the better reading is kept, and its boxes are carried back
//! to the original image's samples so they land where the text is drawn.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed};
use image::DynamicImage;
use pdf_oxide::ocr::{ocr_page_spans, ImageOcr, OcrError, OcrExtractOptions, OcrOutput};
use pdf_oxide::PdfDocument;
use std::sync::Mutex;

/// A recogniser that answers from the image's shape, and counts its calls.
struct ByShape<F: Fn(&DynamicImage) -> OcrOutput + Send + Sync> {
    answer: F,
    calls: Mutex<usize>,
}

impl<F: Fn(&DynamicImage) -> OcrOutput + Send + Sync> ImageOcr for ByShape<F> {
    fn ocr_image(&self, image: &DynamicImage) -> Result<OcrOutput, OcrError> {
        *self.calls.lock().unwrap() += 1;
        Ok((self.answer)(image))
    }
}

fn output(spans: Vec<pdf_oxide::ocr::OcrSpan>) -> OcrOutput {
    OcrOutput {
        spans,
        total_confidence: 0.9,
    }
}

fn corner(image: &DynamicImage) -> &'static str {
    let g = image.to_luma8();
    let (w, h) = g.dimensions();
    let dark = |x, y| g.get_pixel(x, y).0[0] < 32;
    match (dark(0, 0), dark(w - 1, 0), dark(0, h - 1), dark(w - 1, h - 1)) {
        (true, ..) => "upper-left",
        (_, true, ..) => "upper-right",
        (_, _, true, _) => "lower-left",
        _ => "lower-right",
    }
}

/// 1000 x 500 samples drawn 500 x 250 pt from (50, 100): half a point a sample.
fn landscape_scan(samples: Option<Vec<u8>>) -> PdfDocument {
    let mut image = Placed::upright(1000, 500, 50.0, 100.0, 500.0, 250.0, 207);
    if let Some(s) = samples {
        image = image.with_samples(s);
    }
    PdfDocument::from_bytes(scan_page("", &[image])).expect("open")
}

#[test]
fn test_sideways_text_is_read_by_turning_the_image_and_placed_where_it_is_drawn() {
    // As handed over (landscape) the text is a tall box. Turned a quarter
    // clockwise, the marker at the upper-left goes to the upper-right and
    // the line reads; turned the other way nothing does.
    let engine = ByShape {
        answer: |image: &DynamicImage| {
            if image.width() > image.height() {
                output(vec![line("xx", 100.0, 50.0, 140.0, 450.0)])
            } else if corner(image) == "upper-right" {
                output(vec![line("sideways heading", 50.0, 100.0, 450.0, 140.0)])
            } else {
                output(vec![])
            }
        },
        calls: Mutex::new(0),
    };
    let doc = landscape_scan(None);
    let spans = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(spans.len(), 1, "{spans:?}");
    assert_eq!(spans[0].text, "sideways heading");
    // The turned reading's box (50..450, 100..140 of 500 x 1000) is, in the
    // original samples, x 100..140 and y 50..450; at half a point a sample
    // from (50, 100) on a 250 pt high image that is x 100..120, y 125..325.
    let b = spans[0].bbox;
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
    assert!(
        near(b.x, 100.0) && near(b.y, 125.0) && near(b.width, 20.0) && near(b.height, 200.0),
        "{b:?}"
    );
    assert_eq!(*engine.calls.lock().unwrap(), 3, "as is, turned each way");
}

#[test]
fn test_upright_text_is_read_once() {
    // Guard: an upright reading is not read again.
    let engine = ByShape {
        answer: |_: &DynamicImage| output(vec![line("level text", 100.0, 100.0, 500.0, 140.0)]),
        calls: Mutex::new(0),
    };
    let doc = landscape_scan(None);
    ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(*engine.calls.lock().unwrap(), 1);
}

/// Black bars 6 samples thick every 36, tilted 3.5 degrees clockwise.
fn tilted_lines() -> Vec<u8> {
    let (w, h) = (1000usize, 500usize);
    let mut samples = vec![255u8; w * h];
    let slope = 3.5f32.to_radians().tan();
    for row in 0..12 {
        let y0 = 40.0 + row as f32 * 36.0;
        for x in 60..940 {
            let centre = y0 + (x as f32 - 500.0) * slope;
            for dy in -3..3 {
                let y = (centre + dy as f32).round();
                if y >= 0.0 && (y as usize) < h {
                    samples[y as usize * w + x] = 0;
                }
            }
        }
    }
    samples
}

#[test]
fn test_tilted_lines_are_read_straightened_and_placed_at_the_image_centre() {
    // The original image reads poorly; the straightened canvas (larger than
    // the image) reads well, with a box centred on the canvas.
    let engine = ByShape {
        answer: |image: &DynamicImage| {
            if image.width() == 1000 && image.height() == 500 {
                output(vec![{
                    let mut weak = line("tilted", 100.0, 100.0, 300.0, 140.0);
                    weak.confidence = 0.3;
                    weak
                }])
            } else {
                let (cx, cy) = (image.width() as f32 / 2.0, image.height() as f32 / 2.0);
                output(vec![line(
                    "tilted lines of text",
                    cx - 100.0,
                    cy - 20.0,
                    cx + 100.0,
                    cy + 20.0,
                )])
            }
        },
        calls: Mutex::new(0),
    };
    let doc = landscape_scan(Some(tilted_lines()));
    let spans = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(spans.len(), 1, "{spans:?}");
    assert_eq!(spans[0].text, "tilted lines of text");
    // The box centred on the straightened canvas is centred on the image,
    // which sits at the centre of its placement: (50 + 250, 100 + 125).
    let b = spans[0].bbox;
    let centre = (b.x + b.width / 2.0, b.y + b.height / 2.0);
    assert!((centre.0 - 300.0).abs() < 1.0 && (centre.1 - 225.0).abs() < 1.0, "{centre:?}");
    assert_eq!(*engine.calls.lock().unwrap(), 2, "as is, then straightened");
}

#[test]
fn test_level_lines_are_not_straightened() {
    // Guard: level lines are read once.
    let mut samples = vec![255u8; 1000 * 500];
    for row in 0..12 {
        for x in 60..940 {
            for dy in 0..6 {
                samples[(40 + row * 36 + dy) * 1000 + x] = 0;
            }
        }
    }
    let engine = ByShape {
        answer: |_: &DynamicImage| output(vec![line("level", 100.0, 100.0, 300.0, 140.0)]),
        calls: Mutex::new(0),
    };
    let doc = landscape_scan(Some(samples));
    ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(*engine.calls.lock().unwrap(), 1);
}
