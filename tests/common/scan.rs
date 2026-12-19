//! Synthetic scanned pages and a scripted recogniser for the OCR tests.
//!
//! A scanned page here is a page whose content draws grey-scale image
//! XObjects under chosen matrices, optionally beside native text. Each image
//! is filled with one grey level that names it, and a black marker sits at
//! the upper-left sample, so a recogniser can tell which image it was handed
//! and whether it arrived upright. `Scripted` stands in for the detector and
//! the recognition model: it answers from the image it is given with boxes
//! in sample coordinates, the way the real engine does.
#![allow(dead_code)]
#![cfg(feature = "ocr")]

use super::{build_pdf_from_objects, stream_body};
use image::DynamicImage;
use pdf_oxide::ocr::{ImageOcr, OcrError, OcrOutput, OcrSpan};
use std::sync::Mutex;

/// One image drawn on the page.
#[derive(Clone)]
pub struct Placed {
    /// Samples across and down.
    pub width: u32,
    pub height: u32,
    /// The matrix `[a b c d e f]` the image is painted under.
    pub cm: [f32; 6],
    /// The grey level of every sample but the marker; names the image.
    pub grey: u8,
    /// The samples themselves, when the image is not one flat grey.
    pub samples: Option<Vec<u8>>,
}

impl Placed {
    /// An image `width` x `height` samples drawn upright, `w` x `h` points
    /// large, with its lower-left corner at `(x, y)`.
    pub fn upright(width: u32, height: u32, x: f32, y: f32, w: f32, h: f32, grey: u8) -> Self {
        Self {
            width,
            height,
            cm: [w, 0.0, 0.0, h, x, y],
            grey,
            samples: None,
        }
    }

    /// The image with these samples (row by row, one byte each) instead of
    /// a flat grey.
    pub fn with_samples(mut self, samples: Vec<u8>) -> Self {
        assert_eq!(samples.len(), (self.width * self.height) as usize);
        self.samples = Some(samples);
        self
    }
}

/// A US-Letter page that draws `images` in order, after the native content
/// `text` (a content-stream fragment using `/F1`, Helvetica).
pub fn scan_page(text: &str, images: &[Placed]) -> Vec<u8> {
    let first_image = 6u32;
    let mut xobjects = String::new();
    let mut content = String::from(text);
    for (n, image) in images.iter().enumerate() {
        xobjects.push_str(&format!("/Im{n} {} 0 R ", first_image + n as u32));
        let [a, b, c, d, e, f] = image.cm;
        content.push_str(&format!("\nq {a} {b} {c} {d} {e} {f} cm /Im{n} Do Q"));
    }
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 5 0 R >> /XObject << {xobjects}>> >> \
                 /Contents 4 0 R >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    for (n, image) in images.iter().enumerate() {
        let samples = image.samples.clone().unwrap_or_else(|| {
            let mut flat = vec![image.grey; (image.width * image.height) as usize];
            flat[0] = 0;
            flat
        });
        objects.push((
            first_image + n as u32,
            0,
            stream_body(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {} /Height {} \
                     /ColorSpace /DeviceGray /BitsPerComponent 8",
                    image.width, image.height
                ),
                &samples,
            ),
        ));
    }
    build_pdf_from_objects(&objects)
}

/// A recognised line: its text and its box in sample coordinates.
pub fn line(text: &str, left: f32, top: f32, right: f32, bottom: f32) -> OcrSpan {
    OcrSpan {
        text: text.to_string(),
        polygon: [[left, top], [right, top], [right, bottom], [left, bottom]],
        confidence: 0.9,
        char_confidences: vec![0.9; text.chars().count()],
    }
}

/// What the recogniser was handed: the image's size, its grey level (taken
/// from the centre sample) and the corner that holds the dark
/// marker.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    pub width: u32,
    pub height: u32,
    pub grey: u8,
    pub marker: &'static str,
}

/// A recogniser that answers each image from a script keyed on its grey
/// level, and remembers what it was shown.
pub struct Scripted {
    answers: Vec<(u8, Vec<OcrSpan>)>,
    pub seen: Mutex<Vec<Seen>>,
}

impl Scripted {
    pub fn new(answers: Vec<(u8, Vec<OcrSpan>)>) -> Self {
        Self {
            answers,
            seen: Mutex::new(Vec::new()),
        }
    }

    pub fn calls(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

impl ImageOcr for Scripted {
    fn ocr_image(&self, image: &DynamicImage) -> Result<OcrOutput, OcrError> {
        let gray = image.to_luma8();
        let (w, h) = gray.dimensions();
        let grey = gray.get_pixel(w / 2, h / 2).0[0];
        self.seen.lock().unwrap().push(Seen {
            width: w,
            height: h,
            grey,
            marker: marker_corner(&gray),
        });
        let spans = self
            .answers
            .iter()
            .find(|(g, _)| *g == grey)
            .map(|(_, s)| s.clone())
            .unwrap_or_default();
        let total = spans.iter().map(|s| s.confidence).sum::<f32>() / spans.len().max(1) as f32;
        Ok(OcrOutput {
            spans,
            total_confidence: total,
        })
    }
}

/// Which corner of `gray` holds the dark marker: "upper-left",
/// "upper-right", "lower-left" or "lower-right"; "none" if no corner does.
fn marker_corner(gray: &image::GrayImage) -> &'static str {
    let (w, h) = gray.dimensions();
    let dark = |x: u32, y: u32| gray.get_pixel(x, y).0[0] < 32;
    if dark(0, 0) {
        "upper-left"
    } else if dark(w - 1, 0) {
        "upper-right"
    } else if dark(0, h - 1) {
        "lower-left"
    } else if dark(w - 1, h - 1) {
        "lower-right"
    } else {
        "none"
    }
}
