//! A page may set thousands of clips (ISO 32000-1:2008, 8.5.4). Each costs what it covers,
//! on a page and on a printing plate, and not what the page does.
#![cfg(feature = "rendering")]

mod common;

use common::cost::cpu_timed;
use common::sized_page;
use pdf_oxide::rendering::{render_page, render_separations, RenderOptions};

use pdf_oxide::PdfDocument;
use std::time::Duration;

/// A page of 4,000 by 4,000 points that runs `operators` many times and then fills a square
/// at the corner under the last clip.
fn document(operators: &str, times: usize) -> PdfDocument {
    let content = format!("{}0 0 1 1 k 0 0 9 9 re f", operators.repeat(times));
    let font =
        "/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >>";
    PdfDocument::from_bytes(sized_page(&content, (4_000.0, 4_000.0), font, "", &[])).unwrap()
}

/// The corner square with the last clip in force, and how long the page took.
fn on_the_page(doc: &PdfDocument) -> (Vec<u8>, Duration) {
    let options = RenderOptions::with_dpi(72).as_raw();
    let (image, took) = cpu_timed(|| render_page(doc, 0, &options).unwrap());
    let greens = (3_990..4_000).flat_map(|y| (0..10).map(move |x| (y * 4_000 + x) * 4 + 1));
    (greens.map(|at| image.data[at]).collect(), took)
}

/// The same of the yellow plate.
fn on_the_plates(doc: &PdfDocument) -> (Vec<u8>, Duration) {
    let (plates, took) = cpu_timed(|| render_separations(doc, 0, 72).unwrap());
    let plate = plates
        .iter()
        .find(|plate| plate.ink_name == "Yellow")
        .unwrap();
    let (width, height) = (plate.width as usize, plate.height as usize);
    let levels = (height - 10..height).flat_map(|y| (0..10).map(move |x| y * width + x));
    (levels.map(|at| plate.data[at]).collect(), took)
}

const TIMES: usize = 20_000;

#[test]
fn test_very_many_small_clips_are_quick() {
    for operators in [
        "0 0 4 4 re W n\n",
        "q 0 0 4 4 re W n Q\n",
        "q 2 0 1 200 re W n 0 0 4 4 re W n Q\n",
        "q BT /F1 9 Tf 7 Tr (I) Tj ET Q\n",
    ] {
        let many = document(operators, TIMES);
        let one = document(operators, 1);
        for draw in [on_the_page, on_the_plates] {
            let (expected, _) = draw(&one);
            let (drawn, took) = draw(&many);
            assert_eq!(drawn, expected, "{operators}");
            assert!(took < Duration::from_secs(10), "{operators} {took:?}");
        }
    }
}
