//! A gradient is worked out where the clip lets it through, from no more
//! stops than its colours need.
//!
//! The gradient shader looks through every stop of the ramp at every pixel it
//! is given: the whole page for a pattern that fills a footer rule, or 64
//! stops for a ramp that is one straight line, make a page with one such fill
//! take three times as long. The pixels and stops are counted, not timed.

#![cfg(all(feature = "rendering", feature = "test-support"))]

mod common;

use common::raw_pdf::{one_page, HELVETICA};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

/// A letter page of 612 by 792 points painted with `content`, which may paint
/// the shading `/S` from red to blue across the page or fill with it as the
/// pattern `/P`.
fn page(content: &str, function: &str) -> Vec<u8> {
    let resources = "/Resources<</Shading<</S 6 0 R>>/Pattern<</P 7 0 R>>>>";
    let shading = format!(
        "<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 612 0]/Extend[true true]\
         /Function {function}>>"
    );
    let pattern = b"<</PatternType 2/Shading 6 0 R>>".to_vec();
    one_page(resources, content, HELVETICA, vec![shading.into_bytes(), pattern])
}

const STRAIGHT: &str = "<</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 0 1]/N 1>>";
const CURVED: &str = "<</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 0 1]/N 2>>";

/// The pixels worked out and the stops looked through at each, at 72 dpi.
fn work_of(content: &str, function: &str) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(page(content, function)).expect("open");
    let options = RenderOptions::with_dpi(72).as_raw();
    work::reset();
    let image = render_page(&doc, 0, &options).expect("render");
    assert_eq!((image.width, image.height), (612, 792));
    // The middle of the strip at the foot of the page, which every page here
    // paints: half way from red to blue, by the function's own measure.
    let pixel = 4 * (612 * (792 - 5) + 306);
    let blue = if function == STRAIGHT { 0.5 } else { 0.25 };
    let wanted = [(1.0 - blue) * 255.0, 0.0, blue * 255.0];
    for (got, want) in image.data[pixel..pixel + 3].iter().zip(wanted) {
        assert!((f64::from(*got) - want).abs() <= 1.0, "{got} is not {want}");
    }
    (work::count(Work::GradientPixels), work::count(Work::GradientStops))
}

#[test]
fn test_a_strip_filled_with_a_gradient_works_out_the_strip() {
    assert_eq!(work_of("/Pattern cs /P scn 0 0 612 10 re f", STRAIGHT), (612 * 10, 2));
}

#[test]
fn test_a_clipped_shading_works_out_the_clip() {
    assert_eq!(work_of("0 0 612 10 re W n /S sh", STRAIGHT), (612 * 10, 2));
}

#[test]
fn test_a_straight_ramp_is_two_stops() {
    assert_eq!(work_of("/S sh", STRAIGHT), (612 * 792, 2));
}

#[test]
fn test_a_curved_ramp_is_a_few_stops() {
    let (pixels, stops) = work_of("/S sh", CURVED);
    assert_eq!(pixels, 612 * 792);
    assert!((8..=40).contains(&stops), "{stops} stops");
}
