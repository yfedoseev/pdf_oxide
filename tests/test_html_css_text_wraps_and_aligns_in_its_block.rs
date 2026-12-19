//! Text in a block of the HTML to PDF pipeline is wrapped at the block's
//! width, aligned as `text-align` says and spaced by its line height, using
//! the advances of the font it is painted in (CSS 2.1 §9.4.2 and §10.8,
//! CSS Text 3 §4 and §7).
//!
//! Before, every text box was painted as one unbroken string at the top-left
//! of its box, and the block's height came from a half-em-per-character guess,
//! so a long paragraph ran off the page while the blocks below it were spaced
//! as if it had wrapped.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// Left margin of the default page, in points (20 mm).
const MARGIN_PT: f32 = 20.0 * 72.0 / 25.4;

fn convert(html: &str, css: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, css, FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

/// `(top y, left x, right x)` of every span, top-down in page order.
fn spans(doc: &PdfDocument) -> Vec<(f32, f32, f32, String)> {
    let mut v: Vec<(f32, f32, f32, String)> = doc
        .extract_spans(0)
        .expect("spans")
        .into_iter()
        .map(|s| (s.bbox.y, s.bbox.x, s.bbox.x + s.bbox.width, s.text))
        .collect();
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    v
}

const LONG: &str = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu";

#[test]
fn test_a_long_paragraph_wraps_inside_its_block() {
    let doc = convert(&format!("<div>{LONG}</div>"), "div { width: 200px }");
    let s = spans(&doc);
    let mut tops: Vec<i32> = s.iter().map(|x| x.0.round() as i32).collect();
    tops.dedup();
    assert!(tops.len() >= 3, "wrapped onto several lines: {s:?}");
    let right_limit = MARGIN_PT + 200.0 * 0.75 + 1.5;
    for (_, _, right, text) in &s {
        assert!(*right <= right_limit, "{text:?} runs past the block: {right} > {right_limit}");
    }
    let all: String = s.iter().map(|x| x.3.as_str()).collect::<Vec<_>>().join(" ");
    for word in LONG.split(' ') {
        assert!(all.contains(word), "{word} lost in {all:?}");
    }
}

#[test]
fn test_text_align_right_ends_at_the_right_edge_of_the_block() {
    let doc = convert("<p>hi</p>", "p { width: 300px; text-align: right }");
    let s = spans(&doc);
    let right = s.iter().map(|x| x.2).fold(0.0f32, f32::max);
    let want = MARGIN_PT + 300.0 * 0.75;
    assert!((right - want).abs() < 3.0, "ends at {right}, the block's edge is {want}: {s:?}");
}

#[test]
fn test_text_align_center_centres_the_line() {
    let doc = convert("<p>hi</p>", "p { width: 300px; text-align: center }");
    let s = spans(&doc);
    let (left, right) = (
        s.iter().map(|x| x.1).fold(f32::INFINITY, f32::min),
        s.iter().map(|x| x.2).fold(0.0f32, f32::max),
    );
    let middle = MARGIN_PT + 150.0 * 0.75;
    assert!(((left + right) / 2.0 - middle).abs() < 3.0, "{left}..{right} around {middle}");
}

#[test]
fn test_blocks_below_a_wrapped_paragraph_start_below_its_last_line() {
    let doc = convert(
        &format!("<div class=a>{LONG}</div><div class=b>NEXT</div>"),
        "div { width: 200px }",
    );
    let s = spans(&doc);
    let next = s.iter().find(|x| x.3.contains("NEXT")).expect("NEXT");
    let lowest_of_first = s
        .iter()
        .filter(|x| !x.3.contains("NEXT"))
        .map(|x| x.0)
        .fold(f32::INFINITY, f32::min);
    // Page y grows upward: NEXT is below every line of the first block.
    assert!(
        next.0 < lowest_of_first - 6.0,
        "NEXT at {} over the paragraph's last line {}",
        next.0,
        lowest_of_first
    );
}

#[test]
fn test_white_space_pre_keeps_its_line_breaks_and_does_not_wrap() {
    let doc = convert("<pre>one\ntwo\nthree</pre>", "pre { width: 40px }");
    let s = spans(&doc);
    let mut tops: Vec<i32> = s.iter().map(|x| x.0.round() as i32).collect();
    tops.dedup();
    assert_eq!(tops.len(), 3, "{s:?}");
}

#[test]
fn test_br_starts_a_new_line() {
    let doc = convert("<p>first<br>second</p>", "");
    let s = spans(&doc);
    let first = s.iter().find(|x| x.3.contains("first")).unwrap();
    let second = s.iter().find(|x| x.3.contains("second")).unwrap();
    assert!(second.0 < first.0 - 6.0, "{s:?}");
}
