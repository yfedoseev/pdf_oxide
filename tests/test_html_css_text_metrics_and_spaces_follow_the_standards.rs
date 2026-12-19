//! Line height, white space and soft hyphens in laid-out text (CSS 2.1
//! section 10.8.1, CSS Text 3 sections 4 and 5): a percentage or `em` line
//! height is a length from the element that declares it, a no-break space is
//! text, a line break gives its line a height, only spaces, tabs and line
//! breaks collapse, and a soft hyphen shows only where the line breaks.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// Points in a CSS px.
const PT: f32 = 0.75;

fn convert(html: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, "", FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

fn y_of(doc: &PdfDocument, needle: &str) -> f32 {
    let spans = doc.extract_spans(0).expect("spans");
    spans
        .iter()
        .find(|s| s.text.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {spans:?}"))
        .bbox
        .y
}

#[test]
fn test_a_percentage_line_height_is_a_share_of_the_declaring_elements_font() {
    let doc = convert("<p style='font-size: 20px; line-height: 150%; margin: 0'>AAA<br>BBB</p>");
    let gap = y_of(&doc, "AAA") - y_of(&doc, "BBB");
    assert!((gap - 30.0 * PT).abs() < 0.6, "gap {gap}");
}

/// The length is worked out where it is declared: a child with a larger font
/// inherits the parent's 30px, not 150% of its own.
#[test]
fn test_a_percentage_line_height_inherits_as_a_length() {
    let doc = convert(
        "<div style='font-size: 20px; line-height: 150%'>\
         <p style='font-size: 40px; margin: 0'>AAA<br>BBB</p></div>",
    );
    let gap = y_of(&doc, "AAA") - y_of(&doc, "BBB");
    assert!((gap - 30.0 * PT).abs() < 0.6, "gap {gap}");
}

#[test]
fn test_a_unitless_line_height_inherits_as_a_number() {
    let doc = convert(
        "<div style='font-size: 20px; line-height: 1.5'>\
         <p style='font-size: 40px; margin: 0'>AAA<br>BBB</p></div>",
    );
    let gap = y_of(&doc, "AAA") - y_of(&doc, "BBB");
    assert!((gap - 60.0 * PT).abs() < 0.6, "gap {gap}");
}

#[test]
fn test_a_line_height_in_rem_is_a_share_of_the_root_font() {
    let doc = convert("<p style='line-height: 3rem; margin: 0'>AAA<br>BBB</p>");
    let gap = y_of(&doc, "AAA") - y_of(&doc, "BBB");
    assert!((gap - 48.0 * PT).abs() < 0.6, "gap {gap}");
}

#[test]
fn test_a_line_height_that_is_not_a_number_is_ignored() {
    let doc = convert("<p style='line-height: 1e999; margin: 0'>AAA<br>BBB</p>");
    let gap = y_of(&doc, "AAA") - y_of(&doc, "BBB");
    assert!(gap.is_finite() && gap > 5.0 && gap < 40.0, "gap {gap}");
}

#[test]
fn test_a_paragraph_of_a_no_break_space_takes_a_line() {
    let plain = y_of(&convert("<p>one</p><p></p><p>two</p>"), "two");
    let spaced = y_of(&convert("<p>one</p><p>&nbsp;</p><p>two</p>"), "two");
    assert!(plain - spaced > 10.0 * PT, "the line is there: {plain} {spaced}");
}

#[test]
fn test_a_paragraph_of_only_a_line_break_takes_a_line() {
    let plain = y_of(&convert("<p>one</p><p></p><p>two</p>"), "two");
    let broken = y_of(&convert("<p>one</p><p><br></p><p>two</p>"), "two");
    assert!(plain - broken > 10.0 * PT, "the line is there: {plain} {broken}");
}

#[test]
fn test_a_wide_space_character_is_not_collapsed_with_its_neighbour() {
    let width = |html: &str| {
        let doc = convert(html);
        let spans = doc.extract_spans(0).unwrap();
        spans.iter().map(|s| s.bbox.width).fold(0.0f32, f32::max)
    };
    let plain = width("<p>AABB</p>");
    let wide = width("<p>AA\u{2003}\u{2003}BB</p>");
    let one = width("<p>AA BB</p>");
    // Two em spaces at 16px are 24pt; one collapsed space is a few points.
    assert!(wide - plain > 15.0, "{wide} {plain}");
    assert!(one - plain < 8.0, "{one} {plain}");
    // Ordinary spaces still collapse.
    assert!((width("<p>AA     BB</p>") - one).abs() < 0.5);
}

/// A soft hyphen takes no room and shows nothing in a line that does not
/// break there.
#[test]
fn test_a_soft_hyphen_is_invisible_in_a_line_that_does_not_break_there() {
    let text = convert("<p>ab&shy;cd</p>").extract_text(0).unwrap();
    assert!(text.contains("abcd"), "{text:?}");
    assert!(!text.contains('-') && !text.contains('\u{ad}'), "{text:?}");
}

#[test]
fn test_a_soft_hyphen_shows_a_hyphen_where_the_line_breaks() {
    let doc = convert("<div style='width: 60px'>ab&shy;cdefghij&shy;klmnop</div>");
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.len() > 1, "the word is broken over lines: {spans:?}");
    assert!(spans.iter().any(|s| s.text.ends_with('-')), "{spans:?}");
    let letters: String = spans
        .iter()
        .flat_map(|s| s.text.chars())
        .filter(|c| c.is_alphabetic())
        .collect();
    assert_eq!(letters, "abcdefghijklmnop");
}
