//! The `dir` attribute, the default of `<pre>`, and what is not painted for an
//! inline element, in the HTML to PDF pipeline.

use pdf_oxide::api::Pdf;
use pdf_oxide::extractors::warnings::drain_global_warnings;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn convert(html: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, "", FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

fn x_of(doc: &PdfDocument, needle: &str) -> f32 {
    let spans = doc.extract_spans(0).expect("spans");
    spans
        .iter()
        .find(|s| s.text.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {spans:?}"))
        .bbox
        .x
}

fn width_of(doc: &PdfDocument, needle: &str) -> f32 {
    let spans = doc.extract_spans(0).expect("spans");
    spans
        .iter()
        .find(|s| s.text.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {spans:?}"))
        .bbox
        .width
}

#[test]
fn test_the_dir_attribute_sets_the_direction_of_a_block() {
    let ltr = x_of(&convert("<p>short</p>"), "short");
    let rtl = x_of(&convert("<p dir='rtl'>short</p>"), "short");
    assert!(rtl > ltr + 150.0, "right-to-left text starts at the right: {rtl} {ltr}");
}

#[test]
fn test_a_declared_direction_wins_over_the_dir_attribute() {
    let ltr = x_of(&convert("<p>short</p>"), "short");
    let declared = x_of(&convert("<p dir='rtl' style='direction: ltr'>short</p>"), "short");
    assert!((declared - ltr).abs() < 0.5, "{declared} {ltr}");
}

#[test]
fn test_an_english_phrase_inside_right_to_left_text_keeps_its_order() {
    let doc = convert("<p dir='rtl'>\u{5d0}\u{5d1} red green blue \u{5d2}\u{5d3}</p>");
    let spans = doc.extract_spans(0).unwrap();
    let text: String = spans
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let at = |w: &str| text.find(w).unwrap_or_else(|| panic!("{w} in {text:?}"));
    // However the line is ordered, the phrase reads forward in it.
    let phrase = &text[at("red")..];
    assert!(phrase.find("green").unwrap() < phrase.find("blue").unwrap(), "{text:?}");
}

#[test]
fn test_pre_keeps_its_spaces_inside_a_normal_block_and_a_rule_can_change_that() {
    let kept = width_of(&convert("<div style='white-space: normal'><pre>a    b</pre></div>"), "a");
    let collapsed = width_of(&convert("<pre style='white-space: normal'>a    b</pre>"), "a");
    assert!(kept > collapsed + 6.0, "{kept} {collapsed}");
}

/// An inline element that is in no line (an inline child of a flex
/// container that also holds a block is not laid out here) has only a
/// placeholder extent: its background is left out, and that is said.
#[test]
fn test_the_background_of_an_inline_element_is_not_painted_at_a_placeholder() {
    let _ = drain_global_warnings();
    let doc = convert(
        "<div style='display: flex'><span style='background-color: #ff0000'>two</span>\
         <div>block</div></div>",
    );
    let content = String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).to_string();
    assert!(!content.contains("1 0 0 rg"), "{content}");
    let said = drain_global_warnings();
    assert!(said.iter().any(|w| w.message.contains("inline element")), "{said:?}");
    assert!(doc.extract_text(0).unwrap().contains("two"));
}

/// A guard: a block-level background is still painted.
#[test]
fn test_the_background_of_a_block_is_painted() {
    let doc = convert("<div style='background-color: #ff0000'>box</div>");
    let content = String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).to_string();
    assert!(content.contains("1 0 0 rg"), "{content}");
}

#[test]
fn test_a_translate_that_is_not_a_finite_number_moves_nothing() {
    let plain = x_of(&convert("<div>mark</div>"), "mark");
    let moved = x_of(&convert("<div style='transform: translate(1e999px, 0)'>mark</div>"), "mark");
    assert!((plain - moved).abs() < 0.5, "{plain} {moved}");
}
