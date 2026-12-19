//! A block-level box inside an inline element (CSS 2.1 section 9.2.1.1) is
//! laid out and painted once, between the text before and after it, not once
//! as part of the inline's line and again as a block of its own.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn text_of(html: &str) -> String {
    let pdf = Pdf::from_html_css(html, "", FONT.to_vec()).expect("convert");
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen");
    doc.extract_text(0).expect("text")
}

#[test]
fn test_a_block_inside_a_span_is_painted_once() {
    let text = text_of("<p>before <span>inner <div>BLOCKWORD</div> tail</span> after</p>");
    assert_eq!(text.matches("BLOCKWORD").count(), 1, "{text:?}");
    for word in ["before", "inner", "tail", "after"] {
        assert_eq!(text.matches(word).count(), 1, "{word}: {text:?}");
    }
    let at = |w: &str| text.find(w).unwrap();
    assert!(at("before") < at("inner") && at("inner") < at("BLOCKWORD"), "{text:?}");
    assert!(at("BLOCKWORD") < at("tail") && at("tail") < at("after"), "{text:?}");
}

#[test]
fn test_a_block_two_inlines_deep_is_painted_once() {
    let text = text_of("<p><b><i>one <ul><li>ITEMWORD</li></ul> two</i></b></p>");
    assert_eq!(text.matches("ITEMWORD").count(), 1, "{text:?}");
    assert_eq!(text.matches("two").count(), 1, "{text:?}");
}

/// A guard: an inline with only inline content stays on its line.
#[test]
fn test_an_inline_with_inline_content_stays_in_its_line() {
    let text = text_of("<p>a <span>b <em>c</em></span> d</p>");
    assert!(text.contains("a b c d"), "{text:?}");
}
