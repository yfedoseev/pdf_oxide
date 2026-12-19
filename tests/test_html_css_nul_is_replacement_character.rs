//! A NUL in CSS reads as U+FFFD, as CSS Syntax 3 §3.3 preprocesses it.
//!
//! The tokenizer documented the replacement but never made it: a NUL became a
//! `Delim` token that split the identifier around it, so `.a\0b` was no
//! selector at all. The converter now replaces NULs before tokenizing, and the
//! tokenizer, whose tokens borrow the text and so cannot carry the
//! replacement, refuses a NUL rather than tokenizing it as something else.

use pdf_oxide::api::Pdf;
use pdf_oxide::html_css::css::{tokenize, TokenizerError};
use pdf_oxide::PdfDocument;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

#[test]
fn test_a_nul_in_a_selector_reads_as_the_replacement_character() {
    let pdf = Pdf::from_html_css(
        "<p class=\"a\u{FFFD}b\">marked</p>",
        ".a\0b { color: red }",
        DEJAVU.to_vec(),
    )
    .expect("convert");
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("re-open");
    let content = String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).into_owned();
    assert!(
        content.contains("1 0 0 rg"),
        "the .a\\u{{FFFD}}b rule did not apply:\n{content}"
    );
}

#[test]
fn test_the_tokenizer_refuses_a_nul() {
    assert_eq!(tokenize("a\0b").unwrap_err(), TokenizerError::NulByte { offset: 1 });
}
