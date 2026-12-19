//! An unclosed `<style>` or `<script>` runs to the end of the input.
//!
//! A raw-text element's body is everything up to its end tag. When the end tag
//! never comes, the tokenizer stopped at the end of the input and then skipped
//! the length of the end tag it had not found, which put its position past the
//! end; the next read sliced out of bounds and panicked. Through the C, Python
//! and WASM bindings that panic ended the host process. HTML's own rule for
//! this malformation is the one kept here: the body runs to the end of the
//! input.

use pdf_oxide::html_css::html::{tokenize, HtmlToken};

fn raw_text(input: &str) -> Vec<(String, String)> {
    tokenize(input)
        .into_iter()
        .filter_map(|t| match t {
            HtmlToken::RawText { host_tag, body } => Some((host_tag, body)),
            _ => None,
        })
        .collect()
}

#[test]
fn test_an_unclosed_style_body_is_the_rest_of_the_input() {
    assert_eq!(
        raw_text("<style>p { color: red }"),
        [("style".to_string(), "p { color: red }".to_string())]
    );
}

#[test]
fn test_an_unclosed_script_after_content_does_not_panic() {
    assert_eq!(
        raw_text("<p>text</p><script>let a = 1;"),
        [("script".to_string(), "let a = 1;".to_string())]
    );
}

/// **The control.** A closed element and the markup after it read as before.
#[test]
fn test_a_closed_style_is_unchanged() {
    let tokens = tokenize("<style>p { color: red }</style><p>x</p>");
    assert!(matches!(
        &tokens[0],
        HtmlToken::RawText { host_tag, body } if host_tag == "style" && body == "p { color: red }"
    ));
    assert!(tokens.len() > 1, "the paragraph after the style is still read");
}
