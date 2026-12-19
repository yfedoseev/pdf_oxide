//! A rule for a pseudo-element styles the pseudo-element, not its element.
//!
//! The cascade matched `h2::before` against the `h2` itself, so every
//! declaration meant for the generated box — its colour, its
//! `counter-increment` — applied to the heading as well, and a counter
//! incremented on `::before` advanced twice per heading.

use pdf_oxide::html_css::css::{cascade, parse_stylesheet};
use pdf_oxide::html_css::html::parse_document;

#[test]
fn test_before_rule_does_not_style_the_element() {
    let dom = parse_document("<h2>Title</h2>");
    let sheet = parse_stylesheet("h2::before { color: red; content: \"x\" } h2 { margin: 0 }")
        .expect("css");
    let h2 = dom.find_by_tag("h2").expect("h2");
    let styles = cascade(&sheet, dom.element(h2).unwrap(), None);
    assert!(styles.get("color").is_none(), "h2 took ::before's colour");
    assert!(styles.get("content").is_none(), "h2 took ::before's content");
    // **The control.** The element's own rule still applies.
    assert!(styles.get("margin").is_some() || styles.get("margin-top").is_some());
}
