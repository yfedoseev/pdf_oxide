use super::*;
use crate::html_css::css::matcher::{match_selector_list, Element as CssElement};
use crate::html_css::css::parser::{parse_stylesheet, Rule};
use crate::html_css::css::selectors::parse_selector_list;

fn dom(html: &str) -> Dom {
    parse_document(html)
}

fn first_element(d: &Dom, tag: &str) -> NodeId {
    d.find_by_tag(tag)
        .unwrap_or_else(|| panic!("must find <{tag}>"))
}

/// HTML §13.2.6.4 (tree construction, "in body"): a document without
/// `html` and `body` start tags has them implied. A fragment such as
/// `<p>hello</p>` parsed to a paragraph under the document root, so a
/// stylesheet's `body { background-color }` matched nothing and the
/// canvas propagation of CSS 2.1 §14.2 had no body to read; the
/// paragraph became the root element and its own background was taken
/// for the canvas's.
#[test]
fn a_fragment_gets_its_implied_html_and_body() {
    let d = dom("<p>hello</p><p>world</p>");
    let root_kids: Vec<&str> = d
        .node(Dom::ROOT)
        .children
        .iter()
        .filter_map(|&c| match &d.node(c).kind {
            NodeKind::Element { tag, .. } => Some(tag.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(root_kids, ["html"], "the root element is html");
    let html = first_element(&d, "html");
    let body = first_element(&d, "body");
    assert_eq!(d.node(body).parent, Some(html), "body is html's child");
    let ps: Vec<NodeId> = d
        .node(body)
        .children
        .iter()
        .copied()
        .filter(|&c| matches!(&d.node(c).kind, NodeKind::Element { tag, .. } if tag == "p"))
        .collect();
    assert_eq!(ps.len(), 2, "both paragraphs are body's children");
}

/// A document that writes its own `html` and `body` is left alone.
#[test]
fn explicit_html_and_body_are_not_doubled() {
    let d = dom("<html><body><p>hello</p></body></html>");
    let htmls = d
        .iter_elements()
        .filter(|&id| matches!(&d.node(id).kind, NodeKind::Element { tag, .. } if tag == "html"))
        .count();
    let bodies = d
        .iter_elements()
        .filter(|&id| matches!(&d.node(id).kind, NodeKind::Element { tag, .. } if tag == "body"))
        .count();
    assert_eq!((htmls, bodies), (1, 1));
}

#[test]
fn parse_simple_paragraph() {
    let d = dom("<p>hello</p>");
    let p = first_element(&d, "p");
    let kids = &d.node(p).children;
    assert_eq!(kids.len(), 1);
    match &d.node(kids[0]).kind {
        NodeKind::Text(s) => assert_eq!(s, "hello"),
        other => panic!("expected text, got {other:?}"),
    }
}

#[test]
fn parse_attributes() {
    let d = dom(r#"<a href="x" class="foo bar" id="z">link</a>"#);
    let a = first_element(&d, "a");
    let el = d.element(a).unwrap();
    assert_eq!(el.id(), Some("z"));
    assert!(el.has_class("foo"));
    assert!(el.has_class("bar"));
    assert!(!el.has_class("baz"));
    assert_eq!(el.attribute("href"), Some("x"));
}

#[test]
fn nested_structure() {
    let d = dom("<div><p>a</p><p>b</p></div>");
    let div = first_element(&d, "div");
    let kids = &d.node(div).children;
    assert_eq!(kids.len(), 2);
    for &k in kids {
        assert!(matches!(d.node(k).kind, NodeKind::Element { ref tag, .. } if tag == "p"));
    }
}

#[test]
fn implicit_p_close_on_new_block() {
    let d = dom("<p>first<p>second");
    // Should produce two sibling <p>s, not nested — under the implied body.
    let body_or_root = d.find_by_tag("body").unwrap_or(Dom::ROOT);
    let kids = &d.node(body_or_root).children;
    assert_eq!(
        kids.iter()
            .filter(|&&k| matches!(d.node(k).kind, NodeKind::Element { ref tag, .. } if tag == "p"))
            .count(),
        2
    );
}

#[test]
fn implicit_li_close() {
    let d = dom("<ul><li>a<li>b<li>c</ul>");
    let ul = first_element(&d, "ul");
    let kids = &d.node(ul).children;
    let li_count = kids
        .iter()
        .filter(|&&k| matches!(d.node(k).kind, NodeKind::Element { ref tag, .. } if tag == "li"))
        .count();
    assert_eq!(li_count, 3);
}

#[test]
fn void_element_no_close_needed() {
    let d = dom("<div><br><br><br></div>");
    let div = first_element(&d, "div");
    assert_eq!(d.node(div).children.len(), 3);
}

#[test]
fn style_block_preserved_as_raw_text() {
    let d = dom("<head><style>p{color:red;}</style></head>");
    let style = first_element(&d, "style");
    let kid = d.node(style).children[0];
    match &d.node(kid).kind {
        NodeKind::RawText { body, .. } => assert!(body.contains("color:red")),
        other => panic!("expected RawText, got {other:?}"),
    }
}

#[test]
fn entities_decoded_in_text() {
    let d = dom("<p>Bread &amp; butter</p>");
    let p = first_element(&d, "p");
    let kid = d.node(p).children[0];
    if let NodeKind::Text(s) = &d.node(kid).kind {
        assert_eq!(s, "Bread & butter");
    } else {
        panic!();
    }
}

// ---- Element trait integration with the CSS matcher -----------

#[test]
fn cascade_matches_against_dom() {
    let d = dom(
        r#"<html><body><div id="main" class="container"><p class="lead">x</p></div></body></html>"#,
    );
    let p = first_element(&d, "p");
    let pe = d.element(p).unwrap();

    let ss = parse_stylesheet("p.lead {}").unwrap();
    let r = match &ss.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    let list = parse_selector_list(&r.prelude).unwrap();
    assert!(match_selector_list(&list, pe));
}

#[test]
fn descendant_combinator_via_dom() {
    let d = dom(r#"<html><body><div id="main"><span><a>x</a></span></div></body></html>"#);
    let a = first_element(&d, "a");
    let ae = d.element(a).unwrap();

    let ss = parse_stylesheet("#main a {}").unwrap();
    let r = match &ss.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    let list = parse_selector_list(&r.prelude).unwrap();
    assert!(match_selector_list(&list, ae));
}

#[test]
fn nth_child_via_dom() {
    let d = dom("<ul><li>a</li><li>b</li><li>c</li></ul>");
    let lis: Vec<NodeId> = d
        .iter_elements()
        .filter(|&id| matches!(d.node(id).kind, NodeKind::Element { ref tag, .. } if tag == "li"))
        .collect();
    assert_eq!(lis.len(), 3);
    let pe2 = d.element(lis[1]).unwrap();
    assert_eq!(pe2.sibling_index(), 2);
}

#[test]
fn parent_skips_document_root() {
    let d = dom("<html><body></body></html>");
    let html = d.element(first_element(&d, "html")).unwrap();
    // <html>'s parent is the synthetic Document, but we mask that
    // out so :root matches.
    assert!(html.parent().is_none());
}

#[test]
fn case_insensitive_attribute_lookup() {
    let d = dom(r#"<input TYPE="text">"#);
    let inp = d.element(first_element(&d, "input")).unwrap();
    // attribute() lookup is case-insensitive.
    assert_eq!(inp.attribute("type"), Some("text"));
    assert_eq!(inp.attribute("TYPE"), Some("text"));
}

/// The positions of 2,000 siblings are counted once, not for each of them again.
#[test]
fn test_selectors_by_position_take_linear_time() {
    const PAIRS: usize = 1000;
    let d = dom(&format!("<div>{}</div>", "<p>a</p>\n<span>b</span>\n".repeat(PAIRS)));
    let div = first_element(&d, "div");
    let is_element = |&k: &NodeId| matches!(d.node(k).kind, NodeKind::Element { .. });
    let kids: Vec<NodeId> = d
        .node(div)
        .children
        .iter()
        .copied()
        .filter(is_element)
        .collect();
    assert_eq!(kids.len(), 2 * PAIRS);
    let matching = |selector: &str| -> Vec<usize> {
        let css = format!("{selector} {{}}");
        let sheet = parse_stylesheet(&css).unwrap();
        let list = match &sheet.rules[0] {
            Rule::Qualified(q) => parse_selector_list(&q.prelude).unwrap(),
            _ => unreachable!(),
        };
        (0..kids.len())
            .filter(|&i| match_selector_list(&list, d.element(kids[i]).unwrap()))
            .collect()
    };
    let started = crate::test_clock::thread_cpu();
    let none: [usize; 0] = [];
    let odd: Vec<usize> = (0..PAIRS).map(|i| 2 * i + 1).collect();
    let after_a_span: Vec<usize> = (1..PAIRS).map(|i| 2 * i).collect();
    assert_eq!(matching(":nth-child(even)"), odd);
    assert_eq!(matching(":first-child"), [0]);
    assert_eq!(matching(":last-child"), [2 * PAIRS - 1]);
    assert_eq!(matching(":nth-last-child(3)"), [2 * PAIRS - 3]);
    assert_eq!(matching(":only-child"), none);
    assert_eq!(matching("p:nth-of-type(3)"), [4]);
    assert_eq!(matching("span:first-of-type"), [1]);
    assert_eq!(matching("p:last-of-type"), [2 * PAIRS - 2]);
    assert_eq!(matching("span:nth-last-of-type(2)"), [2 * PAIRS - 3]);
    assert_eq!(matching(":only-of-type"), none);
    assert_eq!(matching("span + p"), after_a_span);
    let took = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
}

/// A node put into the tree after the positions were counted has one of its own.
#[test]
fn test_a_node_added_after_the_count_is_its_own_only_sibling() {
    let mut d = dom("<div><p>a</p><p>b</p></div>");
    let first = first_element(&d, "p");
    assert_eq!(d.sibling_info(first).count, 2);
    let node = d.node(first).clone();
    d.nodes.push(node);
    let added = d.sibling_info(d.nodes.len() as NodeId - 1);
    assert_eq!(
        (added.index, added.count, added.index_of_type, added.count_of_type),
        (1, 1, 1, 1)
    );
}
