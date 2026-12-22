use super::*;
use crate::html_css::css::parser::parse_stylesheet;
use crate::html_css::css::parser::Rule;
use crate::html_css::css::selectors::parse_selector_list;

/// One node in the mock DOM.
struct MockNode {
    tag: String,
    id: Option<String>,
    classes: Vec<String>,
    attrs: Vec<(String, String)>,
    parent: Option<usize>,
    children: Vec<usize>,
    text_content_nonempty: bool,
}

struct MockDom {
    nodes: Vec<MockNode>,
    /// Elements the matcher looked at: one `local_name` call each.
    visits: std::cell::Cell<usize>,
}

impl MockDom {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            visits: std::cell::Cell::new(0),
        }
    }
    fn add(
        &mut self,
        parent: Option<usize>,
        tag: &str,
        id: Option<&str>,
        classes: &[&str],
        attrs: &[(&str, &str)],
    ) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(MockNode {
            tag: tag.to_ascii_lowercase(),
            id: id.map(|s| s.to_string()),
            classes: classes.iter().map(|s| s.to_string()).collect(),
            attrs: attrs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            parent,
            children: Vec::new(),
            text_content_nonempty: false,
        });
        if let Some(p) = parent {
            self.nodes[p].children.push(idx);
        }
        idx
    }
}

#[derive(Clone, Copy)]
struct MockEl<'a> {
    dom: &'a MockDom,
    idx: usize,
}

impl<'a> Element for MockEl<'a> {
    fn local_name(&self) -> &str {
        self.dom.visits.set(self.dom.visits.get() + 1);
        &self.dom.nodes[self.idx].tag
    }
    fn id(&self) -> Option<&str> {
        self.dom.nodes[self.idx].id.as_deref()
    }
    fn has_class(&self, c: &str) -> bool {
        self.dom.nodes[self.idx].classes.iter().any(|x| x == c)
    }
    fn attribute(&self, name: &str) -> Option<&str> {
        self.dom.nodes[self.idx]
            .attrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    fn has_attribute(&self, name: &str) -> bool {
        self.attribute(name).is_some()
    }
    fn parent(&self) -> Option<Self> {
        self.dom.nodes[self.idx].parent.map(|i| MockEl {
            dom: self.dom,
            idx: i,
        })
    }
    fn prev_element_sibling(&self) -> Option<Self> {
        let p = self.dom.nodes[self.idx].parent?;
        let kids = &self.dom.nodes[p].children;
        let pos = kids.iter().position(|&k| k == self.idx)?;
        if pos == 0 {
            None
        } else {
            Some(MockEl {
                dom: self.dom,
                idx: kids[pos - 1],
            })
        }
    }
    fn next_element_sibling(&self) -> Option<Self> {
        let p = self.dom.nodes[self.idx].parent?;
        let kids = &self.dom.nodes[p].children;
        let pos = kids.iter().position(|&k| k == self.idx)?;
        kids.get(pos + 1).map(|&k| MockEl {
            dom: self.dom,
            idx: k,
        })
    }
    fn is_empty(&self) -> bool {
        self.dom.nodes[self.idx].children.is_empty()
            && !self.dom.nodes[self.idx].text_content_nonempty
    }
    fn first_element_child(&self) -> Option<Self> {
        self.dom.nodes[self.idx].children.first().map(|&k| MockEl {
            dom: self.dom,
            idx: k,
        })
    }
}

fn parse_one_selector(src: &str) -> super::super::selectors::SelectorList {
    let ss = parse_stylesheet(src).unwrap();
    let r = match &ss.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    parse_selector_list(&r.prelude).unwrap()
}

fn matches(src: &str, dom: &MockDom, idx: usize) -> bool {
    let list = parse_one_selector(&format!("{src} {{}}"));
    match_selector_list(&list, MockEl { dom, idx })
}

/// Descendant combinators do not re-walk ancestors already tried. A
/// selector of `k` descendant steps against a chain of depth `d` that
/// cannot match visited every combination of ancestors, `O(d^k)`; a
/// failure that ran out of ancestors cannot be helped by trying a
/// higher one, so matching stays linear in the depth.
#[test]
fn test_descendant_combinators_match_in_linear_time() {
    let mut dom = MockDom::new();
    let mut parent = None;
    for _ in 0..24 {
        parent = Some(dom.add(parent, "div", None, &[], &[]));
    }
    let leaf = dom.add(parent, "p", None, &[], &[]);
    assert!(!matches("span div div div div div div p", &dom, leaf));
    assert!(dom.visits.get() < 1_000, "{} element visits", dom.visits.get());
}

fn build_basic_dom() -> (MockDom, Vec<usize>) {
    let mut d = MockDom::new();
    // <html><body><div id="main" class="container">
    //                <p class="lead">first</p>
    //                <p>second</p>
    //                <span data-x="42" lang="en-US">third</span>
    //              </div></body></html>
    let html = d.add(None, "html", None, &[], &[]);
    let body = d.add(Some(html), "body", None, &[], &[]);
    let div = d.add(Some(body), "div", Some("main"), &["container"], &[]);
    let p1 = d.add(Some(div), "p", None, &["lead"], &[]);
    let p2 = d.add(Some(div), "p", None, &[], &[]);
    let span = d.add(Some(div), "span", None, &[], &[("data-x", "42"), ("lang", "en-US")]);
    (d, vec![html, body, div, p1, p2, span])
}

#[test]
fn match_type() {
    let (d, ix) = build_basic_dom();
    assert!(matches("p", &d, ix[3]));
    assert!(matches("p", &d, ix[4]));
    assert!(!matches("p", &d, ix[5]));
}

#[test]
fn match_universal() {
    let (d, ix) = build_basic_dom();
    for &i in &ix {
        assert!(matches("*", &d, i));
    }
}

#[test]
fn match_class() {
    let (d, ix) = build_basic_dom();
    assert!(matches(".lead", &d, ix[3]));
    assert!(!matches(".lead", &d, ix[4]));
    assert!(matches(".container", &d, ix[2]));
}

#[test]
fn match_id() {
    let (d, ix) = build_basic_dom();
    assert!(matches("#main", &d, ix[2]));
    assert!(!matches("#main", &d, ix[3]));
}

#[test]
fn match_compound() {
    let (d, ix) = build_basic_dom();
    assert!(matches("div.container", &d, ix[2]));
    assert!(matches("div#main.container", &d, ix[2]));
    assert!(!matches("p.container", &d, ix[3]));
}

#[test]
fn match_descendant_combinator() {
    let (d, ix) = build_basic_dom();
    // body p — both p's are descendants of body.
    assert!(matches("body p", &d, ix[3]));
    assert!(matches("body p", &d, ix[4]));
    // body span — span is a descendant of body too.
    assert!(matches("body span", &d, ix[5]));
    // div.container > p — only direct children.
    assert!(matches("div.container > p", &d, ix[3]));
    assert!(matches("div.container > p", &d, ix[4]));
}

#[test]
fn match_child_combinator_negative() {
    let (d, ix) = build_basic_dom();
    // body > p — p is grandchild of body, not child.
    assert!(!matches("body > p", &d, ix[3]));
}

#[test]
fn match_next_sibling_combinator() {
    let (d, ix) = build_basic_dom();
    // p.lead + p — p2 directly follows p.lead.
    assert!(matches(".lead + p", &d, ix[4]));
    // .lead + span — span is two siblings later.
    assert!(!matches(".lead + span", &d, ix[5]));
}

#[test]
fn match_subsequent_sibling_combinator() {
    let (d, ix) = build_basic_dom();
    // .lead ~ span — span is a later sibling.
    assert!(matches(".lead ~ span", &d, ix[5]));
    assert!(matches(".lead ~ p", &d, ix[4]));
}

#[test]
fn match_attribute_presence() {
    let (d, ix) = build_basic_dom();
    assert!(matches("[data-x]", &d, ix[5]));
    assert!(!matches("[data-x]", &d, ix[3]));
}

#[test]
fn match_attribute_equals() {
    let (d, ix) = build_basic_dom();
    assert!(matches(r#"[data-x="42"]"#, &d, ix[5]));
    assert!(!matches(r#"[data-x="99"]"#, &d, ix[5]));
}

#[test]
fn match_attribute_dash_match() {
    let (d, ix) = build_basic_dom();
    // lang|=en matches "en-US".
    assert!(matches(r#"[lang|="en"]"#, &d, ix[5]));
}

#[test]
fn match_attribute_prefix_suffix_substring() {
    let (d, ix) = build_basic_dom();
    assert!(matches(r#"[lang^="en"]"#, &d, ix[5]));
    assert!(matches(r#"[lang$="US"]"#, &d, ix[5]));
    assert!(matches(r#"[lang*="-"]"#, &d, ix[5]));
}

#[test]
fn match_first_child_last_child_only_child() {
    let (d, ix) = build_basic_dom();
    // p.lead is :first-child of div.
    assert!(matches(":first-child", &d, ix[3]));
    // span is :last-child of div.
    assert!(matches(":last-child", &d, ix[5]));
    // div is :only-child of body.
    assert!(matches(":only-child", &d, ix[2]));
}

#[test]
fn match_first_of_type() {
    let (d, ix) = build_basic_dom();
    assert!(matches("p:first-of-type", &d, ix[3]));
    assert!(!matches("p:first-of-type", &d, ix[4]));
    assert!(matches("span:first-of-type", &d, ix[5])); // sole span
}

#[test]
fn match_nth_child() {
    let (d, ix) = build_basic_dom();
    // div has children at positions 1=p.lead, 2=p, 3=span.
    assert!(matches(":nth-child(1)", &d, ix[3]));
    assert!(matches(":nth-child(2)", &d, ix[4]));
    assert!(matches(":nth-child(3)", &d, ix[5]));
    assert!(matches(":nth-child(odd)", &d, ix[3]));
    assert!(!matches(":nth-child(odd)", &d, ix[4]));
    assert!(matches(":nth-child(odd)", &d, ix[5]));
}

#[test]
fn match_is_takes_max_specificity_but_or_semantics() {
    let (d, ix) = build_basic_dom();
    assert!(matches(":is(p, span)", &d, ix[3]));
    assert!(matches(":is(p, span)", &d, ix[5]));
    assert!(!matches(":is(p, span)", &d, ix[2]));
}

#[test]
fn match_not() {
    let (d, ix) = build_basic_dom();
    assert!(matches("p:not(.lead)", &d, ix[4]));
    assert!(!matches("p:not(.lead)", &d, ix[3]));
}

#[test]
fn match_has_descendant() {
    let (d, ix) = build_basic_dom();
    // div has a span descendant.
    assert!(matches("div:has(span)", &d, ix[2]));
    // body has a span descendant too.
    assert!(matches("body:has(span)", &d, ix[1]));
    // p does not have any descendants.
    assert!(!matches("p:has(span)", &d, ix[3]));
}

#[test]
fn match_root() {
    let (d, ix) = build_basic_dom();
    assert!(matches(":root", &d, ix[0]));
    assert!(!matches(":root", &d, ix[1]));
}

#[test]
fn ua_state_pseudos_never_match() {
    let (d, ix) = build_basic_dom();
    for s in [":hover", ":focus", ":visited", ":checked"] {
        assert!(!matches(s, &d, ix[3]), "{s} matched in PDF context");
    }
}

#[test]
fn long_descendant_chain_matches() {
    let (d, ix) = build_basic_dom();
    // html body div p
    assert!(matches("html body div p", &d, ix[4]));
}

#[test]
fn match_empty() {
    let (d, ix) = build_basic_dom();
    // p1, p2, span have no children → :empty.
    assert!(matches(":empty", &d, ix[3]));
    // div has children → not empty.
    assert!(!matches(":empty", &d, ix[2]));
}
