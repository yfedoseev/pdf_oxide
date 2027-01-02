use super::*;
use crate::html_css::css::matcher::Element;
use crate::html_css::css::parser::parse_stylesheet;

// Minimal mock DOM — same shape as matcher tests, kept local
// because we don't want to expose matcher::tests as a sibling
// module.

struct MockNode {
    tag: String,
    id: Option<String>,
    classes: Vec<String>,
    parent: Option<usize>,
    children: Vec<usize>,
}

struct MockDom {
    nodes: Vec<MockNode>,
}

impl MockDom {
    fn add(
        &mut self,
        parent: Option<usize>,
        tag: &str,
        id: Option<&str>,
        classes: &[&str],
    ) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(MockNode {
            tag: tag.into(),
            id: id.map(String::from),
            classes: classes.iter().map(|s| s.to_string()).collect(),
            parent,
            children: Vec::new(),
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
        &self.dom.nodes[self.idx].tag
    }
    fn id(&self) -> Option<&str> {
        self.dom.nodes[self.idx].id.as_deref()
    }
    fn has_class(&self, c: &str) -> bool {
        self.dom.nodes[self.idx].classes.iter().any(|x| x == c)
    }
    fn attribute(&self, _: &str) -> Option<&str> {
        None
    }
    fn has_attribute(&self, _: &str) -> bool {
        false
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
        (pos > 0).then(|| MockEl {
            dom: self.dom,
            idx: kids[pos - 1],
        })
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
    }
    fn first_element_child(&self) -> Option<Self> {
        self.dom.nodes[self.idx].children.first().map(|&k| MockEl {
            dom: self.dom,
            idx: k,
        })
    }
}

fn build_dom() -> (MockDom, Vec<usize>) {
    let mut d = MockDom { nodes: Vec::new() };
    let html = d.add(None, "html", None, &[]);
    let body = d.add(Some(html), "body", None, &[]);
    let div = d.add(Some(body), "div", Some("main"), &["container"]);
    let p = d.add(Some(div), "p", None, &["lead"]);
    (d, vec![html, body, div, p])
}

#[test]
fn single_rule_applies() {
    let css = "p { color: red; }";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let styles = cascade(&ss, p, None);
    let color = styles.get("color").expect("color must be set");
    assert_eq!(first_ident(&color.value), Some("red"));
}

#[test]
fn higher_specificity_wins() {
    let css = "
            p { color: red; }
            .lead { color: green; }
            #main p { color: blue; }
        ";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let styles = cascade(&ss, p, None);
    // #main p has specificity (1, 0, 1); .lead is (0, 1, 0); p is (0, 0, 1).
    // The id-bearing rule wins.
    let color = styles.get("color").expect("color set");
    assert_eq!(first_ident(&color.value), Some("blue"));
}

#[test]
fn later_source_order_wins_ties() {
    let css = "
            p { color: red; }
            p { color: green; }
        ";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let styles = cascade(&ss, p, None);
    let color = styles.get("color").unwrap();
    assert_eq!(first_ident(&color.value), Some("green"));
}

#[test]
fn important_beats_normal() {
    let css = "
            #main p { color: blue !important; }
            .lead { color: green; }
            p { color: red; }
        ";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let styles = cascade(&ss, p, None);
    let color = styles.get("color").unwrap();
    assert!(color.important);
    assert_eq!(first_ident(&color.value), Some("blue"));
}

#[test]
fn inherits_color_from_parent() {
    let css = "div { color: green; }";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let div = MockEl {
        dom: &d,
        idx: ix[2],
    };
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };

    let div_styles = cascade(&ss, div, None);
    assert_eq!(first_ident(&div_styles.get("color").unwrap().value), Some("green"));

    let p_styles = cascade(&ss, p, Some(&div_styles));
    let color = p_styles.get("color").expect("color must be inherited");
    assert!(color.inherited);
    assert_eq!(first_ident(&color.value), Some("green"));
}

#[test]
fn does_not_inherit_non_inherited_property() {
    let css = "div { background-color: yellow; }";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let div = MockEl {
        dom: &d,
        idx: ix[2],
    };
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };

    let div_styles = cascade(&ss, div, None);
    assert!(div_styles.get("background-color").is_some());

    let p_styles = cascade(&ss, p, Some(&div_styles));
    // background-color is not inheritable.
    assert!(p_styles.get("background-color").is_none());
}

#[test]
fn inline_declarations_override_rules() {
    let css = "p { color: red; }";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let mut styles = cascade(&ss, p, None);
    let inline = crate::html_css::css::parser::parse_declaration_list("color: blue").unwrap();
    apply_inline_declarations(&mut styles, &inline);
    assert_eq!(first_ident(&styles.get("color").unwrap().value), Some("blue"));
}

#[test]
fn important_rule_beats_normal_inline() {
    let css = "p { color: red !important; }";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let mut styles = cascade(&ss, p, None);
    let inline = crate::html_css::css::parser::parse_declaration_list("color: blue").unwrap();
    apply_inline_declarations(&mut styles, &inline);
    // !important rule still wins.
    assert_eq!(first_ident(&styles.get("color").unwrap().value), Some("red"));
}

#[test]
fn unmatching_selectors_skipped() {
    let css = "
            .nope { color: red; }
            p { color: green; }
        ";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let styles = cascade(&ss, p, None);
    assert_eq!(first_ident(&styles.get("color").unwrap().value), Some("green"));
}

#[test]
fn pseudo_before_literal_string_resolves() {
    let css = r#"p::before { content: "§ "; }"#;
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let got = pseudo_content_for(ss, p, PseudoKind::Before);
    assert_eq!(got.as_deref(), Some("§ "));
}

#[test]
fn pseudo_after_only_matches_after_selector() {
    let css = r#"
            p::before { content: "X"; }
            p::after  { content: "Y"; }
        "#;
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let before = pseudo_content_for(ss, p, PseudoKind::Before);
    let after = pseudo_content_for(ss, p, PseudoKind::After);
    assert_eq!(before.as_deref(), Some("X"));
    assert_eq!(after.as_deref(), Some("Y"));
}

#[test]
fn pseudo_content_none_returns_none() {
    let css = "p::before { content: none; }";
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    assert!(pseudo_content_for(ss, p, PseudoKind::Before).is_none());
}

#[test]
fn pseudo_content_unmatched_element_returns_none() {
    let css = r#"div::before { content: "D"; }"#;
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    assert!(pseudo_content_for(ss, p, PseudoKind::Before).is_none());
}

#[test]
fn many_properties() {
    let css = "p { color: red; font-size: 14px; margin: 0; }";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    let styles = cascade(&ss, p, None);
    assert_eq!(styles.len(), 3);
    assert!(styles.get("color").is_some());
    assert!(styles.get("font-size").is_some());
    assert!(styles.get("margin").is_some());
}

/// The conversion's cascade gives what the full one does for each property it reads, and
/// nothing else, whatever order, importance and repeats the rules have.
#[test]
fn test_the_cascade_for_conversion_is_the_full_one_cut_down() {
    let css = "
            p { color: red; --mine: 1; margin: 1px !important; margin: 2px; cursor: help; }
            .lead { color: green; color: blue; unknown: 3; margin: 3px; width: 1px !important; }
            p { width: 2px !important; width: 3px; color: black; }
            #main p { padding: 4px; padding: 5px; other: 6; }
            body { font-size: 9px; quotes: none; text-shadow: none; }
        ";
    let ss = parse_stylesheet(css).unwrap();
    let (d, ix) = build_dom();
    let element = |at: usize| MockEl {
        dom: &d,
        idx: ix[at],
    };
    let listed = |styles: &ComputedStyles<'_>, all: bool| {
        let mut listed: Vec<String> = styles
            .iter()
            .filter(|(name, _)| all || is_read_by_conversion(name))
            .map(|(name, value)| format!("{name}: {value:?}"))
            .collect();
        listed.sort();
        listed
    };
    let (mut full, mut cut): (Option<ComputedStyles<'_>>, Option<ComputedStyles<'_>>) =
        (None, None);
    for at in 0..ix.len() {
        full = Some(cascade(&ss, element(at), full.as_ref()));
        cut = Some(cascade_for_conversion(&ss, element(at), cut.as_ref()));
        let (full, cut) = (full.as_ref().unwrap(), cut.as_ref().unwrap());
        assert_eq!(listed(cut, true), listed(full, false));
    }
}

#[test]
fn test_the_properties_the_conversion_reads_are_sorted() {
    assert!(READ_BY_CONVERSION.is_sorted());
}

/// Declarations of properties nobody reads, and repeats of one that is read, cost nothing
/// for each element they match.
#[test]
fn test_an_element_does_not_pay_for_declarations_that_do_not_count() {
    let mut css = String::from("p { ");
    for i in 0..1_000 {
        css += &format!("x{i}: 1; color: red; ");
    }
    css += "} p::before { content: 'a'; ";
    css += &"content: 'b'; ".repeat(1_000);
    css += "}";
    let ss = parse_stylesheet(&css).unwrap();
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    crate::work::reset();
    for _ in 0..10 {
        assert_eq!(cascade_for_conversion(&ss, p, None).len(), 1);
    }
    assert_eq!(crate::work::count(crate::work::Work::CascadeDeclarations), 10);
    assert_eq!(pseudo_content_for(&ss, p, PseudoKind::Before), Some("b".to_string()));
}

/// The names of properties are read in any case for generated content, and the last of two
/// spellings of one property wins (CSS Syntax 3 §9).
#[test]
fn test_generated_content_reads_property_names_in_any_case() {
    let (d, ix) = build_dom();
    let p = MockEl {
        dom: &d,
        idx: ix[3],
    };
    for (css, expected) in [
        ("p::before { CONTENT: 'a' }", "a"),
        ("p::before { content: 'a'; Content: 'b' }", "b"),
        ("p::before { Content: 'a' !important; content: 'b' }", "a"),
    ] {
        let ss = parse_stylesheet(css).unwrap();
        assert_eq!(pseudo_content_for(&ss, p, PseudoKind::Before), Some(expected.to_string()));
    }
}
