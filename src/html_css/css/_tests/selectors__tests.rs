use super::*;
use crate::html_css::css::parser::{parse_stylesheet, Rule};

fn parse_first(rule_src: &str) -> SelectorList {
    let ss = parse_stylesheet(rule_src).unwrap();
    let r = match &ss.rules[0] {
        Rule::Qualified(q) => q,
        _ => panic!("expected qualified rule"),
    };
    parse_selector_list(&r.prelude).expect("selector parse")
}

fn first_complex(rule_src: &str) -> ComplexSelector {
    parse_first(rule_src).selectors.into_iter().next().unwrap()
}

#[test]
fn type_selector() {
    let cs = first_complex("body {}");
    assert_eq!(cs.compounds.len(), 1);
    assert_eq!(cs.compounds[0].element, Some(ElementSelector::Type("body".into())));
    assert_eq!(cs.specificity, Specificity::new(0, 0, 1));
}

#[test]
fn universal_selector() {
    let cs = first_complex("* {}");
    assert_eq!(cs.compounds[0].element, Some(ElementSelector::Universal));
    assert_eq!(cs.specificity, Specificity::new(0, 0, 0));
}

#[test]
fn class_selector_specificity() {
    let cs = first_complex(".foo {}");
    assert!(matches!(
        cs.compounds[0].subclasses[0],
        SubclassSelector::Class(ref s) if s == "foo"
    ));
    assert_eq!(cs.specificity, Specificity::new(0, 1, 0));
}

#[test]
fn id_selector_specificity() {
    let cs = first_complex("#bar {}");
    assert!(matches!(
        cs.compounds[0].subclasses[0],
        SubclassSelector::Id(ref s) if s == "bar"
    ));
    assert_eq!(cs.specificity, Specificity::new(1, 0, 0));
}

#[test]
fn compound_selector_div_dot_foo() {
    let cs = first_complex("div.foo {}");
    assert_eq!(cs.compounds.len(), 1);
    assert_eq!(cs.compounds[0].element, Some(ElementSelector::Type("div".into())));
    assert_eq!(cs.compounds[0].subclasses.len(), 1);
    assert_eq!(cs.specificity, Specificity::new(0, 1, 1));
}

#[test]
fn descendant_combinator() {
    let cs = first_complex("ul li {}");
    assert_eq!(cs.compounds.len(), 2);
    assert_eq!(cs.combinators, vec![Combinator::Descendant]);
    // Stored right-to-left: compounds[0] is li (rightmost).
    assert_eq!(cs.compounds[0].element, Some(ElementSelector::Type("li".into())));
    assert_eq!(cs.compounds[1].element, Some(ElementSelector::Type("ul".into())));
}

#[test]
fn child_combinator() {
    let cs = first_complex("nav > a {}");
    assert_eq!(cs.combinators, vec![Combinator::Child]);
}

#[test]
fn next_sibling_combinator() {
    let cs = first_complex("h1 + p {}");
    assert_eq!(cs.combinators, vec![Combinator::NextSibling]);
}

#[test]
fn subsequent_sibling_combinator() {
    let cs = first_complex("h1 ~ p {}");
    assert_eq!(cs.combinators, vec![Combinator::SubsequentSibling]);
}

#[test]
fn comma_separated_list() {
    let list = parse_first("h1, h2, h3 {}");
    assert_eq!(list.selectors.len(), 3);
}

#[test]
fn attribute_presence() {
    let cs = first_complex("[disabled] {}");
    let attr = match &cs.compounds[0].subclasses[0] {
        SubclassSelector::Attribute(a) => a,
        _ => panic!(),
    };
    assert_eq!(attr.name, "disabled");
    assert!(attr.op.is_none());
}

#[test]
fn attribute_equals() {
    let cs = first_complex(r#"[href="https://x"] {}"#);
    let attr = match &cs.compounds[0].subclasses[0] {
        SubclassSelector::Attribute(a) => a,
        _ => panic!(),
    };
    assert_eq!(attr.op, Some(AttributeOp::Equals));
    assert_eq!(attr.value.as_deref(), Some("https://x"));
}

#[test]
fn attribute_dash_match() {
    let cs = first_complex(r#"[lang|="en"] {}"#);
    let attr = match &cs.compounds[0].subclasses[0] {
        SubclassSelector::Attribute(a) => a,
        _ => panic!(),
    };
    assert_eq!(attr.op, Some(AttributeOp::DashMatch));
}

#[test]
fn attribute_with_case_flag() {
    let cs = first_complex(r#"[type="email" i] {}"#);
    let attr = match &cs.compounds[0].subclasses[0] {
        SubclassSelector::Attribute(a) => a,
        _ => panic!(),
    };
    assert_eq!(attr.case, AttributeCase::Insensitive);
}

#[test]
fn pseudo_class_first_child() {
    let cs = first_complex(":first-child {}");
    match &cs.compounds[0].subclasses[0] {
        SubclassSelector::PseudoClass(PseudoClass::FirstChild) => {},
        other => panic!("expected first-child, got {other:?}"),
    }
    // :first-child is class-tier specificity (0,1,0).
    assert_eq!(cs.specificity, Specificity::new(0, 1, 0));
}

#[test]
fn pseudo_class_nth_child() {
    let cs = first_complex(":nth-child(2n+1) {}");
    match &cs.compounds[0].subclasses[0] {
        SubclassSelector::PseudoClass(PseudoClass::NthChild(AnPlusB { a: 2, b: 1 })) => {},
        other => panic!("got {other:?}"),
    }
}

#[test]
fn pseudo_class_nth_keywords() {
    let odd = first_complex(":nth-child(odd) {}");
    match &odd.compounds[0].subclasses[0] {
        SubclassSelector::PseudoClass(PseudoClass::NthChild(AnPlusB { a: 2, b: 1 })) => {},
        other => panic!("got {other:?}"),
    }
    let even = first_complex(":nth-child(even) {}");
    match &even.compounds[0].subclasses[0] {
        SubclassSelector::PseudoClass(PseudoClass::NthChild(AnPlusB { a: 2, b: 0 })) => {},
        other => panic!("got {other:?}"),
    }
}

#[test]
fn pseudo_element_before() {
    let cs = first_complex("p::before {}");
    match &cs.compounds[0].subclasses[0] {
        SubclassSelector::PseudoElement(PseudoElement::Before) => {},
        other => panic!("got {other:?}"),
    }
    // p (1 type) + ::before (1 pseudo-element, type-tier) = (0,0,2)
    assert_eq!(cs.specificity, Specificity::new(0, 0, 2));
}

#[test]
fn pseudo_class_is_takes_max_inner_specificity() {
    let cs = first_complex(":is(#a, .b, span) {}");
    // Highest is #a → (1, 0, 0).
    assert_eq!(cs.specificity, Specificity::new(1, 0, 0));
}

#[test]
fn pseudo_class_where_contributes_zero() {
    let cs = first_complex(":where(#a, .b) {}");
    assert_eq!(cs.specificity, Specificity::new(0, 0, 0));
}

#[test]
fn pseudo_class_not() {
    let cs = first_complex("p:not(.lead) {}");
    // p type (1) + :not(.lead) → max(class) = 1.
    assert_eq!(cs.specificity, Specificity::new(0, 1, 1));
}

#[test]
fn pseudo_class_has_basic() {
    let cs = first_complex("article:has(h1) {}");
    // article + has(h1) → (0, 0, 2)
    assert_eq!(cs.specificity, Specificity::new(0, 0, 2));
}

#[test]
fn ua_state_pseudo_classes_parse() {
    // These resolve to UaState; matcher will never match.
    for s in [":hover {}", ":focus {}", ":visited {}", ":checked {}"] {
        let cs = first_complex(s);
        match &cs.compounds[0].subclasses[0] {
            SubclassSelector::PseudoClass(PseudoClass::UaState(_)) => {},
            other => panic!("got {other:?}"),
        }
    }
}

#[test]
fn long_chain_specificity() {
    // body div#x.a.b > p:first-of-type
    // ids: 1, classes: 2 + 1 = 3, types: 1 + 1 + 1 = 3
    let cs = first_complex("body div#x.a.b > p:first-of-type {}");
    assert_eq!(cs.specificity, Specificity::new(1, 3, 3));
}

#[test]
fn empty_selector_errors() {
    let res = parse_selector_list(&[]);
    assert!(matches!(res, Err(SelectorParseError::Empty)));
}

/// `:has()` is not valid within `:has()`, however it is wrapped; beside another it is.
#[test]
fn test_a_has_within_a_has_is_refused() {
    let selectors = |css: &str| match &parse_stylesheet(css).unwrap().rules[0] {
        Rule::Qualified(rule) => parse_selector_list(&rule.prelude).map(|l| l.selectors.len()),
        _ => unreachable!(),
    };
    for css in [
        ":has(:has(q)) {}",
        "div:has(p :has(q)) {}",
        ":has(:not(:is(p:has(q)))) {}",
        ":has(a, b :where(:has(q)) c) {}",
    ] {
        let refused = selectors(css).unwrap_err().to_string();
        assert_eq!(refused, SelectorParseError::Other(":has() nested inside :has()").to_string());
    }
    for css in [
        ":has(q):has(p) {}",
        ":is(:has(q)) :has(p) {}",
        ":not(:has(:is(p, q))) {}",
    ] {
        assert_eq!(selectors(css).unwrap(), 1, "{css}");
    }
}
