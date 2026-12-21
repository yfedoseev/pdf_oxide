use super::*;

/// A rule's selectors are parsed once, not once per element styled:
/// the cascade re-parsed every rule's prelude for every element.
#[test]
fn test_a_rule_parses_its_selectors_once() {
    let sheet = parse_stylesheet("div p, .x > span { color: red }").unwrap();
    let Rule::Qualified(rule) = &sheet.rules[0] else {
        panic!("a qualified rule");
    };
    let first = rule.selectors().expect("valid selectors");
    let second = rule.selectors().expect("valid selectors");
    assert!(std::ptr::eq(first, second));
    assert_eq!(first.selectors.len(), 2);
}

fn unwrap_ident(cv: &ComponentValue<'_>) -> String {
    match cv {
        ComponentValue::Token(Token::Ident(s)) => s.to_string(),
        other => panic!("expected ident, got {other:?}"),
    }
}

/// A closer that does not match its block is an ordinary token inside
/// it, so `(]` repeated nests as deep as `(` repeated.
#[test]
fn test_mismatched_closers_do_not_hide_nesting() {
    let css = format!("a {{ b: {} }}", "(]".repeat(MAX_CSS_NESTING + 1));
    assert!(parse_stylesheet(&css).is_err());
    let shallow = format!("a {{ b: {} }}", "(]".repeat(MAX_CSS_NESTING - 2));
    assert!(parse_stylesheet(&shallow).is_ok());
}

#[test]
fn empty_stylesheet() {
    let s = parse_stylesheet("").unwrap();
    assert!(s.rules.is_empty());
}

#[test]
fn single_rule_one_declaration() {
    let s = parse_stylesheet("body { color: red; }").unwrap();
    assert_eq!(s.rules.len(), 1);
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => panic!("expected qualified rule"),
    };
    // Prelude has [body]
    let body = r
        .prelude
        .iter()
        .find(|cv| !matches!(cv, ComponentValue::Token(Token::Whitespace)))
        .expect("prelude must have body ident");
    assert_eq!(unwrap_ident(body), "body");
    // One declaration: color: red;
    assert_eq!(r.declarations.len(), 1);
    let d = &r.declarations[0];
    assert_eq!(d.name, "color");
    assert!(!d.important);
    assert!(matches!(
        d.value.first(),
        Some(ComponentValue::Token(Token::Ident(s))) if s == "red"
    ));
}

#[test]
fn multiple_declarations() {
    let s = parse_stylesheet("p { color: red; font-size: 12px; margin: 0 }").unwrap();
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    assert_eq!(r.declarations.len(), 3);
    let names: Vec<&str> = r.declarations.iter().map(|d| d.name.as_ref()).collect();
    assert_eq!(names, vec!["color", "font-size", "margin"]);
}

#[test]
fn important_flag() {
    let s = parse_stylesheet("a { color: blue !important; }").unwrap();
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    let d = &r.declarations[0];
    assert!(d.important);
    // Value should NOT include the !important tokens.
    let has_important = d.value.iter().any(|cv| {
        matches!(cv, ComponentValue::Token(Token::Ident(s)) if s.eq_ignore_ascii_case("important"))
    });
    assert!(!has_important);
}

#[test]
fn invalid_declaration_is_skipped() {
    let s = parse_stylesheet("p { invalid bare tokens; color: red; }").unwrap();
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    // The invalid declaration is dropped, color: red survives.
    assert_eq!(r.declarations.len(), 1);
    assert_eq!(r.declarations[0].name, "color");
}

#[test]
fn test_dropped_css_is_reported_as_warnings() {
    use crate::extractors::warnings::drain_global_warnings;
    let _ = drain_global_warnings();
    let s = parse_stylesheet("p { invalid bare tokens; @media print { a { b: c } } color: red; }")
        .unwrap();
    // Selectors are parsed on first use; ask for them.
    if let Rule::Qualified(q) = &s.rules[0] {
        let _ = q.selectors();
    }
    let bad = parse_stylesheet("!! { color: red }").unwrap();
    if let Rule::Qualified(q) = &bad.rules[0] {
        assert!(q.selectors().is_none());
    }
    let messages: Vec<String> = drain_global_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect();
    let said = |needle: &str| messages.iter().any(|m| m.contains(needle));
    assert!(said("\"invalid\" has no ':'"), "{messages:?}");
    assert!(said("@media rule inside a declaration block"), "{messages:?}");
    assert!(said("CSS dropped: rule at line"), "{messages:?}");
}

#[test]
fn function_in_value_preserved_as_component_value() {
    let s = parse_stylesheet("div { color: rgba(255, 0, 0, 0.5); }").unwrap();
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    let d = &r.declarations[0];
    let func = d.value.iter().find_map(|cv| match cv {
        ComponentValue::Function { name, body } => Some((name, body)),
        _ => None,
    });
    let (name, body) = func.expect("rgba must be a Function component value");
    assert_eq!(name, "rgba");
    // Should have at least 4 number/ident-ish tokens inside.
    let non_ws = body
        .iter()
        .filter(|cv| !matches!(cv, ComponentValue::Token(Token::Whitespace)))
        .count();
    assert!(non_ws >= 4);
}

#[test]
fn at_rule_with_block() {
    let s = parse_stylesheet("@media print { body { color: black; } }").unwrap();
    assert_eq!(s.rules.len(), 1);
    let at = match &s.rules[0] {
        Rule::AtRule(a) => a,
        _ => panic!("expected at-rule"),
    };
    assert_eq!(at.name, "media");
    assert!(at.block.is_some());
}

#[test]
fn at_rule_without_block_terminated_by_semicolon() {
    let s = parse_stylesheet("@charset \"UTF-8\";").unwrap();
    let at = match &s.rules[0] {
        Rule::AtRule(a) => a,
        _ => panic!("expected at-rule"),
    };
    assert_eq!(at.name, "charset");
    assert!(at.block.is_none());
}

#[test]
fn nested_blocks_preserved() {
    // Square brackets in selector preludes (attribute selector).
    let s = parse_stylesheet(r#"a[href^="https://"] { color: green; }"#).unwrap();
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    let has_square = r
        .prelude
        .iter()
        .any(|cv| matches!(cv, ComponentValue::Square(_)));
    assert!(has_square, "attribute selector [href^=...] must preserve");
}

#[test]
fn unbalanced_brackets_recover_at_eof() {
    let s = parse_stylesheet("body { color: red").unwrap();
    // We at least produced a rule without panicking.
    assert!(!s.rules.is_empty());
}

#[test]
fn parse_inline_style_attribute() {
    let decls = parse_declaration_list("color: red; font-size: 14px").unwrap();
    assert_eq!(decls.len(), 2);
    assert_eq!(decls[0].name, "color");
    assert_eq!(decls[1].name, "font-size");
}

#[test]
fn comments_disappear() {
    let s = parse_stylesheet("/* hi */ body /* mid */ { /* in */ color: red /* tail */ }").unwrap();
    assert_eq!(s.rules.len(), 1);
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    assert_eq!(r.declarations.len(), 1);
}

#[test]
fn calc_in_value() {
    let s = parse_stylesheet("div { width: calc(100% - 20px); }").unwrap();
    let r = match &s.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    let calc_fn = r.declarations[0].value.iter().find_map(|cv| match cv {
        ComponentValue::Function { name, body } if name == "calc" => Some(body),
        _ => None,
    });
    assert!(calc_fn.is_some());
}

#[test]
fn at_page_with_descriptors() {
    let s = parse_stylesheet("@page { size: A4; margin: 20mm; }").unwrap();
    let at = match &s.rules[0] {
        Rule::AtRule(a) => a,
        _ => unreachable!(),
    };
    assert_eq!(at.name, "page");
    assert!(at.block.is_some());
}
