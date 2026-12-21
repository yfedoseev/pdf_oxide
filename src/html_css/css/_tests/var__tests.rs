use super::*;
use crate::html_css::css::cascade::cascade;
use crate::html_css::css::matcher::Element;
use crate::html_css::css::parser::parse_stylesheet;

// ---- Tiny mock DOM (one element, no parents) -------------------

struct Node;

#[derive(Clone, Copy)]
struct E;
impl Element for E {
    fn local_name(&self) -> &str {
        "div"
    }
    fn id(&self) -> Option<&str> {
        None
    }
    fn has_class(&self, _: &str) -> bool {
        false
    }
    fn attribute(&self, _: &str) -> Option<&str> {
        None
    }
    fn has_attribute(&self, _: &str) -> bool {
        false
    }
    fn parent(&self) -> Option<Self> {
        None
    }
    fn prev_element_sibling(&self) -> Option<Self> {
        None
    }
    fn next_element_sibling(&self) -> Option<Self> {
        None
    }
    fn is_empty(&self) -> bool {
        true
    }
    fn first_element_child(&self) -> Option<Self> {
        None
    }
}

fn cascade_for(css: &'static str) -> ComputedStyles<'static> {
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    cascade(ss, E, None)
}

fn render_to_string(values: &[ComponentValue<'_>]) -> String {
    // Cheap printer for assertions — joins idents/numbers/dimensions
    // with single spaces.
    let mut out = String::new();
    for cv in values {
        match cv {
            ComponentValue::Token(Token::Ident(s)) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(s);
            },
            ComponentValue::Token(Token::Number(n)) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&format!("{}", n.value));
            },
            ComponentValue::Token(Token::Dimension { value, unit }) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&format!("{}{}", value.value, unit));
            },
            ComponentValue::Token(Token::Whitespace) => {},
            _ => {},
        }
    }
    out
}

#[test]
fn simple_substitution() {
    let styles = cascade_for("div { --c: red; color: var(--c); }");
    let color = styles.get("color").unwrap();
    let resolved = substitute(&color.value, &styles).unwrap();
    assert_eq!(render_to_string(&resolved), "red");
}

#[test]
fn fallback_when_undefined() {
    let styles = cascade_for("div { color: var(--missing, blue); }");
    let color = styles.get("color").unwrap();
    let resolved = substitute(&color.value, &styles).unwrap();
    assert_eq!(render_to_string(&resolved), "blue");
}

#[test]
fn undefined_without_fallback_errors() {
    let styles = cascade_for("div { color: var(--missing); }");
    let color = styles.get("color").unwrap();
    let res = substitute(&color.value, &styles);
    assert!(matches!(res, Err(VarError::Undefined(s)) if s == "--missing"));
}

#[test]
fn nested_var_substitution() {
    let styles = cascade_for("div { --base: 12px; --bigger: var(--base); width: var(--bigger); }");
    let width = styles.get("width").unwrap();
    let resolved = substitute(&width.value, &styles).unwrap();
    assert_eq!(render_to_string(&resolved), "12px");
}

#[test]
fn cycle_two_step_detected() {
    let styles = cascade_for("div { --a: var(--b); --b: var(--a); color: var(--a); }");
    let color = styles.get("color").unwrap();
    let res = substitute(&color.value, &styles);
    assert!(matches!(res, Err(VarError::Cycle(_))));
}

#[test]
fn cycle_self_reference_detected() {
    let styles = cascade_for("div { --x: var(--x); color: var(--x); }");
    let color = styles.get("color").unwrap();
    let res = substitute(&color.value, &styles);
    assert!(matches!(res, Err(VarError::Cycle(_))));
}

#[test]
fn fallback_can_use_var() {
    let styles = cascade_for("div { --known: green; color: var(--missing, var(--known)); }");
    let color = styles.get("color").unwrap();
    let resolved = substitute(&color.value, &styles).unwrap();
    assert_eq!(render_to_string(&resolved), "green");
}

#[test]
fn substitution_inside_function() {
    // The substitution must walk into nested function bodies too.
    let styles = cascade_for("div { --pad: 10px; width: calc(100% - var(--pad)); }");
    let width = styles.get("width").unwrap();
    let resolved = substitute(&width.value, &styles).unwrap();
    let s = format!("{:?}", resolved);
    // We expect the var() to be replaced by 10px somewhere
    // inside the calc() function body.
    assert!(s.contains("Dimension"));
    assert!(!s.contains("\"var\""));
}

#[test]
fn empty_fallback_substitutes_to_empty() {
    let styles = cascade_for("div { color: var(--missing,); }");
    let color = styles.get("color").unwrap();
    let resolved = substitute(&color.value, &styles).unwrap();
    // After substitution the value is empty.
    assert!(render_to_string(&resolved).is_empty());
}

#[test]
fn resolve_custom_properties_collects_all() {
    let styles = cascade_for("div { --a: red; --b: 12px; --c: var(--a); color: green; }");
    let resolved = resolve_custom_properties(&styles);
    assert!(resolved.contains_key("--a"));
    assert!(resolved.contains_key("--b"));
    assert!(resolved.contains_key("--c"));
    // Regular properties are not in the map.
    assert!(!resolved.contains_key("color"));
}
