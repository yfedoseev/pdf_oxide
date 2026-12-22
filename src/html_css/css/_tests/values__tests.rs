/// An invalid value of a known property is reported once, however often
/// it is parsed; an unknown property is not reported here.
#[test]
fn test_an_invalid_value_is_reported_once() {
    use crate::extractors::warnings::drain_global_warnings;
    let _ = drain_global_warnings();
    let sheet =
        crate::html_css::css::parser::parse_stylesheet("p { color: notacolour; frobnicate: 3; }")
            .unwrap();
    let crate::html_css::css::parser::Rule::Qualified(rule) = &sheet.rules[0] else {
        panic!("a rule");
    };
    for _ in 0..3 {
        for d in &rule.declarations {
            let _ = parse_property(&d.name, &d.value);
        }
    }
    let invalid: Vec<String> = drain_global_warnings()
        .into_iter()
        .map(|w| w.message)
        .filter(|m| m.contains("invalid value"))
        .collect();
    assert_eq!(invalid.len(), 1, "{invalid:?}");
    assert!(invalid[0].contains("color"), "{invalid:?}");
}

use super::*;
use crate::html_css::css::parser::{parse_stylesheet, Rule};

fn parse(css: &'static str, property: &'static str) -> Result<Value, ParseError> {
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let r = match &ss.rules[0] {
        Rule::Qualified(q) => q,
        _ => panic!(),
    };
    let d = r.declarations.iter().find(|d| d.name == property).unwrap();
    parse_property(property, &d.value)
}

#[test]
fn named_color_red() {
    let v = parse("p { color: red; }", "color").unwrap();
    assert_eq!(v, Value::Color(Color::rgb_u8(255, 0, 0)));
}

#[test]
fn hex_short_form() {
    let v = parse("p { color: #f00; }", "color").unwrap();
    assert_eq!(v, Value::Color(Color::rgb_u8(255, 0, 0)));
}

#[test]
fn hex_long_form() {
    let v = parse("p { color: #336699; }", "color").unwrap();
    assert_eq!(v, Value::Color(Color::rgb_u8(0x33, 0x66, 0x99)));
}

#[test]
fn hex_with_alpha() {
    let v = parse("p { color: #ff000080; }", "color").unwrap();
    if let Value::Color(c) = v {
        assert_eq!(c.r, 1.0);
        assert!((c.a - (0x80 as f32 / 255.0)).abs() < 1e-3);
    } else {
        panic!()
    }
}

#[test]
fn rgb_function_comma() {
    let v = parse("p { color: rgb(255, 128, 0); }", "color").unwrap();
    if let Value::Color(c) = v {
        assert_eq!(c.r, 1.0);
        assert!((c.g - 128.0 / 255.0).abs() < 1e-3);
    } else {
        panic!()
    }
}

#[test]
fn rgba_function_with_alpha() {
    let v = parse("p { color: rgba(255, 0, 0, 0.5); }", "color").unwrap();
    if let Value::Color(c) = v {
        assert!((c.a - 0.5).abs() < 1e-3);
    } else {
        panic!()
    }
}

#[test]
fn hsl_basic() {
    // hsl(0, 100%, 50%) = pure red.
    let v = parse("p { color: hsl(0, 100%, 50%); }", "color").unwrap();
    if let Value::Color(c) = v {
        assert!((c.r - 1.0).abs() < 1e-3);
        assert!(c.g.abs() < 1e-3);
        assert!(c.b.abs() < 1e-3);
    } else {
        panic!()
    }
}

#[test]
fn transparent_keyword() {
    let v = parse("p { color: transparent; }", "color").unwrap();
    assert_eq!(v, Value::Color(Color::TRANSPARENT));
}

#[test]
fn length_px() {
    let v = parse("p { width: 240px; }", "width").unwrap();
    assert_eq!(
        v,
        Value::Length(Length::Dim {
            value: 240.0,
            unit: Unit::Px
        })
    );
}

#[test]
fn length_percent() {
    let v = parse("p { width: 50%; }", "width").unwrap();
    assert_eq!(
        v,
        Value::Length(Length::Dim {
            value: 50.0,
            unit: Unit::Percent
        })
    );
}

#[test]
fn length_em() {
    let v = parse("p { font-size: 1.5em; }", "font-size").unwrap();
    assert_eq!(
        v,
        Value::Length(Length::Dim {
            value: 1.5,
            unit: Unit::Em
        })
    );
}

#[test]
fn length_zero() {
    // Bare 0 is a valid length per spec (no unit needed).
    let v = parse("p { margin-left: 0; }", "margin-left").unwrap();
    assert_eq!(
        v,
        Value::Length(Length::Dim {
            value: 0.0,
            unit: Unit::Px
        })
    );
}

#[test]
fn length_auto() {
    let v = parse("p { width: auto; }", "width").unwrap();
    assert_eq!(v, Value::Length(Length::Auto));
}

#[test]
fn length_calc_resolves() {
    let v = parse("p { width: calc(100% - 20px); }", "width").unwrap();
    if let Value::Length(l) = v {
        let ctx = CalcContext {
            parent_px: 600.0,
            ..Default::default()
        };
        let resolved = l.resolve(&ctx).unwrap();
        assert!((resolved - 580.0).abs() < 1e-3);
    } else {
        panic!()
    }
}

#[test]
fn margin_shorthand_one_value() {
    let v = parse("p { margin: 10px; }", "margin").unwrap();
    if let Value::List(items) = v {
        assert_eq!(items.len(), 1);
    } else {
        panic!()
    }
}

#[test]
fn margin_shorthand_four_values() {
    let v = parse("p { margin: 1px 2px 3px 4px; }", "margin").unwrap();
    if let Value::List(items) = v {
        assert_eq!(items.len(), 4);
    } else {
        panic!()
    }
}

#[test]
fn display_keyword() {
    let v = parse("p { display: flex; }", "display").unwrap();
    assert_eq!(v, Value::Keyword("flex".into()));
}

#[test]
fn display_unknown_errors() {
    let res = parse("p { display: bogus; }", "display");
    assert!(matches!(res, Err(ParseError::Malformed { .. })));
}

#[test]
fn font_weight_numeric() {
    let v = parse("p { font-weight: 700; }", "font-weight").unwrap();
    assert_eq!(v, Value::Number(700.0));
}

#[test]
fn font_weight_keyword() {
    let v = parse("p { font-weight: bold; }", "font-weight").unwrap();
    assert_eq!(v, Value::Number(700.0));
}

#[test]
fn font_family_list() {
    let v =
        parse(r#"p { font-family: "Helvetica Neue", Arial, sans-serif; }"#, "font-family").unwrap();
    if let Value::List(items) = v {
        assert_eq!(items.len(), 3);
        assert_eq!(items[0], Value::Str("Helvetica Neue".into()));
        assert_eq!(items[1], Value::Str("Arial".into()));
        assert_eq!(items[2], Value::Str("sans-serif".into()));
    } else {
        panic!()
    }
}

#[test]
fn font_family_unquoted_multiword() {
    let v = parse("p { font-family: Times New Roman, serif; }", "font-family").unwrap();
    if let Value::List(items) = v {
        assert_eq!(items[0], Value::Str("Times New Roman".into()));
    } else {
        panic!()
    }
}

#[test]
fn line_height_number() {
    let v = parse("p { line-height: 1.5; }", "line-height").unwrap();
    assert_eq!(v, Value::Number(1.5));
}

#[test]
fn line_height_normal() {
    let v = parse("p { line-height: normal; }", "line-height").unwrap();
    assert_eq!(v, Value::Keyword("normal".into()));
}

#[test]
fn unsupported_property_errors() {
    let res = parse("p { quark: 7; }", "quark");
    assert!(matches!(res, Err(ParseError::Unsupported(_))));
}
