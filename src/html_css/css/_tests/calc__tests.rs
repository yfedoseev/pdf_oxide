use super::*;
use crate::html_css::css::parser::{parse_stylesheet, Rule};

/// Helper: pull the body of `calc(...)` (or any function) out of
/// the first declaration of the first rule in `css`.
fn func_body<'a>(css: &'a str, name: &str) -> Vec<ComponentValue<'a>> {
    let ss = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let r = match &ss.rules[0] {
        Rule::Qualified(q) => q,
        _ => unreachable!(),
    };
    let val = &r.declarations[0].value;
    for cv in val {
        if let ComponentValue::Function { name: n, body } = cv {
            if n.eq_ignore_ascii_case(name) {
                return body.clone();
            }
        }
    }
    panic!("no {name}() found in: {val:?}");
}

fn ctx() -> Context {
    Context {
        parent_px: 600.0,
        font_size_px: 16.0,
        root_font_size_px: 16.0,
        viewport_w_px: 1024.0,
        viewport_h_px: 768.0,
    }
}

#[test]
fn unit_conversions() {
    let c = ctx();
    assert!((Unit::Pt.to_px(12.0, &c) - 16.0).abs() < 1e-3); // 12pt = 16px
    assert!((Unit::In.to_px(1.0, &c) - 96.0).abs() < 1e-3);
    assert!((Unit::Cm.to_px(2.54, &c) - 96.0).abs() < 1e-3);
    assert_eq!(Unit::Em.to_px(2.0, &c), 32.0);
    assert_eq!(Unit::Rem.to_px(1.5, &c), 24.0);
    assert_eq!(Unit::Vw.to_px(50.0, &c), 512.0);
    assert_eq!(Unit::Percent.to_px(25.0, &c), 150.0);
}

#[test]
fn calc_simple_subtract() {
    let body = func_body("p { width: calc(100% - 20px); }", "calc");
    let v = evaluate_function("calc", &body, &ctx()).unwrap();
    // 100% of 600 = 600, - 20 = 580
    assert!((v - 580.0).abs() < 1e-3);
}

#[test]
fn calc_nested_parens_with_precedence() {
    // calc(2 * (10px + 5px)) = 30px
    let body = func_body("p { width: calc(2 * (10px + 5px)); }", "calc");
    let v = evaluate_function("calc", &body, &ctx()).unwrap();
    assert!((v - 30.0).abs() < 1e-3);
}

#[test]
fn calc_mul_div_precedence_over_add() {
    // calc(10 + 2 * 3px) = 10 + 6 = 16
    let body = func_body("p { width: calc(10 + 2 * 3px); }", "calc");
    let v = evaluate_function("calc", &body, &ctx()).unwrap();
    assert!((v - 16.0).abs() < 1e-3);
}

#[test]
fn calc_em_resolves_against_font_size() {
    // calc(2em + 4px) = 32 + 4 = 36
    let body = func_body("p { width: calc(2em + 4px); }", "calc");
    let v = evaluate_function("calc", &body, &ctx()).unwrap();
    assert!((v - 36.0).abs() < 1e-3);
}

#[test]
fn min_picks_smallest() {
    let body = func_body("p { width: min(50px, 100px, 25px); }", "min");
    let v = evaluate_function("min", &body, &ctx()).unwrap();
    assert!((v - 25.0).abs() < 1e-3);
}

#[test]
fn max_picks_largest() {
    let body = func_body("p { width: max(50px, 100px, 25px); }", "max");
    let v = evaluate_function("max", &body, &ctx()).unwrap();
    assert!((v - 100.0).abs() < 1e-3);
}

#[test]
fn clamp_three_args() {
    // clamp(50px, 100%, 800px) where parent is 600px: 50 < 600 < 800 → 600
    let body = func_body("p { width: clamp(50px, 100%, 800px); }", "clamp");
    let v = evaluate_function("clamp", &body, &ctx()).unwrap();
    assert!((v - 600.0).abs() < 1e-3);
}

#[test]
fn clamp_lower_bound_engaged() {
    let body = func_body("p { width: clamp(700px, 100%, 800px); }", "clamp");
    let v = evaluate_function("clamp", &body, &ctx()).unwrap();
    assert!((v - 700.0).abs() < 1e-3);
}

#[test]
fn clamp_upper_bound_engaged() {
    let body = func_body("p { width: clamp(50px, 100%, 400px); }", "clamp");
    let v = evaluate_function("clamp", &body, &ctx()).unwrap();
    assert!((v - 400.0).abs() < 1e-3);
}

#[test]
fn nested_calc_in_calc() {
    let body = func_body("p { width: calc(10px + calc(5px + 5px)); }", "calc");
    let v = evaluate_function("calc", &body, &ctx()).unwrap();
    assert!((v - 20.0).abs() < 1e-3);
}

#[test]
fn min_in_calc() {
    let body = func_body("p { width: calc(10px + min(20px, 30px)); }", "calc");
    let v = evaluate_function("calc", &body, &ctx()).unwrap();
    assert!((v - 30.0).abs() < 1e-3);
}

#[test]
fn test_max_and_clamp_within_calc() {
    for (css, expected) in [
        ("p { width: calc(max(10px, 30px) + 5px); }", 35.0),
        ("p { width: calc(clamp(10px, 50px, 20px) * 2); }", 40.0),
    ] {
        let body = func_body(css, "calc");
        assert_eq!(evaluate_function("calc", &body, &ctx()), Ok(expected), "{css}");
    }
    let body = func_body("p { width: calc(clamp(1px, 2px)); }", "calc");
    assert_eq!(evaluate_function("calc", &body, &ctx()), Err(EvalError::ClampArity(2)));
}

#[test]
fn unary_minus() {
    let body = func_body("p { width: calc(-10px + 50px); }", "calc");
    let v = evaluate_function("calc", &body, &ctx()).unwrap();
    assert!((v - 40.0).abs() < 1e-3);
}

#[test]
fn division_by_zero_errors() {
    let body = func_body("p { width: calc(10px / 0); }", "calc");
    let res = evaluate_function("calc", &body, &ctx());
    assert!(matches!(res, Err(EvalError::DivByZero)));
}

#[test]
fn unknown_unit_errors() {
    let body = func_body("p { width: calc(12foo + 1px); }", "calc");
    let res = evaluate_function("calc", &body, &ctx());
    assert!(matches!(res, Err(EvalError::UnknownUnit(_))));
}

#[test]
fn unsupported_math_function() {
    let body = func_body("p { width: calc(sin(1deg)); }", "calc");
    let res = evaluate_function("calc", &body, &ctx());
    assert!(matches!(res, Err(EvalError::UnsupportedFunction(_))));
}

#[test]
fn test_clamp_with_a_low_bound_over_the_high_one_gives_the_low_bound() {
    let body = func_body("a { width: clamp(300px, 10px, 100px); }", "clamp");
    assert_eq!(evaluate_function("clamp", &body, &ctx()), Ok(300.0));
}

#[test]
fn test_an_expression_of_very_many_signs_or_operands_does_not_exhaust_the_stack() {
    let signs = format!("a {{ width: calc({}1px); }}", "- ".repeat(100_001));
    let sum = format!("a {{ width: calc(1px{}); }}", " + 1px".repeat(100_000));
    let results = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            [signs, sum].map(|css| evaluate_function("calc", &func_body(&css, "calc"), &ctx()))
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(results, [Ok(-1.0), Err(EvalError::Malformed)]);
}
