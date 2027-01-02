use super::*;
use crate::html_css::css::parser::{parse_stylesheet, Rule};

fn first_decl_value(css: &'static str, property: &'static str) -> Vec<ComponentValue<'static>> {
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let r = match &ss.rules[0] {
        Rule::Qualified(q) => q,
        _ => panic!(),
    };
    r.declarations
        .iter()
        .find(|d| d.name == property)
        .unwrap()
        .value
        .clone()
}

// ---- ListStyle::render ----------------------------------------

#[test]
fn decimal_render() {
    assert_eq!(ListStyle::Decimal.render(5), "5");
}

#[test]
fn decimal_leading_zero_pads() {
    assert_eq!(ListStyle::DecimalLeadingZero.render(7), "07");
}

#[test]
fn lower_roman_render() {
    assert_eq!(ListStyle::LowerRoman.render(4), "iv");
    assert_eq!(ListStyle::LowerRoman.render(9), "ix");
    assert_eq!(ListStyle::LowerRoman.render(40), "xl");
    assert_eq!(ListStyle::LowerRoman.render(1994), "mcmxciv");
}

#[test]
fn lower_alpha_wraps() {
    assert_eq!(ListStyle::LowerAlpha.render(1), "a");
    assert_eq!(ListStyle::LowerAlpha.render(26), "z");
    assert_eq!(ListStyle::LowerAlpha.render(27), "aa");
    assert_eq!(ListStyle::LowerAlpha.render(28), "ab");
}

#[test]
fn upper_alpha_wraps() {
    assert_eq!(ListStyle::UpperAlpha.render(1), "A");
    assert_eq!(ListStyle::UpperAlpha.render(28), "AB");
}

// ---- Content parser --------------------------------------------

#[test]
fn content_string_only() {
    let v = first_decl_value(r#"p::before { content: "Section "; }"#, "content");
    let c = parse_content(&v).unwrap();
    assert_eq!(c, vec![Content::Str("Section ".into())]);
}

#[test]
fn content_none_returns_none() {
    let v = first_decl_value("p::before { content: none; }", "content");
    assert!(parse_content(&v).is_none());
}

#[test]
fn content_counter_default_decimal() {
    let v = first_decl_value(r#"h2::before { content: counter(chapter) ". "; }"#, "content");
    let c = parse_content(&v).unwrap();
    assert_eq!(
        c,
        vec![
            Content::Counter {
                name: "chapter".into(),
                style: ListStyle::Decimal,
            },
            Content::Str(". ".into()),
        ]
    );
}

#[test]
fn content_counter_with_style() {
    let v =
        first_decl_value(r#"h2::before { content: counter(chapter, lower-roman); }"#, "content");
    let c = parse_content(&v).unwrap();
    assert_eq!(
        c,
        vec![Content::Counter {
            name: "chapter".into(),
            style: ListStyle::LowerRoman,
        }]
    );
}

#[test]
fn content_counters_with_separator() {
    let v = first_decl_value(r#"h3::before { content: counters(section, "."); }"#, "content");
    let c = parse_content(&v).unwrap();
    assert_eq!(
        c,
        vec![Content::Counters {
            name: "section".into(),
            separator: ".".into(),
            style: ListStyle::Decimal,
        }]
    );
}

#[test]
fn content_attr() {
    let v = first_decl_value(r#"a::after { content: attr(href); }"#, "content");
    let c = parse_content(&v).unwrap();
    assert_eq!(
        c,
        vec![Content::Attr {
            name: "href".into()
        }]
    );
}

#[test]
fn content_quotes() {
    let v = first_decl_value(r#"q::before { content: open-quote; }"#, "content");
    let c = parse_content(&v).unwrap();
    assert_eq!(c, vec![Content::OpenQuote]);
}

// ---- counter-reset / -increment parsing -----------------------

#[test]
fn parse_counter_reset_default_zero() {
    let v = first_decl_value("body { counter-reset: chapter; }", "counter-reset");
    let ops = parse_counter_ops(&v, 0);
    assert_eq!(
        ops,
        vec![CounterOp {
            name: "chapter".into(),
            value: 0,
        }]
    );
}

#[test]
fn parse_counter_reset_with_value() {
    let v = first_decl_value("body { counter-reset: chapter 5; }", "counter-reset");
    let ops = parse_counter_ops(&v, 0);
    assert_eq!(
        ops,
        vec![CounterOp {
            name: "chapter".into(),
            value: 5,
        }]
    );
}

#[test]
fn parse_counter_reset_multiple() {
    let v = first_decl_value("body { counter-reset: chapter 0 section 1; }", "counter-reset");
    let ops = parse_counter_ops(&v, 0);
    assert_eq!(
        ops,
        vec![
            CounterOp {
                name: "chapter".into(),
                value: 0,
            },
            CounterOp {
                name: "section".into(),
                value: 1,
            },
        ]
    );
}

#[test]
fn parse_counter_increment_default_one() {
    let v = first_decl_value("h1 { counter-increment: chapter; }", "counter-increment");
    let ops = parse_counter_ops(&v, 1);
    assert_eq!(ops[0].value, 1);
}

// ---- CounterState behaviour -----------------------------------

#[test]
fn counter_state_basic_increment() {
    let mut st = CounterState::new();
    st.apply_reset(&CounterOp {
        name: "n".into(),
        value: 0,
    });
    assert_eq!(st.counter("n"), 0);
    st.apply_increment(&CounterOp {
        name: "n".into(),
        value: 1,
    });
    assert_eq!(st.counter("n"), 1);
    st.apply_increment(&CounterOp {
        name: "n".into(),
        value: 2,
    });
    assert_eq!(st.counter("n"), 3);
}

#[test]
fn counter_state_nested_scopes() {
    let mut st = CounterState::new();
    // Outer
    st.apply_reset(&CounterOp {
        name: "x".into(),
        value: 0,
    });
    st.apply_increment(&CounterOp {
        name: "x".into(),
        value: 1,
    });
    assert_eq!(st.counter("x"), 1);
    // Inner shadowed reset
    st.enter();
    st.apply_reset(&CounterOp {
        name: "x".into(),
        value: 100,
    });
    assert_eq!(st.counter("x"), 100);
    // counters() sees both levels
    assert_eq!(st.counters("x"), vec![1, 100]);
    st.leave();
    // Outer restored
    assert_eq!(st.counter("x"), 1);
}

#[test]
fn counter_state_set_overwrites() {
    let mut st = CounterState::new();
    st.apply_reset(&CounterOp {
        name: "n".into(),
        value: 0,
    });
    st.apply_set(&CounterOp {
        name: "n".into(),
        value: 42,
    });
    assert_eq!(st.counter("n"), 42);
}

#[test]
fn counter_state_unknown_returns_zero() {
    let st = CounterState::new();
    assert_eq!(st.counter("nope"), 0);
}

// ---- evaluate_content end-to-end ------------------------------

#[test]
fn evaluate_counter_in_content() {
    let mut st = CounterState::new();
    st.apply_reset(&CounterOp {
        name: "chapter".into(),
        value: 2,
    });
    let content = parse_content(&first_decl_value(
        r#"h2::before { content: "Chapter " counter(chapter) ". "; }"#,
        "content",
    ))
    .unwrap();
    let s = evaluate_content(&content, &st, |_| None);
    assert_eq!(s, "Chapter 2. ");
}

#[test]
fn evaluate_counters_with_separator() {
    let mut st = CounterState::new();
    st.apply_reset(&CounterOp {
        name: "section".into(),
        value: 1,
    });
    st.enter();
    st.apply_reset(&CounterOp {
        name: "section".into(),
        value: 2,
    });
    let content = parse_content(&first_decl_value(
        r#"h3::before { content: counters(section, "."); }"#,
        "content",
    ))
    .unwrap();
    let s = evaluate_content(&content, &st, |_| None);
    assert_eq!(s, "1.2");
}

#[test]
fn evaluate_attr() {
    let st = CounterState::new();
    let content =
        parse_content(&first_decl_value(r#"a::after { content: attr(href); }"#, "content"))
            .unwrap();
    let s = evaluate_content(&content, &st, |name| {
        if name == "href" {
            Some("https://example.com".to_string())
        } else {
            None
        }
    });
    assert_eq!(s, "https://example.com");
}

/// A declaration of many `attr()` makes no more text than the limit, cut between two
/// characters.
#[test]
fn test_content_of_many_attributes_is_cut_at_the_limit() {
    let mut content = vec![Content::Str("a".into())];
    content.resize(101, Content::Attr { name: "x".into() });
    let text = evaluate_content(&content, &CounterState::new(), |_| Some("é".repeat(1000)));
    assert!(text == format!("a{}", "é".repeat(MAX_CONTENT_BYTES / 2 - 1)));
}
