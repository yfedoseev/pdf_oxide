use super::*;

fn types(toks: &[HtmlToken]) -> Vec<&'static str> {
    toks.iter()
        .map(|t| match t {
            HtmlToken::StartTag { .. } => "Start",
            HtmlToken::EndTag { .. } => "End",
            HtmlToken::Text(_) => "Text",
            HtmlToken::Comment(_) => "Comment",
            HtmlToken::Doctype(_) => "Doctype",
            HtmlToken::RawText { .. } => "RawText",
            HtmlToken::Eof => "Eof",
        })
        .collect()
}

#[test]
fn simple_paragraph() {
    let t = tokenize("<p>hello</p>");
    assert_eq!(types(&t), vec!["Start", "Text", "End", "Eof"]);
}

#[test]
fn attributes_quoted_and_unquoted() {
    let t = tokenize(r#"<a href="x" class=foo data-x>"#);
    match &t[0] {
        HtmlToken::StartTag { name, attrs, .. } => {
            assert_eq!(name, "a");
            assert_eq!(attrs.len(), 3);
            assert_eq!(attrs[0], ("href".into(), "x".into()));
            assert_eq!(attrs[1], ("class".into(), "foo".into()));
            assert_eq!(attrs[2], ("data-x".into(), String::new()));
        },
        _ => panic!(),
    }
}

#[test]
fn void_element_implicit_self_closing() {
    let t = tokenize("<img src=x>");
    match &t[0] {
        HtmlToken::StartTag {
            name, self_closing, ..
        } => {
            assert_eq!(name, "img");
            assert!(self_closing);
        },
        _ => panic!(),
    }
}

#[test]
fn explicit_self_closing() {
    let t = tokenize("<br/>");
    match &t[0] {
        HtmlToken::StartTag { self_closing, .. } => assert!(self_closing),
        _ => panic!(),
    }
}

#[test]
fn named_entities_decoded() {
    let t = tokenize("Bread &amp; butter — &nbsp; &copy;");
    if let HtmlToken::Text(s) = &t[0] {
        assert_eq!(s, "Bread & butter — \u{00A0} ©");
    } else {
        panic!();
    }
}

#[test]
fn numeric_entities() {
    let t = tokenize("&#65; &#x41;");
    if let HtmlToken::Text(s) = &t[0] {
        assert_eq!(s, "A A");
    } else {
        panic!();
    }
}

#[test]
fn comments() {
    let t = tokenize("<!-- hello --> world");
    assert_eq!(types(&t), vec!["Comment", "Text", "Eof"]);
    if let HtmlToken::Comment(s) = &t[0] {
        assert_eq!(s, " hello ");
    } else {
        panic!();
    }
}

#[test]
fn doctype() {
    let t = tokenize("<!doctype html><p>x</p>");
    assert_eq!(types(&t), vec!["Doctype", "Start", "Text", "End", "Eof"]);
}

#[test]
fn style_block_treated_as_raw_text() {
    let t = tokenize("<style>p { color: red < blue; }</style>");
    // start tag is NOT emitted because swallow_raw_text returns
    // RawText directly.
    let kinds = types(&t);
    assert!(kinds.contains(&"RawText"));
    if let Some(HtmlToken::RawText { host_tag, body }) = t
        .iter()
        .find(|tok| matches!(tok, HtmlToken::RawText { .. }))
    {
        assert_eq!(host_tag, "style");
        assert!(body.contains("p { color: red < blue; }"));
    }
}

#[test]
fn nested_tags() {
    let t = tokenize("<div><p>a</p><p>b</p></div>");
    let kinds = types(&t);
    // div div p p text /p p text /p /div Eof — minus trailing
    // nuances. Just verify counts.
    assert_eq!(kinds.iter().filter(|k| **k == "Start").count(), 3);
    assert_eq!(kinds.iter().filter(|k| **k == "End").count(), 3);
    assert_eq!(kinds.iter().filter(|k| **k == "Text").count(), 2);
}

#[test]
fn entity_in_attribute() {
    let t = tokenize(r#"<a title="A &amp; B">x</a>"#);
    if let HtmlToken::StartTag { attrs, .. } = &t[0] {
        assert_eq!(attrs[0].1, "A & B");
    } else {
        panic!();
    }
}

#[test]
fn case_insensitive_tag_names() {
    let t = tokenize("<DIV><P>x</P></DIV>");
    match (&t[0], &t[1]) {
        (HtmlToken::StartTag { name: a, .. }, HtmlToken::StartTag { name: b, .. }) => {
            assert_eq!(a, "div");
            assert_eq!(b, "p");
        },
        _ => panic!(),
    }
}

#[test]
fn multibyte_codepoint_does_not_panic_on_ignore_case_lookahead() {
    // Regression: a multi-byte codepoint at the cursor used to panic
    // because starts_with_ignore_case sliced the haystack by byte
    // length before the char-boundary check.
    let _ = tokenize("<style>p::before { content: \"» \"; }</style>");
    let _ = tokenize("«guillemets at start»");
    let _ = tokenize("❤<p>after-heart</p>");
}

#[test]
fn lone_less_than_passes_through() {
    let t = tokenize("a < b");
    // We expect at least one Text token containing "<" somewhere in
    // the merged stream. The simple rule is "lone `<` not followed
    // by tag-start emits literal `<`".
    let s: String = t
        .iter()
        .filter_map(|tok| match tok {
            HtmlToken::Text(s) => Some(s.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("");
    assert!(s.contains("<"));
}
