use super::*;

fn toks(input: &str) -> Vec<Token<'_>> {
    tokenize(input)
        .unwrap()
        .into_iter()
        .map(|(t, _)| t)
        .filter(|t| !matches!(t, Token::Whitespace))
        .collect()
}

fn n(value: f64, is_int: bool) -> Number {
    Number {
        value,
        is_integer: is_int,
    }
}

#[test]
fn punctuation() {
    let t = toks("{}();:,[]");
    assert_eq!(
        t,
        vec![
            Token::LeftBrace,
            Token::RightBrace,
            Token::LeftParen,
            Token::RightParen,
            Token::Semicolon,
            Token::Colon,
            Token::Comma,
            Token::LeftSquare,
            Token::RightSquare,
            Token::Eof,
        ],
    );
}

#[test]
fn ident_and_function() {
    let t = toks("display calc( foo-bar --custom-prop");
    assert_eq!(
        t,
        vec![
            Token::Ident("display".into()),
            Token::Function("calc".into()),
            Token::Ident("foo-bar".into()),
            Token::Ident("--custom-prop".into()),
            Token::Eof,
        ],
    );
}

#[test]
fn numbers_and_dimensions() {
    let t = toks("12 1.5 -.5 12px 1.5em 50%");
    assert_eq!(
        t,
        vec![
            Token::Number(n(12.0, true)),
            Token::Number(n(1.5, false)),
            Token::Number(n(-0.5, false)),
            Token::Dimension {
                value: n(12.0, true),
                unit: "px".into()
            },
            Token::Dimension {
                value: n(1.5, false),
                unit: "em".into()
            },
            Token::Percentage(n(50.0, true)),
            Token::Eof,
        ],
    );
}

#[test]
fn hash_id_vs_unrestricted() {
    let t = toks("#myid #abc #123");
    assert_eq!(
        t,
        vec![
            Token::Hash {
                value: "myid".into(),
                is_id: true,
            },
            Token::Hash {
                value: "abc".into(),
                is_id: true,
            },
            Token::Hash {
                value: "123".into(),
                is_id: false,
            },
            Token::Eof,
        ],
    );
}

#[test]
fn at_keywords() {
    let t = toks("@media @page @font-face");
    assert_eq!(
        t,
        vec![
            Token::AtKeyword("media".into()),
            Token::AtKeyword("page".into()),
            Token::AtKeyword("font-face".into()),
            Token::Eof,
        ],
    );
}

#[test]
fn strings_and_escapes() {
    // \E9 → U+00E9 (é). Source "es\E9pace" decodes to "esépace".
    let t = toks(r#""hello" 'world' "es\E9pace""#);
    assert_eq!(
        t,
        vec![
            Token::String("hello".into()),
            Token::String("world".into()),
            Token::String("esépace".into()),
            Token::Eof,
        ],
    );
}

#[test]
fn unterminated_string_yields_bad_string() {
    let t = toks("\"unterm\nrest");
    assert!(matches!(t[0], Token::BadString));
}

#[test]
fn url_quoted_and_unquoted() {
    let t = toks(r#"url("https://x") url(file.png) url(  spaced  )"#);
    assert_eq!(
        t,
        vec![
            Token::Url("https://x".into()),
            Token::Url("file.png".into()),
            Token::Url("spaced".into()),
            Token::Eof,
        ],
    );
}

#[test]
fn url_with_internal_whitespace_is_bad() {
    let t = toks("url(foo bar)");
    assert!(matches!(t[0], Token::BadUrl));
}

#[test]
fn cdo_cdc() {
    let t = toks("<!-- color -->");
    assert_eq!(
        t,
        vec![
            Token::Cdo,
            Token::Ident("color".into()),
            Token::Cdc,
            Token::Eof,
        ],
    );
}

#[test]
fn comments_skipped() {
    let t = toks("/* comment */color/* between */: red /* trailing */");
    assert_eq!(
        t,
        vec![
            Token::Ident("color".into()),
            Token::Colon,
            Token::Ident("red".into()),
            Token::Eof,
        ],
    );
}

#[test]
fn whitespace_runs_collapse_to_one_token() {
    // Don't filter whitespace this time
    let raw: Vec<Token<'_>> = tokenize("a    b")
        .unwrap()
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    // Expect ident, whitespace, ident, eof (one whitespace, not many).
    let ws_count = raw
        .iter()
        .filter(|t| matches!(t, Token::Whitespace))
        .count();
    assert_eq!(ws_count, 1);
}

#[test]
fn delim_for_unknown_punct() {
    let t = toks("&");
    assert_eq!(t, vec![Token::Delim('&'), Token::Eof]);
}

#[test]
fn source_locations_track_lines() {
    let stream = tokenize("a\nb").unwrap();
    // Stream: Ident(a) line 1, Whitespace line 1, Ident(b) line 2.
    let lines: Vec<u32> = stream.iter().map(|(_, l)| l.line).collect();
    assert_eq!(lines, vec![1, 1, 2, 2]);
}

#[test]
fn calc_with_units() {
    let t = toks("calc(100% - 10px)");
    assert_eq!(
        t,
        vec![
            Token::Function("calc".into()),
            Token::Percentage(n(100.0, true)),
            Token::Delim('-'),
            Token::Dimension {
                value: n(10.0, true),
                unit: "px".into()
            },
            Token::RightParen,
            Token::Eof,
        ],
    );
}

#[test]
fn rgba_parses_as_function() {
    let t = toks("rgba(255, 0, 128, 0.5)");
    assert!(matches!(&t[0], Token::Function(name) if name == "rgba"));
}

#[test]
fn at_media_print_block() {
    let t = toks("@media print { body { color: black; } }");
    assert!(matches!(&t[0], Token::AtKeyword(k) if k == "media"));
    assert!(t.contains(&Token::LeftBrace));
    assert!(t.contains(&Token::RightBrace));
}
