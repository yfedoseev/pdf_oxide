use super::*;
use crate::html_css::css::parser::parse_stylesheet;

fn ctx_a4() -> MediaContext {
    MediaContext {
        width_px: 595.0,
        height_px: 842.0,
        print: true,
    }
}

#[test]
fn media_print_matches() {
    let ss = parse_stylesheet("@media print { body { color: red; } }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.rules.len(), 1);
}

#[test]
fn media_screen_does_not_match_print() {
    let ss = parse_stylesheet("@media screen { body { color: red; } }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert!(r.rules.is_empty());
}

#[test]
fn media_min_width_matches() {
    let ss = parse_stylesheet("@media (min-width: 300px) { body { color: red; } }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.rules.len(), 1);
}

#[test]
fn media_min_width_does_not_match_when_too_narrow() {
    let ss = parse_stylesheet("@media (min-width: 1000px) { body { color: red; } }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert!(r.rules.is_empty());
}

#[test]
fn media_and_combination() {
    let ss =
        parse_stylesheet("@media print and (min-width: 300px) { body { color: red; } }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.rules.len(), 1);
}

#[test]
fn media_comma_alternatives() {
    let ss = parse_stylesheet("@media screen, (min-width: 1px) { body { color: red; } }").unwrap();
    // Second branch matches.
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.rules.len(), 1);
}

#[test]
fn at_page_extracts_size_margin() {
    let ss = parse_stylesheet("@page { size: A4; margin: 20mm; }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.page_rules.len(), 1);
    assert_eq!(r.page_rules[0].selectors.len(), 0);
    assert_eq!(r.page_rules[0].declarations.len(), 2);
}

#[test]
fn at_page_first_selector() {
    let ss = parse_stylesheet("@page :first { margin-top: 0; }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.page_rules[0].selectors, vec![PageSelector::First]);
}

#[test]
fn at_page_left_right_blank() {
    let ss = parse_stylesheet("@page :left { } @page :right { } @page :blank { }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.page_rules[0].selectors, vec![PageSelector::Left]);
    assert_eq!(r.page_rules[1].selectors, vec![PageSelector::Right]);
    assert_eq!(r.page_rules[2].selectors, vec![PageSelector::Blank]);
}

#[test]
fn font_face_basic() {
    let ss = parse_stylesheet(
        r#"@font-face {
                font-family: "MyFont";
                src: url("my.ttf") format("truetype");
                font-weight: 700;
                font-style: italic;
            }"#,
    )
    .unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.font_faces.len(), 1);
    let f = &r.font_faces[0];
    assert_eq!(f.family, "MyFont");
    assert_eq!(f.weight, 700);
    assert!(f.italic);
    assert_eq!(f.sources.len(), 1);
    match &f.sources[0] {
        SrcEntry::Url { url, format } => {
            assert_eq!(url, "my.ttf");
            assert_eq!(format.as_deref(), Some("truetype"));
        },
        other => panic!("expected url, got {other:?}"),
    }
}

#[test]
fn font_face_local_source() {
    let ss =
        parse_stylesheet(r#"@font-face { font-family: "X"; src: local("Helvetica"); }"#).unwrap();
    let r = resolve(&ss, ctx_a4());
    match &r.font_faces[0].sources[0] {
        SrcEntry::Local(name) => assert_eq!(name, "Helvetica"),
        _ => panic!(),
    }
}

#[test]
fn at_import_collected() {
    let ss = parse_stylesheet(r#"@import "reset.css"; body { color: red; }"#).unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.imports, vec!["reset.css".to_string()]);
    assert_eq!(r.rules.len(), 1);
}

#[test]
fn supports_known_property_passes() {
    let ss = parse_stylesheet("@supports (display: flex) { body { color: red; } }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.rules.len(), 1);
}

#[test]
fn keyframes_silently_dropped() {
    let ss =
        parse_stylesheet("@keyframes spin { from { color: red; } to { color: blue; } }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert!(r.rules.is_empty());
    assert!(r.page_rules.is_empty());
}

#[test]
fn rules_outside_media_pass_through() {
    let ss = parse_stylesheet("body { color: red; } p { font-size: 14px; }").unwrap();
    let r = resolve(&ss, ctx_a4());
    assert_eq!(r.rules.len(), 2);
}
