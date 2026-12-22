use super::*;
use crate::html_css::html::dom::parse_document;

#[test]
fn extracts_inline_style_block() {
    let d = parse_document("<head><style>p { color: red; }</style></head>");
    let s = extract_stylesheets(&d);
    assert_eq!(s.sheets.len(), 1);
    match &s.sheets[0] {
        StylesheetSource::Inline(src) => assert!(src.contains("color: red")),
        other => panic!("expected inline, got {other:?}"),
    }
}

#[test]
fn extracts_link_stylesheet() {
    let d = parse_document(r#"<link rel="stylesheet" href="reset.css">"#);
    let s = extract_stylesheets(&d);
    assert_eq!(s.sheets.len(), 1);
    match &s.sheets[0] {
        StylesheetSource::External { href, media } => {
            assert_eq!(href, "reset.css");
            assert_eq!(media, "all"); // default
        },
        _ => panic!(),
    }
}

#[test]
fn link_rel_alternate_skipped() {
    // Only rel=stylesheet (case-insensitive, possibly multi-token)
    // counts.
    let d = parse_document(r#"<link rel="alternate" href="feed.xml">"#);
    let s = extract_stylesheets(&d);
    assert!(s.sheets.is_empty());
}

#[test]
fn link_rel_multi_token_with_stylesheet_matches() {
    let d = parse_document(r#"<link rel="alternate stylesheet" href="dark.css">"#);
    let s = extract_stylesheets(&d);
    assert_eq!(s.sheets.len(), 1);
}

#[test]
fn link_picks_up_media_attribute() {
    let d = parse_document(r#"<link rel="stylesheet" href="print.css" media="print">"#);
    let s = extract_stylesheets(&d);
    match &s.sheets[0] {
        StylesheetSource::External { media, .. } => assert_eq!(media, "print"),
        _ => panic!(),
    }
}

#[test]
fn extracts_inline_style_attribute() {
    let d = parse_document(r#"<p style="color: red; font-size: 14px;">x</p>"#);
    let s = extract_stylesheets(&d);
    assert_eq!(s.inline_styles.len(), 1);
    let ist = &s.inline_styles[0];
    assert!(ist.source.contains("color: red"));
    assert!(ist.source.contains("font-size: 14px"));
    assert_eq!(ist.element, d.find_by_tag("p").unwrap());
}

#[test]
fn multiple_inline_style_attrs() {
    let d = parse_document(r#"<div style="color: red"><p style="margin: 0">x</p></div>"#);
    let s = extract_stylesheets(&d);
    assert_eq!(s.inline_styles.len(), 2);
}

#[test]
fn empty_inline_style_skipped() {
    let d = parse_document(r#"<p style="  ">x</p>"#);
    let s = extract_stylesheets(&d);
    assert!(s.inline_styles.is_empty());
}

#[test]
fn document_order_preserved() {
    let d = parse_document(
        r#"<head><style>a {}</style><link rel="stylesheet" href="b.css"><style>c {}</style></head>"#,
    );
    let s = extract_stylesheets(&d);
    assert_eq!(s.sheets.len(), 3);
    assert!(matches!(&s.sheets[0], StylesheetSource::Inline(src) if src.contains("a")));
    assert!(matches!(&s.sheets[1], StylesheetSource::External { href, .. } if href == "b.css"));
    assert!(matches!(&s.sheets[2], StylesheetSource::Inline(src) if src.contains("c")));
}

#[test]
fn empty_document() {
    let d = parse_document("");
    let s = extract_stylesheets(&d);
    assert!(s.sheets.is_empty());
    assert!(s.inline_styles.is_empty());
}
