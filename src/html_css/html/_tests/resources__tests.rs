use super::*;
use crate::html_css::html::dom::parse_document;

#[test]
fn img_basic() {
    let d = parse_document(r#"<img src="cat.jpg" alt="A cat" width="320" height="240">"#);
    let r = extract_resources(&d);
    assert_eq!(r.images.len(), 1);
    let img = &r.images[0];
    assert_eq!(img.src, "cat.jpg");
    assert_eq!(img.alt.as_deref(), Some("A cat"));
    assert_eq!(img.intrinsic_width, Some(320.0));
    assert_eq!(img.intrinsic_height, Some(240.0));
}

#[test]
fn img_no_src_skipped() {
    let d = parse_document(r#"<img alt="missing">"#);
    let r = extract_resources(&d);
    assert!(r.images.is_empty());
}

#[test]
fn srcset_picks_highest_dpr() {
    let d = parse_document(
        r#"<img src="fallback.png" srcset="cat-1x.png 1x, cat-2x.png 2x, cat-3x.png 3x">"#,
    );
    let r = extract_resources(&d);
    assert_eq!(r.images[0].src, "cat-3x.png");
}

#[test]
fn srcset_unitless_is_1x() {
    let d = parse_document(r#"<img srcset="a.png, b.png 2x">"#);
    let r = extract_resources(&d);
    assert_eq!(r.images[0].src, "b.png");
}

#[test]
fn srcset_w_descriptors_skipped_for_v035() {
    let d = parse_document(r#"<img src="fallback.png" srcset="a.png 800w, b.png 1600w">"#);
    let r = extract_resources(&d);
    // No DPR entries → fall back to src.
    assert_eq!(r.images[0].src, "fallback.png");
}

#[test]
fn picture_first_source_wins() {
    let d = parse_document(
        r#"<picture>
                 <source srcset="big.png 2x">
                 <img src="fallback.png">
               </picture>"#,
    );
    let r = extract_resources(&d);
    assert_eq!(r.images.len(), 1);
    assert_eq!(r.images[0].src, "big.png");
}

#[test]
fn picture_falls_back_to_img_when_no_source_matches() {
    let d = parse_document(
        r#"<picture>
                 <source srcset="">
                 <img src="fallback.png">
               </picture>"#,
    );
    let r = extract_resources(&d);
    assert_eq!(r.images[0].src, "fallback.png");
}

#[test]
fn anchor_href_external() {
    let d = parse_document(r#"<a href="https://example.com">x</a>"#);
    let r = extract_resources(&d);
    assert_eq!(r.links.len(), 1);
    assert_eq!(r.links[0].href, "https://example.com");
    assert!(!r.links[0].is_internal_anchor);
}

#[test]
fn anchor_internal_anchor() {
    let d = parse_document(r##"<a href="#section-2">x</a>"##);
    let r = extract_resources(&d);
    assert!(r.links[0].is_internal_anchor);
}

#[test]
fn anchor_no_href_skipped() {
    let d = parse_document(r#"<a>just text</a>"#);
    let r = extract_resources(&d);
    assert!(r.links.is_empty());
}

#[test]
fn document_order_preserved() {
    let d = parse_document(r#"<img src="a.png"><a href="x"></a><img src="b.png">"#);
    let r = extract_resources(&d);
    assert_eq!(r.images[0].src, "a.png");
    assert_eq!(r.images[1].src, "b.png");
    assert_eq!(r.links[0].href, "x");
}
