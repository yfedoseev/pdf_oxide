use super::*;
use crate::html_css::css::parse_stylesheet;
use crate::html_css::html::parse_document;
use crate::html_css::layout::box_tree::{build_box_tree, BoxTree};
use crate::html_css::layout::{run_layout, LayoutResult};
use taffy::prelude::Size;

fn build(html: &'static str, css: &'static str) -> (BoxTree, LayoutResult) {
    let dom: &'static _ = Box::leak(Box::new(parse_document(html)));
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let tree = build_box_tree(dom, ss).unwrap();
    let layout = run_layout(
        &tree,
        |id| {
            let node = tree.get(id);
            let Some(elem_id) = node.element else {
                return crate::html_css::css::ComputedStyles::default();
            };
            let element = dom.element(elem_id).unwrap();
            crate::html_css::css::cascade(ss, element, None)
        },
        Size {
            width: 600.0,
            height: 800.0,
        },
        &crate::html_css::css::CalcContext::default(),
        12.0,
    );
    (tree, layout)
}

#[test]
fn single_short_doc_one_page() {
    let (tree, layout) = build("<div></div>", "div { width: 100px; height: 50px }");
    let doc = paginate(&tree, &layout, PageConfig::a4()).unwrap();
    assert_eq!(doc.pages.len(), 1);
}

#[test]
fn three_blocks_taller_than_one_page_split() {
    let (tree, layout) = build(
        "<div></div><div></div><div></div>",
        "div { width: 100px; height: 700px }", // 2100px total
    );
    // A4 content height is 1122.5 - 2 × 75.6 ≈ 971 px.
    // 2100 / 971 ≈ 2.16 → 3 pages.
    let doc = paginate(&tree, &layout, PageConfig::a4()).unwrap();
    assert!(doc.pages.len() >= 2, "expected ≥2 pages, got {}", doc.pages.len());
}

#[test]
fn page_config_letter_dimensions() {
    let cfg = PageConfig::letter();
    assert_eq!(cfg.width_px, 816.0);
    assert_eq!(cfg.height_px, 1056.0);
    assert_eq!(cfg.content_width_px(), 624.0);
}

#[test]
fn box_local_y_is_within_page_height() {
    let (tree, layout) = build("<div></div><div></div>", "div { width: 100px; height: 700px }");
    let doc = paginate(&tree, &layout, PageConfig::a4()).unwrap();
    let content_h = doc.config.content_height_px();
    for page in &doc.pages {
        for b in &page.boxes {
            assert!(b.local.y >= 0.0);
            assert!(b.local.y + b.local.height <= content_h + 0.5);
        }
    }
}

#[test]
fn empty_doc_still_produces_one_page() {
    let (tree, layout) = build("", "");
    let doc = paginate(&tree, &layout, PageConfig::a4()).unwrap();
    assert_eq!(doc.pages.len(), 1);
}

/// Boxes that are each as tall as many pages are painted on all of them: how often is
/// bounded, and the few boxes around a long document are far from it.
#[test]
fn test_boxes_that_reach_over_many_pages_are_bounded_together() {
    let pages_of = |boxes: usize| {
        let html: &'static str = Box::leak("<div></div>".repeat(boxes).into_boxed_str());
        let css = "div { height: 1900000px; margin-bottom: -1899999px }";
        let (tree, layout) = build(html, css);
        paginate(&tree, &layout, PageConfig::a4())
            .map(|doc| doc.pages.len() > 1900)
            .map_err(|e| e.to_string())
    };
    assert_eq!(pages_of(100), Ok(true));
    let refused = "HTML layout: the boxes that reach over several pages would be painted more \
                   than 1000000 times";
    assert_eq!(
        pages_of(1000),
        Err(crate::Error::InvalidOperation(refused.to_string()).to_string())
    );
}
