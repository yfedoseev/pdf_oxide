use super::*;
use crate::html_css::css::parse_stylesheet;
use crate::html_css::html::parse_document;

/// An element box of the document's content — not the `html` or `body`
/// the parser implies around a fragment.
fn is_content_element(b: &BoxNode) -> bool {
    matches!(b.kind, BoxKind::Element) && !matches!(b.tag.as_deref(), Some("html" | "body"))
}

fn build(html: &str, css: &'static str) -> BoxTree {
    let dom = parse_document(html);
    let ss = parse_stylesheet(css).unwrap();
    // The cascade machinery wants a 'static lifetime through the
    // Stylesheet — leak both for test simplicity.
    let ss: &'static _ = Box::leak(Box::new(ss));
    // Convert dom outputs through the cascade — we need the
    // stylesheet to outlive the function. Use a static-lifetime
    // workaround by parsing into a leaked string.
    let _ = ss;
    let ss = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    // Drop dom owned and rebuild to make lifetimes work for the
    // test — caller owns nothing after this returns.
    let dom: &'static _ = Box::leak(Box::new(parse_document(html)));
    build_box_tree(dom, ss).unwrap()
}

fn count_kind(tree: &BoxTree, pred: impl Fn(&BoxNode) -> bool) -> usize {
    tree.iter_ids()
        .into_iter()
        .filter(|&id| pred(tree.get(id)))
        .count()
}

#[test]
fn empty_html_produces_just_root() {
    let tree = build("", "");
    assert_eq!(tree.len(), 1);
}

#[test]
fn single_paragraph_produces_one_element_box() {
    let tree = build("<p>hi</p>", "");
    // Root + implied html + implied body + p + text
    assert_eq!(tree.len(), 5);
    let element_boxes = count_kind(&tree, is_content_element);
    assert_eq!(element_boxes, 1);
    let text_boxes = count_kind(&tree, |b| matches!(b.kind, BoxKind::Text(_)));
    assert_eq!(text_boxes, 1);
}

#[test]
fn display_none_skips_subtree() {
    let tree = build("<p>visible</p><p class=hide>x</p>", ".hide { display: none; }");
    // Only the visible p plus its text plus the root.
    let element_boxes = count_kind(&tree, is_content_element);
    assert_eq!(element_boxes, 1);
}

#[test]
fn display_contents_unwraps() {
    let tree = build("<div><span>x</span></div>", "div { display: contents; }");
    // div produces no box; span sits directly under root.
    let element_boxes = count_kind(&tree, is_content_element);
    assert_eq!(element_boxes, 1); // only the span
}

#[test]
fn block_outside_for_default_div() {
    let tree = build("<div>x</div>", "");
    let div_box = tree
        .iter_ids()
        .into_iter()
        .find(|&id| is_content_element(tree.get(id)))
        .unwrap();
    assert_eq!(tree.get(div_box).outside, DisplayOutside::Block);
    assert_eq!(tree.get(div_box).inside, DisplayInside::Flow);
}

#[test]
fn flex_inside_for_display_flex() {
    let tree = build("<div>x</div>", "div { display: flex; }");
    let div_box = tree
        .iter_ids()
        .into_iter()
        .find(|&id| is_content_element(tree.get(id)))
        .unwrap();
    assert_eq!(tree.get(div_box).outside, DisplayOutside::Block);
    assert_eq!(tree.get(div_box).inside, DisplayInside::Flex);
}

#[test]
fn inline_outside_for_display_inline() {
    let tree = build("<div><a>x</a></div>", "a { display: inline; }");
    // <a> ends up wrapped in an anonymous block under <div> if div
    // had block children mixed in; here it's the only child so no
    // wrap needed.
    let a_box = tree.iter_ids().into_iter().find(|&id| {
        is_content_element(tree.get(id)) && tree.get(id).outside == DisplayOutside::Inline
    });
    assert!(a_box.is_some());
}

#[test]
fn anonymous_block_wraps_inline_run_amid_blocks() {
    // <div> mixing inline text with a block <p>:
    //   "before"      → inline
    //   <p>middle</p> → block
    //   "after"       → inline
    // Expected: [anon-block(text="before"), <p>, anon-block(text="after")]
    // — three children of <div>, two of which are anonymous.
    let tree = build("<div>before<p>middle</p>after</div>", "");
    let div_box = tree.iter_ids().into_iter().find(|&id| {
        is_content_element(tree.get(id))
            && tree.get(id).element
                == Some(
                    tree.iter_ids()
                        .into_iter()
                        .find(|&id2| matches!(tree.get(id2).kind, BoxKind::Element))
                        .unwrap_or(0),
                )
    });
    // Just count anonymous blocks somewhere in the tree.
    let anon = count_kind(&tree, |b| matches!(b.kind, BoxKind::AnonymousBlock));
    // Root (1) + 2 wrappers around the text runs.
    assert_eq!(anon, 3);
    let _ = div_box;
}

#[test]
fn no_anonymous_wrap_when_all_inline() {
    // <p> with only inline children → no wrap (the block already
    // hosts an inline formatting context directly).
    let tree = build("<p>just <em>inline</em> text</p>", "");
    let anon = count_kind(&tree, |b| matches!(b.kind, BoxKind::AnonymousBlock));
    // Only the synthetic root.
    assert_eq!(anon, 1);
}

#[test]
fn list_item_keeps_outside_class() {
    let tree = build("<li>x</li>", "li { display: list-item; }");
    let li = tree
        .iter_ids()
        .into_iter()
        .find(|&id| is_content_element(tree.get(id)))
        .unwrap();
    assert_eq!(tree.get(li).outside, DisplayOutside::ListItem);
}

#[test]
fn document_order_preserved() {
    let tree = build("<p>1</p><p>2</p><p>3</p>", "");
    let ps: Vec<&BoxNode> = tree
        .iter_ids()
        .into_iter()
        .map(|id| tree.get(id))
        .filter(|b| is_content_element(b))
        .collect();
    assert_eq!(ps.len(), 3);
    // Their text children must be "1", "2", "3" in order.
    let texts: Vec<&str> = tree
        .iter_ids()
        .into_iter()
        .filter_map(|id| match &tree.get(id).kind {
            BoxKind::Text(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["1", "2", "3"]);
}

#[test]
fn test_a_floated_inline_element_is_block_level() {
    let tree = build("<p><span style='float: left'>x</span>y</p>", "span { float: left }");
    let span = tree
        .iter_ids()
        .into_iter()
        .find(|&id| tree.get(id).tag.as_deref() == Some("span"))
        .unwrap();
    assert_eq!(tree.get(span).outside, DisplayOutside::Block);
    let block =
        build("<p><span class=b>x</span></p>", ".b { float: right; display: inline-block }");
    let b = block
        .iter_ids()
        .into_iter()
        .find(|&id| block.get(id).tag.as_deref() == Some("span"))
        .unwrap();
    assert_eq!(block.get(b).inside, DisplayInside::FlowRoot);
}

#[test]
fn test_the_size_attributes_of_an_image_are_kept() {
    let tree = build("<p><img width='40' height=' 30px '><img width='x'></p>", "");
    let imgs: Vec<BoxId> = tree
        .iter_ids()
        .into_iter()
        .filter(|&id| tree.get(id).tag.as_deref() == Some("img"))
        .collect();
    assert_eq!(tree.size_attrs.get(&imgs[0]), Some(&(Some(40.0), Some(30.0))));
    assert_eq!(tree.size_attrs.get(&imgs[1]), None);
}

#[test]
fn test_the_style_attribute_sets_the_display_of_a_box() {
    let tree = build(
        "<p><span style='display: inline-block'>x</span><b style='display: none'>y</b></p>",
        "",
    );
    let span = tree
        .iter_ids()
        .into_iter()
        .find(|&id| tree.get(id).tag.as_deref() == Some("span"))
        .unwrap();
    assert_eq!(tree.get(span).inside, DisplayInside::InlineBlock);
    assert!(!tree
        .iter_ids()
        .into_iter()
        .any(|id| tree.get(id).tag.as_deref() == Some("b")));
}
