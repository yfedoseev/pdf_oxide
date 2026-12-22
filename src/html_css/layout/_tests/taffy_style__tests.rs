use super::*;
use crate::html_css::css::{cascade, parse_stylesheet, ComputedStyles};
use crate::html_css::html::parse_document;
use crate::html_css::layout::box_tree::build_box_tree;

/// An element box of the document's content — not the `html` or `body`
/// the parser implies around a fragment.
fn is_content_element(b: &super::super::box_tree::BoxNode) -> bool {
    matches!(b.kind, BoxKind::Element) && !matches!(b.tag.as_deref(), Some("html" | "body"))
}

fn build(
    html: &'static str,
    css: &'static str,
) -> (
    BoxTree,
    &'static crate::html_css::css::Stylesheet<'static>,
    &'static crate::html_css::html::Dom,
) {
    let dom: &'static _ = Box::leak(Box::new(parse_document(html)));
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let tree = build_box_tree(dom, ss).unwrap();
    (tree, ss, dom)
}

fn style_for_factory<'s>(
    ss: &'s crate::html_css::css::Stylesheet<'s>,
    dom: &'s crate::html_css::html::Dom,
    tree: &'s BoxTree,
) -> impl Fn(BoxId) -> ComputedStyles<'s> + 's {
    move |id: BoxId| {
        let node = tree.get(id);
        let Some(elem_id) = node.element else {
            return ComputedStyles::default();
        };
        let element = dom.element(elem_id).unwrap();
        cascade(ss, element, None)
    }
}

#[test]
fn block_takes_full_width() {
    let (tree, ss, dom) = build("<div></div>", "");
    let style_for = style_for_factory(ss, dom, &tree);
    let res = run_layout(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 400.0,
        },
        &CalcContext::default(),
        12.0,
    );
    // Find the div's BoxId.
    let div_id = tree
        .iter_ids()
        .into_iter()
        .find(|&id| is_content_element(tree.get(id)))
        .unwrap();
    // Default block element with no width takes the parent's full
    // available width.
    assert_eq!(res.boxes[div_id as usize].width, 600.0);
}

#[test]
fn explicit_width_respected() {
    let (tree, ss, dom) = build("<div></div>", "div { width: 200px }");
    let style_for = style_for_factory(ss, dom, &tree);
    let res = run_layout(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 400.0,
        },
        &CalcContext::default(),
        12.0,
    );
    let div_id = tree
        .iter_ids()
        .into_iter()
        .find(|&id| is_content_element(tree.get(id)))
        .unwrap();
    assert_eq!(res.boxes[div_id as usize].width, 200.0);
}

#[test]
fn padding_increases_outer_size_under_content_box() {
    let (tree, ss, dom) = build("<div></div>", "div { width: 200px; padding: 10px }");
    let style_for = style_for_factory(ss, dom, &tree);
    let res = run_layout(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 400.0,
        },
        &CalcContext::default(),
        12.0,
    );
    let div_id = tree
        .iter_ids()
        .into_iter()
        .find(|&id| is_content_element(tree.get(id)))
        .unwrap();
    // content-box width 200 + 10 left + 10 right = 220
    assert_eq!(res.boxes[div_id as usize].width, 220.0);
}

#[test]
fn border_box_includes_padding_in_width() {
    let (tree, ss, dom) =
        build("<div></div>", "div { width: 200px; padding: 10px; box-sizing: border-box }");
    let style_for = style_for_factory(ss, dom, &tree);
    let res = run_layout(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 400.0,
        },
        &CalcContext::default(),
        12.0,
    );
    let div_id = tree
        .iter_ids()
        .into_iter()
        .find(|&id| is_content_element(tree.get(id)))
        .unwrap();
    // box-sizing: border-box ⇒ width 200 includes the padding
    assert_eq!(res.boxes[div_id as usize].width, 200.0);
}

#[test]
fn block_stacking() {
    let (tree, ss, dom) = build("<div></div><div></div>", "div { width: 100px; height: 50px }");
    let style_for = style_for_factory(ss, dom, &tree);
    let res = run_layout(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 400.0,
        },
        &CalcContext::default(),
        12.0,
    );
    let divs: Vec<BoxId> = tree
        .iter_ids()
        .into_iter()
        .filter(|&id| is_content_element(tree.get(id)))
        .collect();
    assert_eq!(divs.len(), 2);
    // Second div sits below the first.
    assert_eq!(res.boxes[divs[0] as usize].y, 0.0);
    assert_eq!(res.boxes[divs[1] as usize].y, 50.0);
}

#[test]
fn flex_row_distributes_horizontally() {
    let (tree, ss, dom) = build(
        "<div><span></span><span></span></div>",
        "div { display: flex; width: 600px; height: 100px } \
             span { display: block; width: 100px; height: 100px }",
    );
    let style_for = style_for_factory(ss, dom, &tree);
    let res = run_layout(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 400.0,
        },
        &CalcContext::default(),
        12.0,
    );
    let elements: Vec<BoxId> = tree
        .iter_ids()
        .into_iter()
        .filter(|&id| is_content_element(tree.get(id)))
        .collect();
    // 1 div + 2 spans
    assert_eq!(elements.len(), 3);
    // Spans are children of the flex container, side by side.
    let span_xs: Vec<f32> = elements[1..]
        .iter()
        .map(|&id| res.boxes[id as usize].x)
        .collect();
    // Both spans have x ≥ 0 and their xs differ (one to the right
    // of the other).
    assert!(span_xs.iter().all(|&x| x >= 0.0));
    assert_ne!(span_xs[0], span_xs[1]);
}

fn lay_out(html: &'static str, css: &'static str) -> (BoxTree, LayoutResult) {
    let (tree, ss, dom) = build(html, css);
    let style_for = style_for_factory(ss, dom, &tree);
    let res = run_layout(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 800.0,
        },
        &CalcContext::default(),
        12.0,
    );
    (tree, res)
}

fn box_of(tree: &BoxTree, res: &LayoutResult, dom_tag: &str) -> LayoutBox {
    let id = tree
        .iter_ids()
        .into_iter()
        .find(|&id| tree.get(id).tag.as_deref() == Some(dom_tag))
        .unwrap_or_else(|| panic!("no {dom_tag}"));
    res.boxes[id as usize]
}

/// `(y, x of the first piece)` of every line, top down.
fn line_starts(res: &LayoutResult) -> Vec<(f32, f32)> {
    res.lines
        .iter()
        .filter(|l| !l.pieces.is_empty())
        .map(|l| (l.y, l.pieces[0].x))
        .collect()
}

#[test]
fn test_lines_beside_a_float_start_after_it_and_lines_below_it_at_the_edge() {
    let (_, res) = lay_out(
        "<div><section></section><p>aaaa bbbb cccc dddd eeee ffff gggg hhhh iiii jjjj kkkk \
             llll mmmm nnnn oooo pppp qqqq rrrr ssss tttt</p></div>",
        "div { width: 200px } section { float: left; width: 100px; height: 40px }",
    );
    let starts = line_starts(&res);
    assert!(starts.len() > 3, "{starts:?}");
    for &(y, x) in &starts {
        if y + 14.4 <= 40.0 + 1e-3 {
            assert!(x >= 100.0 - 1e-3, "beside the float: {starts:?}");
        }
    }
    assert!(
        starts
            .iter()
            .any(|&(y, x)| y >= 40.0 - 1e-3 && x.abs() < 1e-3),
        "{starts:?}"
    );
}

#[test]
fn test_a_float_is_laid_out_beside_the_flow_not_in_it() {
    let (tree, res) = lay_out(
        "<section></section><p>x</p>",
        "section { float: right; width: 100px; height: 40px }",
    );
    let f = box_of(&tree, &res, "section");
    assert_eq!((f.x, f.y, f.width), (500.0, 0.0, 100.0));
    // The paragraph is not pushed below the float.
    assert_eq!(box_of(&tree, &res, "p").y, 0.0);
}

#[test]
fn test_an_inline_block_is_one_box_of_its_size_in_the_line() {
    let (tree, res) = lay_out(
        "<p>ab <span>in</span> cd</p>",
        "span { display: inline-block; width: 50px; height: 20px; margin-left: 4px }",
    );
    let b = box_of(&tree, &res, "span");
    assert_eq!((b.width, b.height), (50.0, 20.0));
    // "ab " is 18 px at half an em of 12 px, then the 4 px margin.
    assert!((b.x - 22.0).abs() < 1e-3, "{b:?}");
    let line = res
        .lines
        .iter()
        .find(|l| l.pieces.iter().any(|p| p.text.contains("ab")))
        .unwrap();
    let cd = line.pieces.iter().find(|p| p.text.contains("cd")).unwrap();
    assert!((cd.x - 72.0).abs() < 1e-3, "{line:?}");
    // Its baseline is its last line's: the text inside sits on the line's.
    let inside = res
        .lines
        .iter()
        .find(|l| l.pieces.iter().any(|p| p.text == "in"))
        .unwrap();
    assert!(((inside.y + inside.baseline) - (line.y + line.baseline)).abs() < 1e-3);
    assert!(res.hosted.contains_key(
        &tree
            .iter_ids()
            .into_iter()
            .find(|&i| tree.get(i).tag.as_deref() == Some("span"))
            .unwrap()
    ));
}

#[test]
fn test_an_inline_block_without_a_width_shrinks_to_fit_its_content() {
    let (tree, res) = lay_out("<p><span>abcd</span></p>", "span { display: inline-block }");
    assert!((box_of(&tree, &res, "span").width - 24.0).abs() < 1e-3);
}

#[test]
fn test_the_edges_of_an_inline_element_move_the_text_after_them() {
    let (tree, res) = lay_out(
        "<p>ab <em>cd</em> ef</p>",
        "em { padding: 0 5px; border-left: 2px solid; margin-right: 3px }",
    );
    let line = &res.lines[0];
    let cd = line.pieces.iter().find(|p| p.text == "cd").unwrap();
    assert!((cd.x - (18.0 + 7.0)).abs() < 1e-3, "{line:?}");
    let ef = line.pieces.iter().find(|p| p.text.contains("ef")).unwrap();
    assert!((ef.x - (18.0 + 7.0 + 12.0 + 8.0)).abs() < 1e-3, "{line:?}");
    let frag = line.boxes.iter().find(|f| f.width > 0.0).unwrap();
    assert!(frag.first && frag.last);
    assert!((frag.x - 18.0).abs() < 1e-3 && (frag.width - 24.0).abs() < 1e-3, "{frag:?}");
    let em = box_of(&tree, &res, "em");
    assert!((em.width - 24.0).abs() < 1e-3, "{em:?}");
}

#[test]
fn test_a_multi_column_box_is_cut_into_balanced_columns() {
    let (tree, res) = lay_out(
        "<div>aaaa bbbb cccc dddd eeee ffff gggg hhhh</div><p>after</p>",
        "div { column-count: 2; column-gap: 20px; width: 220px }",
    );
    // Columns of 100 px: three words a line, eight words on three lines,
    // two in the first column and one in the second.
    let xs: Vec<f32> = res
        .lines
        .iter()
        .filter(|l| l.block != box_of_id(&tree, "p"))
        .map(|l| l.pieces[0].x)
        .collect();
    assert_eq!(xs.iter().filter(|x| x.abs() < 1e-3).count(), 2, "{:?}", res.lines);
    assert_eq!(xs.iter().filter(|x| (*x - 120.0).abs() < 1e-3).count(), 1, "{:?}", res.lines);
    let div = box_of(&tree, &res, "div");
    assert!((div.height - 28.8).abs() < 1e-2, "two lines tall: {div:?}");
    assert!((box_of(&tree, &res, "p").y - 28.8).abs() < 1e-2);
}

fn box_of_id(tree: &BoxTree, tag: &str) -> BoxId {
    tree.iter_ids()
        .into_iter()
        .find(|&id| tree.get(id).tag.as_deref() == Some(tag))
        .unwrap()
}

#[test]
fn test_a_sticky_box_moves_in_to_its_inset_and_no_further_than_its_parent() {
    let (tree, res) = lay_out(
        "<section><div>x</div></section>",
        "section { height: 100px } div { position: sticky; top: 30px; height: 20px }",
    );
    assert_eq!(box_of(&tree, &res, "div").y, 30.0);
    let (tree, res) = lay_out(
        "<section><div>x</div></section>",
        "section { height: 50px } div { position: sticky; top: 300px; height: 20px }",
    );
    assert_eq!(box_of(&tree, &res, "div").y, 30.0);
}

#[test]
fn test_vertical_margins_of_siblings_and_of_a_first_child_collapse() {
    let (tree, res) = lay_out(
        "<div><p>a</p><section>b</section></div>",
        "div { margin-top: 40px } p { margin-top: 10px; margin-bottom: 30px; height: 10px } \
             section { margin-top: 20px }",
    );
    assert_eq!(box_of(&tree, &res, "div").y, 40.0);
    assert_eq!(box_of(&tree, &res, "p").y, 40.0);
    assert_eq!(box_of(&tree, &res, "section").y, 80.0);
}

#[test]
fn test_collapsed_cell_borders_take_half_their_width_on_each_side() {
    let (tree, res) = lay_out(
        "<table><tr><td>a</td><td>b</td></tr></table>",
        "table { border-collapse: collapse } td { border: 4px solid; padding: 0 }",
    );
    let tds: Vec<BoxId> = tree
        .iter_ids()
        .into_iter()
        .filter(|&id| tree.get(id).tag.as_deref() == Some("td"))
        .collect();
    let (a, b) = (res.boxes[tds[0] as usize], res.boxes[tds[1] as usize]);
    // Each cell: 6 px of text and 2 px of border either side.
    assert!((a.width - 10.0).abs() < 1e-3, "{a:?}");
    assert!((b.x - (a.x + a.width)).abs() < 1e-3);
    assert!(res.collapsed.contains_key(&tds[0]));
    assert!(res.collapsed[&tds[0]].outer[3] && !res.collapsed[&tds[0]].outer[1]);
}

#[test]
fn test_border_spacing_is_between_the_cells_and_around_them() {
    let (tree, res) = lay_out(
        "<table><tr><td>a</td><td>b</td></tr></table>",
        "table { border-spacing: 5px 3px } td { padding: 0 }",
    );
    let tds: Vec<BoxId> = tree
        .iter_ids()
        .into_iter()
        .filter(|&id| tree.get(id).tag.as_deref() == Some("td"))
        .collect();
    let (a, b) = (res.boxes[tds[0] as usize], res.boxes[tds[1] as usize]);
    let t = box_of(&tree, &res, "table");
    assert!((a.x - t.x - 5.0).abs() < 1e-3 && (a.y - t.y - 3.0).abs() < 1e-3, "{a:?} {t:?}");
    assert!((b.x - (a.x + a.width) - 5.0).abs() < 1e-3);
}

#[test]
fn test_an_inline_image_is_placed_in_its_line_at_its_size() {
    let (tree, ss, dom) = build("<p>ab <img width='30' height='40'> cd</p>", "");
    let style_for = style_for_factory(ss, dom, &tree);
    let natural = |_: BoxId| Some((15.0, 20.0));
    let hooks = ContentHooks {
        natural_size: &natural,
        before: &|_| None,
        after: &|_| None,
    };
    let res = run_layout_with(
        &tree,
        style_for,
        Size {
            width: 600.0,
            height: 800.0,
        },
        &CalcContext::default(),
        12.0,
        &approximate_advance,
        &hooks,
    );
    let img = res.boxes[box_of_id(&tree, "img") as usize];
    assert_eq!((img.x, img.width, img.height), (18.0, 30.0, 40.0));
    let line = &res.lines[0];
    // The image's bottom is on the baseline, which is 40 px down.
    assert!((img.y + img.height - (line.y + line.baseline)).abs() < 1e-3, "{img:?} {line:?}");
    assert!(line.height >= 40.0);
}
