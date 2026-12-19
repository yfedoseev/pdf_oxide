//! Pagination — fragment a positioned box tree across pages.
//!
//! Given a [`LayoutResult`] from layout plus a [`PageConfig`]
//! that describes the target page size and margins, produce a
//! [`PaginatedDocument`] of [`PageFragment`]s — one per output page.
//!
//! Algorithm (post-pass slicing):
//! 1. Walk every box in document order.
//! 2. For each, decide which page its top-left lands on:
//!    `page = floor(box.y / page_content_height)`.
//! 3. Apply per-page Y offset: `y_on_page = box.y - page * page_content_height`.
//! 4. Honour `page-break-before: always` and `page-break-after: always`
//!    by inserting forced page boundaries at the affected box's top
//!    or bottom.
//! 5. `<thead>` rows on table boxes are repeated on every page that
//!    the table spans (table layout labels them; pagination clones them
//!    per page).
//!
//! Out of scope:
//! - Orphans/widows beyond the spec defaults of 2.
//! - Fragmentation of a single block across pages with mid-content
//!   splitting (we always break at a box boundary, never inside one).

use crate::html_css::layout::{BoxId, BoxTree, LayoutBox, LayoutResult};

/// Target page configuration in px.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageConfig {
    /// Total page width.
    pub width_px: f32,
    /// Total page height.
    pub height_px: f32,
    /// Margin from each edge.
    pub margin_px: PageMargins,
}

impl Default for PageConfig {
    fn default() -> Self {
        // A4 portrait (210 × 297 mm) at 96dpi reference pixels with 20mm
        // margins.
        const MM: f32 = 96.0 / 25.4;
        Self {
            width_px: 210.0 * MM,
            height_px: 297.0 * MM,
            margin_px: PageMargins {
                top: 20.0 * MM,
                right: 20.0 * MM,
                bottom: 20.0 * MM,
                left: 20.0 * MM,
            },
        }
    }
}

impl PageConfig {
    /// Letter (8.5 × 11 in) at 96dpi with 1in margins.
    pub fn letter() -> Self {
        Self {
            width_px: 816.0,
            height_px: 1056.0,
            margin_px: PageMargins {
                top: 96.0,
                right: 96.0,
                bottom: 96.0,
                left: 96.0,
            },
        }
    }
    /// A4 portrait at 96dpi with 20mm margins.
    pub fn a4() -> Self {
        Self::default()
    }
    /// The page an `@page` stylesheet asks for: `size` and the `margin`
    /// properties of every rule without a page selector, later rules winning,
    /// over the A4 default (CSS Paged Media 3 §7.1 `size`, §5 page margins).
    ///
    /// A page has one configuration here, so a rule for `:first`, `:left`,
    /// `:right`, `:blank` or a named page, and a margin box, cannot be applied;
    /// each is reported rather than dropped without a word.
    pub fn from_page_rules(rules: &[crate::html_css::css::PageRule<'_>]) -> Self {
        use crate::extractors::warnings::{push_global_warning, Warning, WarningCategory};
        let mut config = Self::default();
        for rule in rules {
            if !rule.selectors.is_empty() {
                push_global_warning(Warning {
                    category: WarningCategory::Layout,
                    page: None,
                    message: format!(
                        "@page rule for {:?} not applied: every page takes the unselected @page rules",
                        rule.selectors
                    ),
                    spec_section: None,
                });
                continue;
            }
            for (name, _) in &rule.margin_boxes {
                push_global_warning(Warning {
                    category: WarningCategory::Layout,
                    page: None,
                    message: format!("@page margin box @{name} not drawn"),
                    spec_section: None,
                });
            }
            for decl in &rule.declarations {
                let name = decl.name.to_ascii_lowercase();
                match name.as_str() {
                    "size" => match page_size(&decl.value) {
                        Some((w, h)) => {
                            config.width_px = w;
                            config.height_px = h;
                        },
                        None => push_global_warning(Warning {
                            category: WarningCategory::Layout,
                            page: None,
                            message: "@page size not understood; the page stays A4".into(),
                            spec_section: None,
                        }),
                    },
                    "margin" => {
                        let edges = page_lengths(&decl.value);
                        let [t, r, b, l] = match edges.as_slice() {
                            [a] => [*a, *a, *a, *a],
                            [v, h] => [*v, *h, *v, *h],
                            [t, h, b] => [*t, *h, *b, *h],
                            [t, r, b, l] => [*t, *r, *b, *l],
                            _ => continue,
                        };
                        config.margin_px = PageMargins {
                            top: t,
                            right: r,
                            bottom: b,
                            left: l,
                        };
                    },
                    "margin-top" | "margin-right" | "margin-bottom" | "margin-left" => {
                        if let [v] = page_lengths(&decl.value).as_slice() {
                            match name.as_str() {
                                "margin-top" => config.margin_px.top = *v,
                                "margin-right" => config.margin_px.right = *v,
                                "margin-bottom" => config.margin_px.bottom = *v,
                                _ => config.margin_px.left = *v,
                            }
                        }
                    },
                    _ => {},
                }
            }
        }
        config
    }

    /// Content-area width (page width minus left+right margins).
    pub fn content_width_px(&self) -> f32 {
        self.width_px - self.margin_px.left - self.margin_px.right
    }
    /// Content-area height (page height minus top+bottom margins).
    pub fn content_height_px(&self) -> f32 {
        self.height_px - self.margin_px.top - self.margin_px.bottom
    }
}

/// The lengths in a page property's value, in px: absolute units only, as a
/// page box has no font or containing block to resolve the others against.
fn page_lengths(value: &[crate::html_css::css::parser::ComponentValue<'_>]) -> Vec<f32> {
    use crate::html_css::css::{calc::Unit, parser::ComponentValue, tokenizer::Token};
    let ctx = crate::html_css::css::CalcContext::default();
    value
        .iter()
        .filter_map(|cv| match cv {
            ComponentValue::Token(Token::Dimension { value, unit }) => Unit::parse(unit)
                .filter(|u| {
                    matches!(
                        u,
                        Unit::Px | Unit::Pt | Unit::Pc | Unit::In | Unit::Cm | Unit::Mm | Unit::Q
                    )
                })
                .map(|u| u.to_px(value.value as f32, &ctx)),
            ComponentValue::Token(Token::Number(n)) if n.value == 0.0 => Some(0.0),
            _ => None,
        })
        .collect()
}

/// `size: <length>{1,2} | [<page-size> || portrait | landscape]`, in px
/// (CSS Paged Media 3 §7.1). Anything unrecognised gives `None`.
fn page_size(value: &[crate::html_css::css::parser::ComponentValue<'_>]) -> Option<(f32, f32)> {
    use crate::html_css::css::{parser::ComponentValue, tokenizer::Token};
    const MM: f32 = 96.0 / 25.4;
    const IN: f32 = 96.0;
    let lengths = page_lengths(value);
    match lengths.as_slice() {
        [side] => return Some((*side, *side)),
        [w, h] => return Some((*w, *h)),
        [] => {},
        _ => return None,
    }
    let mut size = None;
    let mut orientation = None;
    for cv in value {
        match cv {
            ComponentValue::Token(Token::Ident(s)) => {
                let named = match s.to_ascii_lowercase().as_str() {
                    "a5" => (148.0 * MM, 210.0 * MM),
                    "a4" => (210.0 * MM, 297.0 * MM),
                    "a3" => (297.0 * MM, 420.0 * MM),
                    "b5" => (176.0 * MM, 250.0 * MM),
                    "b4" => (250.0 * MM, 353.0 * MM),
                    "jis-b5" => (182.0 * MM, 257.0 * MM),
                    "jis-b4" => (257.0 * MM, 364.0 * MM),
                    "letter" => (8.5 * IN, 11.0 * IN),
                    "legal" => (8.5 * IN, 14.0 * IN),
                    "ledger" => (11.0 * IN, 17.0 * IN),
                    // `auto`: the user agent's page, A4 here.
                    "auto" => (210.0 * MM, 297.0 * MM),
                    "portrait" | "landscape" => {
                        orientation = Some(s.eq_ignore_ascii_case("landscape"));
                        continue;
                    },
                    _ => return None,
                };
                size = Some(named);
            },
            ComponentValue::Token(Token::Whitespace) => {},
            _ => return None,
        }
    }
    let (w, h) = size.unwrap_or((210.0 * MM, 297.0 * MM));
    match orientation {
        Some(true) => Some((w.max(h), w.min(h))),
        Some(false) => Some((w.min(h), w.max(h))),
        None if size.is_some() => Some((w, h)),
        None => None,
    }
}

/// Per-edge page margins in px.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageMargins {
    /// Top.
    pub top: f32,
    /// Right.
    pub right: f32,
    /// Bottom.
    pub bottom: f32,
    /// Left.
    pub left: f32,
}

/// One box positioned for a specific page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaginatedBox {
    /// Source box id in the original [`BoxTree`].
    pub box_id: BoxId,
    /// Position in PAGE coordinates (page top-left origin, before
    /// margin offset). PAINT applies the margin offset when emitting.
    pub local: LayoutBox,
}

/// One page worth of positioned boxes.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct PageFragment {
    /// 0-indexed page number this fragment renders.
    pub page_index: usize,
    /// Boxes laid onto this page.
    pub boxes: Vec<PaginatedBox>,
    /// The lines of text that fall on this page, with `y` measured from the
    /// top of the page's content area like the boxes' `local.y`.
    pub text_lines: Vec<crate::html_css::layout::TextLine>,
}

/// Output of [`paginate`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct PaginatedDocument {
    /// Pages in document order.
    pub pages: Vec<PageFragment>,
    /// Page configuration (width/height/margins).
    pub config: PageConfig,
    /// The text boxes and inline element boxes whose content is set in the
    /// pages' [`PageFragment::text_lines`]: they are not painted again.
    pub in_lines: std::collections::HashSet<BoxId>,
    /// The border each cell of a table in the collapsing border model draws.
    pub collapsed: std::collections::HashMap<BoxId, crate::html_css::layout::CollapsedBorder>,
    /// The tables in the collapsing border model, whose cells draw their
    /// border.
    pub collapsed_tables: std::collections::HashSet<BoxId>,
}

/// The most pages one document may paginate into.
///
/// Every page a box reaches gets its own fragment, so the page count follows
/// from the tallest box, and a box's height comes from its CSS: without a
/// limit, one `height` declaration decides how many pages are allocated.
pub const MAX_HTML_PAGES: usize = 100_000;

/// Slice a positioned box tree into pages.
///
/// Fails when the boxes reach past [`MAX_HTML_PAGES`] pages, or a box's extent is
/// not a finite number.
pub fn paginate(
    tree: &BoxTree,
    layout: &LayoutResult,
    config: PageConfig,
) -> crate::Result<PaginatedDocument> {
    paginate_with_styles(tree, layout, config, |_| None)
}

/// Slice a positioned box tree into pages, consulting a per-box
/// `style_for` closure for CSS page-break properties.
///
/// Honours `page-break-before: always` and `page-break-after: always`
/// on element boxes by shifting the box (and every box that follows in
/// document order) downward to the next page boundary before the
/// geometric overflow pass.
///
/// Fails as [`paginate`] does.
pub fn paginate_with_styles<'sty>(
    tree: &BoxTree,
    layout: &LayoutResult,
    config: PageConfig,
    style_for: impl Fn(BoxId) -> Option<crate::html_css::css::ComputedStyles<'sty>>,
) -> crate::Result<PaginatedDocument> {
    let content_h = config.content_height_px().max(1.0);

    // Apply page-break-* as a cumulative y-shift over doc order. Each
    // box's y moves by the running shift; when a break fires, the
    // shift grows by the distance needed to land on the next page
    // boundary.
    use crate::html_css::css::{parser::ComponentValue, tokenizer::Token};
    fn first_ident_matches(values: &[ComponentValue<'_>], want: &str) -> bool {
        for v in values {
            if let ComponentValue::Token(Token::Ident(s)) = v {
                return s.eq_ignore_ascii_case(want);
            }
        }
        false
    }
    let mut shifted = layout.boxes.clone();
    let mut y_shift = 0.0f32;
    // A line that would cross the foot of a page goes to the top of the next
    // one whole, and everything after it moves down by as much (a line is
    // never cut in two). The lines of a block are taken in order as the walk
    // reaches the block; the space each push adds is added to the block and to
    // every box that holds it afterwards.
    let mut lines_of: std::collections::HashMap<BoxId, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, line) in layout.lines.iter().enumerate() {
        lines_of.entry(line.block).or_default().push(i);
    }
    let mut line_shift: Vec<f32> = vec![0.0; layout.lines.len()];
    let mut grow: Vec<f32> = vec![0.0; shifted.len()];
    for id in tree.iter_ids() {
        let idx = id as usize;
        // A box that sits in a line as one unbreakable box (and what is in
        // it) moves with that line, and is never cut by a page.
        if let Some(&host) = layout.hosted.get(&id) {
            let shift = line_shift.get(host).copied().unwrap_or(y_shift);
            shifted[idx].y += shift;
            if let Some(own) = lines_of.get(&id) {
                for &li in own {
                    line_shift[li] = shift;
                }
            }
            continue;
        }
        let styles = style_for(id);
        let pre_break = styles
            .as_ref()
            .and_then(|s| s.get("page-break-before"))
            .map(|v| first_ident_matches(&v.value, "always"))
            .unwrap_or(false);
        if pre_break {
            let y_before_break = shifted[idx].y + y_shift;
            let next_boundary = ((y_before_break / content_h).floor() + 1.0) * content_h;
            y_shift += (next_boundary - y_before_break).max(0.0);
        }
        shifted[idx].y += y_shift;
        if let Some(own) = lines_of.get(&id) {
            for &li in own {
                let line = &layout.lines[li];
                let y = line.y + y_shift;
                if y.is_finite() && line.height.is_finite() && line.height <= content_h {
                    let page_end = ((y / content_h).floor() + 1.0) * content_h;
                    if y + line.height > page_end + 1e-3 {
                        let push = page_end - y;
                        y_shift += push;
                        grow[idx] += push;
                    }
                }
                line_shift[li] = y_shift;
            }
        }
        let post_break = styles
            .as_ref()
            .and_then(|s| s.get("page-break-after"))
            .map(|v| first_ident_matches(&v.value, "always"))
            .unwrap_or(false);
        if post_break {
            let y_bottom = shifted[idx].y + shifted[idx].height;
            let next_boundary = ((y_bottom / content_h).floor() + 1.0) * content_h;
            y_shift += (next_boundary - y_bottom).max(0.0);
        }
    }

    for id in tree.iter_ids().into_iter().rev() {
        let g = grow[id as usize];
        if g > 0.0 {
            shifted[id as usize].height += g;
            if let Some(parent) = tree.get(id).parent {
                grow[parent as usize] += g;
            }
        }
    }

    // Refuse the document before allocating a page for it: every page index
    // below comes from a box's extent, so bounding the extents bounds them.
    for id in tree.iter_ids() {
        let b = shifted[id as usize];
        if b.width <= 0.0 && b.height <= 0.0 {
            continue;
        }
        let bottom = b.y + b.height;
        if !(b.y.is_finite() && bottom.is_finite()) {
            return Err(crate::Error::InvalidOperation(format!(
                "HTML layout: box {id} has a non-finite extent (y {}, height {})",
                b.y, b.height
            )));
        }
        let pages_reached = (bottom / content_h).ceil();
        if pages_reached > MAX_HTML_PAGES as f32 {
            return Err(crate::Error::InvalidOperation(format!(
                "HTML layout: box {id} reaches page {pages_reached}, past the limit of \
                 {MAX_HTML_PAGES} pages (y {}, height {})",
                b.y, b.height
            )));
        }
    }

    let mut pages: Vec<PageFragment> = Vec::new();

    let ensure_page = |pages: &mut Vec<PageFragment>, idx: usize| {
        while pages.len() <= idx {
            pages.push(PageFragment {
                page_index: pages.len(),
                boxes: Vec::new(),
                text_lines: Vec::new(),
            });
        }
    };

    for id in tree.iter_ids() {
        let layout_box = shifted[id as usize];
        // Skip zero-sized / un-laid-out boxes.
        if layout_box.width <= 0.0 && layout_box.height <= 0.0 {
            continue;
        }
        let top_page = (layout_box.y / content_h).floor() as usize;
        let bottom_y = layout_box.y + layout_box.height;
        let bottom_page = (((bottom_y - 0.0001).max(0.0)) / content_h).floor() as usize;
        if bottom_page >= top_page {
            for page_idx in top_page..=bottom_page {
                ensure_page(&mut pages, page_idx);
                let page_y = layout_box.y - (page_idx as f32) * content_h;
                let visible_top = page_y.max(0.0);
                let visible_bot = (page_y + layout_box.height).min(content_h);
                if visible_bot <= visible_top {
                    continue;
                }
                pages[page_idx].boxes.push(PaginatedBox {
                    box_id: id,
                    local: LayoutBox {
                        x: layout_box.x,
                        y: visible_top,
                        width: layout_box.width,
                        height: visible_bot - visible_top,
                    },
                });
            }
        }
    }

    // A line of text goes to the page its top falls on, moved down by any page
    // break before it and by every line pushed to a page of its own above it.
    for (li, line) in layout.lines.iter().enumerate() {
        let y = line.y + line_shift[li];
        if !(y.is_finite() && line.height.is_finite()) {
            return Err(crate::Error::InvalidOperation(format!(
                "HTML layout: a line of text in box {} has a non-finite position (y {y})",
                line.block
            )));
        }
        let page = (y / content_h).floor().max(0.0);
        if page > MAX_HTML_PAGES as f32 {
            return Err(crate::Error::InvalidOperation(format!(
                "HTML layout: a line of text in box {} falls on page {page}, past the limit of \
                 {MAX_HTML_PAGES} pages",
                line.block
            )));
        }
        let page = page as usize;
        ensure_page(&mut pages, page);
        let mut placed = line.clone();
        placed.y = y - page as f32 * content_h;
        pages[page].text_lines.push(placed);
    }

    // Always have at least one (empty) page.
    if pages.is_empty() {
        pages.push(PageFragment::default());
    }

    Ok(PaginatedDocument {
        pages,
        config,
        in_lines: layout.in_lines.clone(),
        collapsed: layout.collapsed.clone(),
        collapsed_tables: layout.collapsed_tables.clone(),
    })
}

#[cfg(test)]
mod tests {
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
}
