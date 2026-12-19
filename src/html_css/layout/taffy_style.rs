//! ComputedStyles → `taffy::Style` conversion.
//!
//! Layout delegates block, flex, and grid layout to taffy
//! (Dioxus, MIT). Inline formatting stays ours — taffy's
//! "leaf" nodes call back into a measurement closure for inline-level
//! content.
//!
//! This module owns the conversion from a [`ComputedStyles`] (the
//! cascade's output) plus a [`CalcContext`] (the unit-resolution context) to
//! a single [`taffy::Style`] suitable for a node in a TaffyTree.
//! The runner (`run_layout`, in this file) builds the
//! TaffyTree mirroring the [`BoxTree`] and runs `compute_layout`.

use taffy::prelude::*;
use taffy::style::Style as TaffyStyle;

use crate::html_css::css::{parse_property, CalcContext, ComputedStyles, Length, Unit, Value};

use super::borders::{border_sides, BorderSide};
use super::box_tree::{BoxId, BoxKind, BoxNode, BoxTree, DisplayInside, DisplayOutside};
use super::inline::{TextAlign, WhiteSpace};
use super::text_flow::{self, Exclusion, FlowItem, FlowOptions, FlowRun, Measure};
use crate::html_css::css::parser::ComponentValue;
use crate::html_css::css::tokenizer::Token;

/// The style every box starts from: Taffy's default, positioned `relative`
/// with no insets. Taffy then places an absolute box against its parent, and
/// `containing_block_shift` moves it once to its real containing block. With
/// Taffy's own `static` default an absolute box would already sit against the
/// nearest positioned ancestor, and the shift would move it twice. Every box,
/// the synthetic ones (anonymous blocks, a multi-column flow) included, starts
/// here.
fn base_style() -> TaffyStyle {
    TaffyStyle {
        position: Position::Relative,
        ..TaffyStyle::DEFAULT
    }
}

/// Convert one [`ComputedStyles`] to a [`taffy::Style`].
///
/// Coverage targets the supported surface — block / flex / grid
/// containers with widths, paddings, margins, gaps, flex-* properties,
/// grid templates. Properties not yet typed by the property parsers fall back to taffy
/// defaults, which is the right behaviour for "unsupported style ignored".
pub fn style_to_taffy(
    styles: &ComputedStyles<'_>,
    ctx: &CalcContext,
    outside: DisplayOutside,
    inside: DisplayInside,
) -> TaffyStyle {
    let mut s = base_style();
    s.display = match inside {
        DisplayInside::Flex => Display::Flex,
        DisplayInside::Grid | DisplayInside::Table => Display::Grid,
        DisplayInside::None => Display::None,
        // A box that establishes a block formatting context of its own keeps
        // clear of the floats around it (CSS 2.1 §9.5). An inline block is
        // laid out as the root of a tree of its own.
        DisplayInside::FlowRoot => Display::FlowRoot,
        // Block + Flow / InlineBlock / Contents map to Block.
        _ => Display::Block,
    };

    s.box_sizing = match get_keyword(styles, "box-sizing").as_deref() {
        Some("border-box") => BoxSizing::BorderBox,
        _ => BoxSizing::ContentBox,
    };

    s.size = Size {
        width: dimension(styles, "width", ctx, true),
        height: dimension(styles, "height", ctx, false),
    };
    s.min_size = Size {
        width: size_bound(styles, "min-width", ctx, true),
        height: size_bound(styles, "min-height", ctx, false),
    };
    s.max_size = Size {
        width: size_bound(styles, "max-width", ctx, true),
        height: size_bound(styles, "max-height", ctx, false),
    };

    let padding_sides = box_shorthand_sides(styles, "padding", ctx);
    s.padding = Rect {
        left: length_percent(styles, "padding-left", ctx).or_else_default(padding_sides[3]),
        right: length_percent(styles, "padding-right", ctx).or_else_default(padding_sides[1]),
        top: length_percent(styles, "padding-top", ctx).or_else_default(padding_sides[0]),
        bottom: length_percent(styles, "padding-bottom", ctx).or_else_default(padding_sides[2]),
    };
    // The border widths from every border shorthand and longhand; a side
    // whose style is `none` has none (CSS Backgrounds 3 §3.3).
    let borders = border_sides(styles, ctx);
    s.border = Rect {
        top: LengthPercentage::length(borders[0].width),
        right: LengthPercentage::length(borders[1].width),
        bottom: LengthPercentage::length(borders[2].width),
        left: LengthPercentage::length(borders[3].width),
    };
    let margin_sides = box_shorthand_sides_auto(styles, "margin", ctx);
    s.margin = Rect {
        left: length_percent_auto(styles, "margin-left", ctx).or_else_default(margin_sides[3]),
        right: length_percent_auto(styles, "margin-right", ctx).or_else_default(margin_sides[1]),
        top: length_percent_auto(styles, "margin-top", ctx).or_else_default(margin_sides[0]),
        bottom: length_percent_auto(styles, "margin-bottom", ctx).or_else_default(margin_sides[2]),
    };

    // Flex container properties.
    if matches!(inside, DisplayInside::Flex) {
        s.flex_direction = match get_keyword(styles, "flex-direction").as_deref() {
            Some("row-reverse") => FlexDirection::RowReverse,
            Some("column") => FlexDirection::Column,
            Some("column-reverse") => FlexDirection::ColumnReverse,
            _ => FlexDirection::Row,
        };
        s.flex_wrap = match get_keyword(styles, "flex-wrap").as_deref() {
            Some("wrap") => FlexWrap::Wrap,
            Some("wrap-reverse") => FlexWrap::WrapReverse,
            _ => FlexWrap::NoWrap,
        };
        s.justify_content =
            align_content_keyword(styles, "justify-content").unwrap_or(AlignContent::NORMAL);
        s.align_items = align_items_keyword(styles, "align-items").unwrap_or(AlignItems::NORMAL);
        s.align_content =
            align_content_keyword(styles, "align-content").unwrap_or(AlignContent::NORMAL);
    }

    // Cross-cutting align/gap properties.
    s.gap = Size {
        width: length_percent(styles, "column-gap", ctx).or_else_default(None),
        height: length_percent(styles, "row-gap", ctx).or_else_default(None),
    };

    // Flex-item properties (applied even on non-flex parents — taffy
    // ignores them outside flex contexts).
    s.flex_grow = number(styles, "flex-grow").unwrap_or(0.0);
    s.flex_shrink = number(styles, "flex-shrink").unwrap_or(1.0);
    s.flex_basis = match length_value(styles, "flex-basis", ctx) {
        Some(v) => v.to_dimension(),
        None => Dimension::auto(),
    };

    // Positioned layout (CSS Positioned Layout 3): a box that is `absolute`
    // or `fixed` is out of flow and placed by its insets, any other is
    // placed by the flow and, if `relative`, moved by them.
    // The insets move a box only when it is positioned (CSS Positioned
    // Layout 3 §2: they have no effect on a `static` box).
    match first_ident(styles, "position").as_deref() {
        Some("absolute") => s.position = Position::Absolute,
        Some("fixed") => {
            warn_unsupported(
                "position: fixed is laid out as absolute, once against the first page; it is not \
                 repeated on every page"
                    .into(),
            );
            s.position = Position::Absolute;
        },
        Some("relative") => s.position = Position::Relative,
        // Every other box, static and sticky ones included, stays relative
        // with no insets, as `base_style` sets it. A sticky box is laid out
        // where the flow puts it, and moved by its insets after (see
        // `sticky_shift`).
        _ => {},
    }
    // Floats and clearance (CSS 2.1 §9.5): a box that is positioned
    // absolutely does not float (§9.7).
    if s.position != Position::Absolute {
        s.float = match super::floats::read_float(styles) {
            super::floats::FloatSide::Left => taffy::Float::Left,
            super::floats::FloatSide::Right => taffy::Float::Right,
            super::floats::FloatSide::None => taffy::Float::None,
        };
    }
    s.clear = match super::floats::read_clear(styles) {
        super::floats::Clear::Left => taffy::Clear::Left,
        super::floats::Clear::Right => taffy::Clear::Right,
        super::floats::Clear::Both => taffy::Clear::Both,
        super::floats::Clear::None => taffy::Clear::None,
    };
    // A box whose overflow is not visible establishes a block formatting
    // context (CSS 2.1 §9.4.1); it is not clipped when painted.
    if let Some(v) = first_ident(styles, "overflow") {
        let o = match v.as_str() {
            "hidden" => Some(taffy::Overflow::Hidden),
            "scroll" | "auto" => Some(taffy::Overflow::Scroll),
            _ => None,
        };
        if let Some(o) = o {
            s.overflow = taffy::Point { x: o, y: o };
            s.scrollbar_width = 0.0;
        }
    }
    if matches!(
        first_ident(styles, "position").as_deref(),
        Some("absolute" | "fixed" | "relative")
    ) {
        s.inset = Rect {
            left: inset(styles, "left", ctx),
            right: inset(styles, "right", ctx),
            top: inset(styles, "top", ctx),
            bottom: inset(styles, "bottom", ctx),
        };
    }

    // Grid container (CSS Grid 1): explicit and implicit tracks.
    if matches!(inside, DisplayInside::Grid) {
        s.grid_template_columns = grid_template(styles, "grid-template-columns", ctx);
        s.grid_template_rows = grid_template(styles, "grid-template-rows", ctx);
        s.grid_auto_columns = grid_auto_tracks(styles, "grid-auto-columns", ctx);
        s.grid_auto_rows = grid_auto_tracks(styles, "grid-auto-rows", ctx);
        s.grid_auto_flow = match (
            first_ident(styles, "grid-auto-flow").as_deref(),
            styles
                .get("grid-auto-flow")
                .is_some_and(|rv| format!("{:?}", rv.value).contains("dense")),
        ) {
            (Some("column"), true) => GridAutoFlow::ColumnDense,
            (Some("column"), false) => GridAutoFlow::Column,
            (_, true) => GridAutoFlow::RowDense,
            _ => GridAutoFlow::Row,
        };
        if styles.get("grid-template-areas").is_some() {
            warn_unsupported(
                "grid-template-areas is not laid out; items are placed by number".into(),
            );
        }
        s.justify_items =
            align_items_keyword(styles, "justify-items").unwrap_or(AlignItems::NORMAL);
        s.align_items = align_items_keyword(styles, "align-items").unwrap_or(AlignItems::NORMAL);
        s.justify_content =
            align_content_keyword(styles, "justify-content").unwrap_or(AlignContent::NORMAL);
        s.align_content =
            align_content_keyword(styles, "align-content").unwrap_or(AlignContent::NORMAL);
    }
    // Grid item placement and self alignment: ignored outside a grid or flex
    // container.
    s.grid_row = grid_axis(styles, "grid-row", "grid-row-start", "grid-row-end");
    s.grid_column = grid_axis(styles, "grid-column", "grid-column-start", "grid-column-end");
    if let Some(rv) = styles.get("grid-area") {
        let parts = placement_parts(&rv.value);
        match parts.as_slice() {
            [rs, cs, re, ce] => {
                if let (Some(rs), Some(cs), Some(re), Some(ce)) =
                    (grid_end(rs), grid_end(cs), grid_end(re), grid_end(ce))
                {
                    s.grid_row = taffy::geometry::Line { start: rs, end: re };
                    s.grid_column = taffy::geometry::Line { start: cs, end: ce };
                } else {
                    warn_unsupported("grid-area: a named area is not laid out".into());
                }
            },
            _ => warn_unsupported("grid-area: only the four-line form is laid out".into()),
        }
    }
    s.align_self = align_items_keyword(styles, "align-self");
    s.justify_self = align_items_keyword(styles, "justify-self");

    let _ = outside; // outside informs the box tree, not taffy.
    s
}

/// An inset (`top`, `right`, `bottom`, `left`): `auto` when absent.
fn inset(styles: &ComputedStyles<'_>, prop: &str, ctx: &CalcContext) -> LengthPercentageAuto {
    match length_percent_auto(styles, prop, ctx) {
        Maybe::Some(v) => v,
        Maybe::None => LengthPercentageAuto::auto(),
    }
}

// ─────────────────────────────────────────────────────────────────────
// Property → taffy primitive helpers
// ─────────────────────────────────────────────────────────────────────

fn dimension(
    styles: &ComputedStyles<'_>,
    prop: &str,
    ctx: &CalcContext,
    _width_axis: bool,
) -> Dimension {
    match length_value(styles, prop, ctx) {
        Some(v) => v.to_dimension(),
        None => Dimension::auto(),
    }
}

/// `min-*` / `max-*` sizes, which taffy types as `LengthPercentageAuto`
/// rather than the `Dimension` used for `width` / `height`.
fn size_bound(
    styles: &ComputedStyles<'_>,
    prop: &str,
    ctx: &CalcContext,
    _width_axis: bool,
) -> LengthPercentageAuto {
    match length_value(styles, prop, ctx) {
        Some(v) => v.to_size_bound(),
        None => LengthPercentageAuto::auto(),
    }
}

fn length_percent(
    styles: &ComputedStyles<'_>,
    prop: &str,
    ctx: &CalcContext,
) -> Maybe<LengthPercentage> {
    match length_value(styles, prop, ctx) {
        Some(LengthOrPercent::Length(px)) => Maybe::Some(LengthPercentage::length(px)),
        Some(LengthOrPercent::Percent(p)) => Maybe::Some(LengthPercentage::percent(p / 100.0)),
        None => Maybe::None,
    }
}

/// Tristate so a missing longhand can fall through to a shorthand-side
/// default without smashing zero on top of it.
enum Maybe<T> {
    Some(T),
    None,
}

impl Maybe<LengthPercentage> {
    fn or_else_default(self, fallback: Option<LengthPercentage>) -> LengthPercentage {
        match self {
            Maybe::Some(v) => v,
            Maybe::None => fallback.unwrap_or_else(|| LengthPercentage::length(0.0)),
        }
    }
}

impl Maybe<LengthPercentageAuto> {
    fn or_else_default(self, fallback: Option<LengthPercentageAuto>) -> LengthPercentageAuto {
        match self {
            Maybe::Some(v) => v,
            Maybe::None => fallback.unwrap_or_else(|| LengthPercentageAuto::length(0.0)),
        }
    }
}

/// Expand `padding`/`border-width`/etc. shorthand into per-side values.
/// CSS shorthand: 1 value = all four; 2 = (top/bottom, left/right);
/// 3 = (top, left/right, bottom); 4 = (top, right, bottom, left).
/// Returned in [top, right, bottom, left] order.
fn box_shorthand_sides(
    styles: &ComputedStyles<'_>,
    shorthand: &str,
    ctx: &CalcContext,
) -> [Option<LengthPercentage>; 4] {
    let Some(rv) = styles.get(shorthand) else {
        return [None, None, None, None];
    };
    let Ok(Value::List(items)) = parse_property(shorthand, &rv.value) else {
        return [None, None, None, None];
    };
    let lp = |v: &Value| -> Option<LengthPercentage> {
        if let Value::Length(l) = v {
            match l {
                Length::Dim {
                    value,
                    unit: Unit::Percent,
                } => Some(LengthPercentage::percent(*value / 100.0)),
                Length::Dim { value, unit } => {
                    Some(LengthPercentage::length(unit.to_px(*value, ctx)))
                },
                Length::Auto => None,
                Length::Calc { name, body } => Length::Calc {
                    name: name.clone(),
                    body: body.clone(),
                }
                .resolve(ctx)
                .map(LengthPercentage::length),
            }
        } else {
            None
        }
    };
    match items.len() {
        1 => {
            let a = lp(&items[0]);
            [a, a, a, a]
        },
        2 => {
            let (tb, lr) = (lp(&items[0]), lp(&items[1]));
            [tb, lr, tb, lr]
        },
        3 => [lp(&items[0]), lp(&items[1]), lp(&items[2]), lp(&items[1])],
        4 => [lp(&items[0]), lp(&items[1]), lp(&items[2]), lp(&items[3])],
        _ => [None, None, None, None],
    }
}

fn box_shorthand_sides_auto(
    styles: &ComputedStyles<'_>,
    shorthand: &str,
    ctx: &CalcContext,
) -> [Option<LengthPercentageAuto>; 4] {
    let Some(rv) = styles.get(shorthand) else {
        return [None, None, None, None];
    };
    let Ok(Value::List(items)) = parse_property(shorthand, &rv.value) else {
        return [None, None, None, None];
    };
    let lpa = |v: &Value| -> Option<LengthPercentageAuto> {
        if let Value::Length(l) = v {
            match l {
                Length::Dim {
                    value,
                    unit: Unit::Percent,
                } => Some(LengthPercentageAuto::percent(*value / 100.0)),
                Length::Dim { value, unit } => {
                    Some(LengthPercentageAuto::length(unit.to_px(*value, ctx)))
                },
                Length::Auto => Some(LengthPercentageAuto::auto()),
                Length::Calc { name, body } => Length::Calc {
                    name: name.clone(),
                    body: body.clone(),
                }
                .resolve(ctx)
                .map(LengthPercentageAuto::length),
            }
        } else {
            None
        }
    };
    match items.len() {
        1 => {
            let a = lpa(&items[0]);
            [a, a, a, a]
        },
        2 => {
            let (tb, lr) = (lpa(&items[0]), lpa(&items[1]));
            [tb, lr, tb, lr]
        },
        3 => [
            lpa(&items[0]),
            lpa(&items[1]),
            lpa(&items[2]),
            lpa(&items[1]),
        ],
        4 => [
            lpa(&items[0]),
            lpa(&items[1]),
            lpa(&items[2]),
            lpa(&items[3]),
        ],
        _ => [None, None, None, None],
    }
}

fn length_percent_auto(
    styles: &ComputedStyles<'_>,
    prop: &str,
    ctx: &CalcContext,
) -> Maybe<LengthPercentageAuto> {
    if is_auto(styles, prop) {
        return Maybe::Some(LengthPercentageAuto::auto());
    }
    match length_value(styles, prop, ctx) {
        Some(LengthOrPercent::Length(px)) => Maybe::Some(LengthPercentageAuto::length(px)),
        Some(LengthOrPercent::Percent(p)) => Maybe::Some(LengthPercentageAuto::percent(p / 100.0)),
        None => Maybe::None,
    }
}

fn is_auto(styles: &ComputedStyles<'_>, prop: &str) -> bool {
    matches!(get_keyword(styles, prop).as_deref(), Some("auto"))
        || matches!(
            styles
                .get(prop)
                .and_then(|rv| crate::html_css::css::parse_length(&rv.value, prop).ok()),
            Some(Length::Auto)
        )
}

#[derive(Clone, Copy)]
enum LengthOrPercent {
    Length(f32),
    Percent(f32),
}

impl LengthOrPercent {
    fn to_dimension(self) -> Dimension {
        match self {
            LengthOrPercent::Length(px) => Dimension::length(px),
            LengthOrPercent::Percent(p) => Dimension::percent(p / 100.0),
        }
    }

    fn to_size_bound(self) -> LengthPercentageAuto {
        match self {
            LengthOrPercent::Length(px) => LengthPercentageAuto::length(px),
            LengthOrPercent::Percent(p) => LengthPercentageAuto::percent(p / 100.0),
        }
    }
}

fn length_value(
    styles: &ComputedStyles<'_>,
    prop: &str,
    ctx: &CalcContext,
) -> Option<LengthOrPercent> {
    let rv = styles.get(prop)?;
    let parsed = crate::html_css::css::parse_length(&rv.value, prop).ok()?;
    match parsed {
        Length::Dim {
            value,
            unit: Unit::Percent,
        } => Some(LengthOrPercent::Percent(value)),
        Length::Dim { value, unit } => Some(LengthOrPercent::Length(unit.to_px(value, ctx))),
        Length::Auto => None,
        Length::Calc { name, body } => {
            // Re-evaluate calc here. Calc's resolve() handles this for
            // us when called via the typed Length API; we just need to
            // adapt back into a px f32.
            Length::Calc { name, body }
                .resolve(ctx)
                .map(LengthOrPercent::Length)
        },
    }
    // A length that is not a finite number (`1e39px` overflows f32) is an
    // invalid value, and the declaration is dropped rather than handed to
    // layout, where it would poison every position computed from it.
    .filter(|v| match v {
        LengthOrPercent::Length(px) => px.is_finite(),
        LengthOrPercent::Percent(p) => p.is_finite(),
    })
}

fn number(styles: &ComputedStyles<'_>, prop: &str) -> Option<f32> {
    match parse_property(prop, &styles.get(prop)?.value).ok()? {
        Value::Number(n) => Some(n),
        _ => None,
    }
}

fn get_keyword(styles: &ComputedStyles<'_>, prop: &str) -> Option<String> {
    let rv = styles.get(prop)?;
    match parse_property(prop, &rv.value).ok()? {
        Value::Keyword(s) => Some(s),
        _ => None,
    }
}

fn align_items_keyword(styles: &ComputedStyles<'_>, prop: &str) -> Option<AlignItems> {
    Some(match get_keyword(styles, prop)?.as_str() {
        "flex-start" | "start" => AlignItems::START,
        "flex-end" | "end" => AlignItems::END,
        "center" => AlignItems::CENTER,
        "stretch" => AlignItems::STRETCH,
        "baseline" => AlignItems::BASELINE,
        _ => return None,
    })
}

fn align_content_keyword(styles: &ComputedStyles<'_>, prop: &str) -> Option<AlignContent> {
    Some(match get_keyword(styles, prop)?.as_str() {
        "flex-start" | "start" => AlignContent::START,
        "flex-end" | "end" => AlignContent::END,
        "center" => AlignContent::CENTER,
        "stretch" => AlignContent::STRETCH,
        "space-between" => AlignContent::SPACE_BETWEEN,
        "space-around" => AlignContent::SPACE_AROUND,
        "space-evenly" => AlignContent::SPACE_EVENLY,
        _ => return None,
    })
}

// ─────────────────────────────────────────────────────────────────────
// Layout runner
// ─────────────────────────────────────────────────────────────────────

/// Layout result for one box: position relative to the containing block,
/// and size in px. Positions are top-left origin (HTML semantics);
/// the PAINT phase flips Y when emitting PDF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutBox {
    /// X in px from parent's content-box origin.
    pub x: f32,
    /// Y in px from parent's content-box origin.
    pub y: f32,
    /// Width in px (border-box).
    pub width: f32,
    /// Height in px (border-box).
    pub height: f32,
}

impl LayoutBox {
    /// Empty/zero box.
    pub fn zero() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        }
    }
}

/// Where one line of an inline formatting context sits, and what it holds.
///
/// Coordinates are those of [`LayoutBox`]: px, top-left origin, absolute in
/// the laid-out document.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TextLine {
    /// The block box whose inline content this line belongs to.
    pub block: BoxId,
    /// Top of the line.
    pub y: f32,
    /// Height of the line.
    pub height: f32,
    /// Distance from the top of the line to its baseline.
    pub baseline: f32,
    /// The pieces of text on the line, left to right.
    pub pieces: Vec<TextPiece>,
    /// The part of each inline element on the line, whose background and
    /// border are painted under the line's text, in document order.
    pub boxes: Vec<InlineFragment>,
}

/// A piece of text on a [`TextLine`], painted from one point in one style.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TextPiece {
    /// The text box the piece comes from: its font, colour and decoration
    /// are those of this box.
    pub source: BoxId,
    /// The text.
    pub text: String,
    /// Left edge.
    pub x: f32,
    /// Advance width.
    pub width: f32,
    /// Font size in px.
    pub font_size_px: f32,
}

/// The part of an inline element that is on one line (CSS 2.1 §9.4.2: an
/// inline box split across lines is one box per line). Horizontally it is the
/// border box of the part; vertically it is the content area, the element's
/// em box on the baseline, which its padding and border reach out from
/// without taking room in the line (CSS 2.1 §10.6.1).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct InlineFragment {
    /// The inline element.
    pub source: BoxId,
    /// Left edge of the border box, px.
    pub x: f32,
    /// Width of the border box, px.
    pub width: f32,
    /// Top of the content area, from the top of the line, px.
    pub top: f32,
    /// Height of the content area, px.
    pub height: f32,
    /// The part that holds the element's start: its start border is drawn.
    pub first: bool,
    /// The part that holds the element's end: its end border is drawn.
    pub last: bool,
}

/// The collapsed border of a table cell (CSS 2.1 §17.6.2): each side is the
/// border that won where the cell's border met its neighbours'.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CollapsedBorder {
    /// `[top, right, bottom, left]`.
    pub sides: [BorderSide; 4],
    /// Whether each side is on the edge of the table: such a side is drawn
    /// centred on the cell's edge, half of it outside the cell; an inner side
    /// is shared with the neighbour, and each cell draws the half of it that
    /// is inside it.
    pub outer: [bool; 4],
}

/// Per-box-tree-id layout output.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LayoutResult {
    /// Indexed by [`BoxId`] — `boxes[id as usize]` is that box's
    /// position & size, or LayoutBox::zero() if the box wasn't laid
    /// out. A text box whose text is set in a block's lines has none.
    pub boxes: Vec<LayoutBox>,
    /// The lines of every block that holds inline content, in document
    /// order.
    pub lines: Vec<TextLine>,
    /// The text boxes and inline element boxes whose content is in
    /// [`Self::lines`]: the lines paint them, so they are not painted again.
    pub in_lines: std::collections::HashSet<BoxId>,
    /// The boxes that sit in a line as one unbreakable box (an image, an
    /// inline block, and everything inside one), with the index in
    /// [`Self::lines`] of the line that holds them: they move with it.
    pub hosted: std::collections::HashMap<BoxId, usize>,
    /// The cells of the tables laid out in the collapsing border model, and
    /// the border each draws.
    pub collapsed: std::collections::HashMap<BoxId, CollapsedBorder>,
    /// The tables laid out in the collapsing border model: their own border
    /// is drawn by their cells.
    pub collapsed_tables: std::collections::HashSet<BoxId>,
}

/// A length or a share of the containing block's width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Lp {
    px: f32,
    /// Fraction of the containing block's width.
    share: f32,
}

impl Lp {
    fn at(self, cb_width: f32) -> f32 {
        let share = if cb_width.is_finite() {
            self.share * cb_width
        } else {
            0.0
        };
        self.px + share
    }
}

/// The margin, border and padding of one side of an inline box.
#[derive(Clone, Copy, Debug, Default)]
struct EdgeSpec {
    margin: Lp,
    border: f32,
    padding: Lp,
}

/// An inline element of a context: the items it spans and the size of its
/// font, which its content area is.
#[derive(Clone, Debug)]
struct InlineSpan {
    source: BoxId,
    /// Items `start..end`; `start` is its start edge, `end - 1` its end edge.
    start: usize,
    end: usize,
    font_size_px: f32,
    margin_start: Lp,
    margin_end: Lp,
}

/// A replaced element (an image) and what its size comes from (CSS 2.1
/// §10.3.2 and §10.6.2).
#[derive(Clone, Copy, Debug)]
struct ReplacedBox {
    /// `width`, from the style or the `width` attribute.
    width: Option<Lp>,
    /// `height`, in px.
    height: Option<f32>,
    /// Its natural size: the pixels of the image.
    natural: Option<(f32, f32)>,
    /// `min-width` and `max-width`.
    min_width: Option<Lp>,
    max_width: Option<Lp>,
    /// `min-height` and `max-height`, px.
    min_height: Option<f32>,
    max_height: Option<f32>,
    /// Margin, border and padding, `[top, right, bottom, left]`, for an image
    /// in a line.
    margin: [Lp; 4],
    border: [f32; 4],
    padding: [Lp; 4],
}

impl ReplacedBox {
    /// The content size at the given known dimensions: a missing one follows
    /// the natural aspect ratio, and with neither the natural size is taken
    /// (none, with no image: the box is empty).
    fn content(&self, width: Option<f32>, height: Option<f32>) -> (f32, f32) {
        let ratio = self
            .natural
            .filter(|(w, h)| *w > 0.0 && *h > 0.0)
            .map(|(w, h)| w / h);
        match (width, height) {
            (Some(w), Some(h)) => (w, h),
            (Some(w), None) => (w, ratio.map_or(self.natural.map_or(0.0, |n| n.1), |r| w / r)),
            (None, Some(h)) => (ratio.map_or(self.natural.map_or(0.0, |n| n.0), |r| h * r), h),
            (None, None) => self.natural.unwrap_or((0.0, 0.0)),
        }
    }
}

/// An item of a context whose size is found when the context is laid out.
#[derive(Clone, Copy, Debug)]
enum Atomic {
    /// An image in the line.
    Replaced(ReplacedBox),
    /// An inline block (or inline flex, grid or table): laid out in a tree
    /// of its own.
    Tree(usize),
}

/// What an inline formatting context needs to be filled at any width.
struct InlineContext {
    /// The block whose content this is: the floats it is kept clear of are
    /// those of this block.
    block: BoxId,
    items: Vec<FlowItem>,
    align: TextAlign,
    white_space: WhiteSpace,
    rtl: bool,
    /// The block's own font size and line height.
    strut: (f32, f32),
    /// Boxes whose content the items are.
    boxes: Vec<BoxId>,
    atomics: Vec<(usize, BoxId, Atomic)>,
    edges: Vec<(usize, EdgeSpec)>,
    spans: Vec<InlineSpan>,
}

/// What a leaf of a Taffy tree holds.
enum NodeCtx {
    Inline(InlineContext),
    Replaced(ReplacedBox),
}

/// A text advance used when no font is at hand: half an em a character.
fn approximate_advance(_: BoxId, text: &str, font_size_px: f32) -> f32 {
    text.chars().count() as f32 * font_size_px * 0.5
}

/// How tall a line is when the style says nothing: CSS 2.1 §10.8.1 leaves
/// `normal` to the user agent, which takes about this much of the font size.
const NORMAL_LINE_HEIGHT: f32 = 1.2;

/// A `line-height` as declared.
#[derive(Clone, Copy)]
enum LineHeight {
    Normal,
    /// A multiple of the element's own font size.
    Factor(f32),
    /// An absolute length in px.
    Px(f32),
}

impl LineHeight {
    fn px(self, font_size_px: f32) -> f32 {
        match self {
            LineHeight::Normal => font_size_px * NORMAL_LINE_HEIGHT,
            LineHeight::Factor(f) => font_size_px * f,
            LineHeight::Px(px) => px,
        }
    }
}

/// The first identifier of a property's value, lower-cased.
fn first_ident(styles: &ComputedStyles<'_>, prop: &str) -> Option<String> {
    let rv = styles.get(prop)?;
    rv.value.iter().find_map(|cv| match cv {
        ComponentValue::Token(Token::Ident(s)) => Some(s.to_ascii_lowercase()),
        _ => None,
    })
}

/// A declared `font-size` resolved against the parent's font size.
///
/// `rem`, `vw` and the other units that depend on more than the parent are
/// resolved against `ctx`. A value that is not a finite positive length is no
/// declaration.
pub(crate) fn declared_font_size(
    styles: &ComputedStyles<'_>,
    parent_px: f32,
    ctx: &CalcContext,
) -> Option<f32> {
    let rv = styles.get("font-size")?;
    let Ok(Value::Length(l)) = parse_property("font-size", &rv.value) else {
        return None;
    };
    let ctx = CalcContext {
        font_size_px: parent_px,
        parent_px,
        ..*ctx
    };
    l.resolve(&ctx).filter(|px| px.is_finite() && *px > 0.0)
}

/// A declared `line-height`, computed on the element that declares it
/// (CSS 2.1 §10.8.1): a number stays a multiplier, which inherits as one;
/// a percentage or a length (`em` included) becomes a length from the
/// element's own font size `own_px`, which inherits as that length. A value
/// that is not a finite number of zero or more is no declaration.
fn declared_line_height(
    styles: &ComputedStyles<'_>,
    own_px: f32,
    ctx: &CalcContext,
) -> Option<LineHeight> {
    let rv = styles.get("line-height")?;
    let own = CalcContext {
        font_size_px: own_px,
        parent_px: own_px,
        ..*ctx
    };
    for cv in &rv.value {
        if let ComponentValue::Token(token) = cv {
            let found = match token {
                Token::Ident(s) if s.eq_ignore_ascii_case("normal") => Some(LineHeight::Normal),
                Token::Number(n) if n.value.is_finite() && n.value >= 0.0 => {
                    Some(LineHeight::Factor(n.value as f32))
                },
                Token::Percentage(n) if n.value.is_finite() && n.value >= 0.0 => {
                    Some(LineHeight::Px(n.value as f32 / 100.0 * own_px))
                },
                Token::Dimension { value, unit }
                    if value.value.is_finite() && value.value >= 0.0 =>
                {
                    crate::html_css::css::calc::Unit::parse(unit)
                        .map(|u| LineHeight::Px(u.to_px(value.value as f32, &own)))
                },
                _ => None,
            };
            match found {
                Some(LineHeight::Px(px)) if !px.is_finite() => return None,
                Some(found) => return Some(found),
                None => {},
            }
        }
    }
    None
}

/// A margin or padding side: a length, or a share of the containing block's
/// width; `auto` and nothing are zero.
fn side_lp(
    styles: &ComputedStyles<'_>,
    longhand: &str,
    shorthand: &str,
    side: usize,
    ctx: &CalcContext,
) -> Lp {
    let from = |v: Option<LengthOrPercent>| match v {
        Some(LengthOrPercent::Length(px)) => Lp { px, share: 0.0 },
        Some(LengthOrPercent::Percent(p)) => Lp {
            px: 0.0,
            share: p / 100.0,
        },
        None => Lp::default(),
    };
    if styles.get(longhand).is_some() {
        return from(length_value(styles, longhand, ctx));
    }
    let sides = box_shorthand_sides(styles, shorthand, ctx);
    match sides[side] {
        Some(lp) => {
            // A resolved LengthPercentage: read back its parts.
            let raw = lp.into_raw();
            match raw.tag() {
                taffy::CompactLength::LENGTH_TAG => Lp {
                    px: raw.value(),
                    share: 0.0,
                },
                taffy::CompactLength::PERCENT_TAG => Lp {
                    px: 0.0,
                    share: raw.value(),
                },
                _ => Lp::default(),
            }
        },
        None => Lp::default(),
    }
}

/// `padding-top` and `padding-bottom` of a box, px (a percentage of nothing:
/// the painter has no containing block width at hand).
pub(crate) fn vertical_padding(styles: &ComputedStyles<'_>, ctx: &CalcContext) -> (f32, f32) {
    (
        side_lp(styles, "padding-top", "padding", 0, ctx).px,
        side_lp(styles, "padding-bottom", "padding", 2, ctx).px,
    )
}

/// The intrinsic size of each replaced element and the generated text of each
/// element's pseudo-elements: what layout needs to know that the box tree
/// does not say.
#[derive(Clone, Copy)]
pub struct ContentHooks<'a> {
    /// The natural size in px of the image of a box (an `<img>`), if it has
    /// one that could be read.
    pub natural_size: &'a dyn Fn(BoxId) -> Option<(f32, f32)>,
    /// The `::before` text of an element's box.
    pub before: &'a dyn Fn(BoxId) -> Option<String>,
    /// The `::after` text of an element's box.
    pub after: &'a dyn Fn(BoxId) -> Option<String>,
}

impl ContentHooks<'_> {
    /// No images and no generated text.
    pub fn none() -> ContentHooks<'static> {
        ContentHooks {
            natural_size: &|_| None,
            before: &|_| None,
            after: &|_| None,
        }
    }
}

/// The replaced element a box is: an `<img>`.
fn replaced_of<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(BoxId) -> ComputedStyles<'sty>,
    ctx: &CalcContext,
    hooks: &ContentHooks<'_>,
    id: BoxId,
) -> Option<ReplacedBox> {
    let node = tree.get(id);
    if node.tag.as_deref() != Some("img") || !matches!(node.kind, BoxKind::Element) {
        return None;
    }
    let styles = style_for(id);
    let attrs = tree.size_attrs.get(&id).copied().unwrap_or((None, None));
    let width = match length_value(&styles, "width", ctx) {
        Some(LengthOrPercent::Length(px)) => Some(Lp { px, share: 0.0 }),
        Some(LengthOrPercent::Percent(p)) => Some(Lp {
            px: 0.0,
            share: p / 100.0,
        }),
        None => attrs.0.map(|px| Lp { px, share: 0.0 }),
    };
    // A percentage height of an image in a line has no definite containing
    // block height to be a share of: it is `auto` (CSS 2.1 §10.5).
    let height = match length_value(&styles, "height", ctx) {
        Some(LengthOrPercent::Length(px)) => Some(px),
        Some(LengthOrPercent::Percent(_)) => None,
        None => attrs.1,
    };
    let borders = border_sides(&styles, ctx);
    let mut margin = [Lp::default(); 4];
    let mut padding = [Lp::default(); 4];
    for (i, side) in ["top", "right", "bottom", "left"].iter().enumerate() {
        margin[i] = side_lp(&styles, &format!("margin-{side}"), "margin", i, ctx);
        padding[i] = side_lp(&styles, &format!("padding-{side}"), "padding", i, ctx);
    }
    let lp_of = |prop: &str| match length_value(&styles, prop, ctx) {
        Some(LengthOrPercent::Length(px)) => Some(Lp { px, share: 0.0 }),
        Some(LengthOrPercent::Percent(p)) => Some(Lp {
            px: 0.0,
            share: p / 100.0,
        }),
        None => None,
    };
    let px_of = |prop: &str| match length_value(&styles, prop, ctx) {
        Some(LengthOrPercent::Length(px)) => Some(px),
        _ => None,
    };
    Some(ReplacedBox {
        width,
        height,
        natural: (hooks.natural_size)(id),
        min_width: lp_of("min-width"),
        max_width: lp_of("max-width"),
        min_height: px_of("min-height"),
        max_height: px_of("max-height"),
        margin,
        border: borders.map(|b| b.width),
        padding,
    })
}

/// Whether a box is laid out as one unbreakable box in its parent's line: an
/// inline-level box that is not inline itself (CSS 2.1 §9.2.2).
fn is_atomic_tree_root(node: &BoxNode) -> bool {
    matches!(node.kind, BoxKind::Element)
        && matches!(node.outside, DisplayOutside::Inline)
        && matches!(
            node.inside,
            DisplayInside::InlineBlock
                | DisplayInside::FlowRoot
                | DisplayInside::Flex
                | DisplayInside::Grid
                | DisplayInside::Table
        )
}

/// What [`collect_flow`] reads and fills.
struct FlowCollector<'a, 'sty, F: Fn(BoxId) -> ComputedStyles<'sty>> {
    tree: &'a BoxTree,
    style_for: &'a F,
    ctx: &'a CalcContext,
    hooks: &'a ContentHooks<'a>,
    /// The tree each atomic root is laid out in.
    atomic_tree: &'a std::collections::HashMap<BoxId, usize>,
    items: Vec<FlowItem>,
    boxes: Vec<BoxId>,
    atomics: Vec<(usize, BoxId, Atomic)>,
    edges: Vec<(usize, EdgeSpec)>,
    spans: Vec<InlineSpan>,
}

impl<'sty, F: Fn(BoxId) -> ComputedStyles<'sty>> FlowCollector<'_, 'sty, F> {
    /// The items of the inline formatting context rooted at `id`: the text,
    /// `<br>`s, images and inline blocks among its inline-level descendants,
    /// each text with the font size and line height it inherits, and the
    /// edges and generated text of each inline element around its content.
    fn collect(&mut self, id: BoxId, size_px: f32, line_height: LineHeight) {
        for &child in &self.tree.get(id).children {
            let node = self.tree.get(child);
            match &node.kind {
                BoxKind::Text(s) => {
                    self.boxes.push(child);
                    self.items.push(FlowItem::Run(FlowRun::new(
                        child,
                        s.as_str(),
                        size_px,
                        line_height.px(size_px),
                    )));
                },
                BoxKind::Element => {
                    if node.tag.as_deref() == Some("br") {
                        self.boxes.push(child);
                        self.items.push(FlowItem::line_break(
                            child,
                            size_px,
                            line_height.px(size_px),
                        ));
                        continue;
                    }
                    if let Some(&index) = self.atomic_tree.get(&child) {
                        self.atomics
                            .push((self.items.len(), child, Atomic::Tree(index)));
                        self.items.push(FlowItem::atomic(child, 0.0, 0.0, 0.0));
                        continue;
                    }
                    if let Some(img) =
                        replaced_of(self.tree, self.style_for, self.ctx, self.hooks, child)
                    {
                        self.atomics
                            .push((self.items.len(), child, Atomic::Replaced(img)));
                        self.items.push(FlowItem::atomic(child, 0.0, 0.0, 0.0));
                        continue;
                    }
                    // Other replaced content has no text to flow and no
                    // natural size here.
                    if matches!(
                        node.tag.as_deref(),
                        Some("svg" | "canvas" | "video" | "object" | "embed" | "iframe")
                    ) {
                        continue;
                    }
                    self.boxes.push(child);
                    let styles = (self.style_for)(child);
                    let size = declared_font_size(&styles, size_px, self.ctx).unwrap_or(size_px);
                    let lh = declared_line_height(&styles, size, self.ctx).unwrap_or(line_height);
                    let borders = border_sides(&styles, self.ctx);
                    let edge = |side: usize, name: &str| EdgeSpec {
                        margin: side_lp(
                            &styles,
                            &format!("margin-{name}"),
                            "margin",
                            side,
                            self.ctx,
                        ),
                        border: borders[side].width,
                        padding: side_lp(
                            &styles,
                            &format!("padding-{name}"),
                            "padding",
                            side,
                            self.ctx,
                        ),
                    };
                    let (start_edge, end_edge) = (edge(3, "left"), edge(1, "right"));
                    let start = self.items.len();
                    // The span is listed before the spans inside it, so that
                    // its background is painted under theirs.
                    let span_at = self.spans.len();
                    self.spans.push(InlineSpan {
                        source: child,
                        start,
                        end: start,
                        font_size_px: size,
                        margin_start: start_edge.margin,
                        margin_end: end_edge.margin,
                    });
                    self.edges.push((start, start_edge));
                    self.items.push(FlowItem::edge(child, 0.0, true));
                    if let Some(text) = (self.hooks.before)(child).filter(|t| !t.is_empty()) {
                        self.items.push(FlowItem::Run(FlowRun::new(
                            child,
                            text,
                            size,
                            lh.px(size),
                        )));
                    }
                    self.collect(child, size, lh);
                    if let Some(text) = (self.hooks.after)(child).filter(|t| !t.is_empty()) {
                        self.items.push(FlowItem::Run(FlowRun::new(
                            child,
                            text,
                            size,
                            lh.px(size),
                        )));
                    }
                    self.edges.push((self.items.len(), end_edge));
                    self.items.push(FlowItem::edge(child, 0.0, false));
                    self.spans[span_at].end = self.items.len();
                },
                BoxKind::AnonymousBlock => {},
            }
        }
    }
}

/// What the inherited text properties are at a box.
#[derive(Clone)]
struct Inherited {
    size: f32,
    line_height: LineHeight,
    text_align: Option<String>,
    white_space: Option<String>,
    direction: Option<String>,
}

/// The inherited text properties of every box, found in one pass from the
/// root down: a box's are its parent's with its own declarations over them.
fn inherited_table<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(BoxId) -> ComputedStyles<'sty>,
    body_font_size_px: f32,
    ctx: &CalcContext,
) -> Vec<Inherited> {
    let root = Inherited {
        size: body_font_size_px,
        line_height: LineHeight::Normal,
        text_align: None,
        white_space: None,
        direction: None,
    };
    let mut table: Vec<Inherited> = vec![root.clone(); tree.boxes.len()];
    for id in tree.iter_ids() {
        let node = tree.get(id);
        let mut here = node
            .parent
            .map_or_else(|| root.clone(), |p| table[p as usize].clone());
        if node.element.is_some() {
            let styles = style_for(id);
            if let Some(px) = declared_font_size(&styles, here.size, ctx) {
                here.size = px;
            }
            if let Some(h) = declared_line_height(&styles, here.size, ctx) {
                here.line_height = h;
            }
            for (prop, slot) in [
                ("text-align", &mut here.text_align),
                ("white-space", &mut here.white_space),
                ("direction", &mut here.direction),
            ] {
                if let Some(v) = first_ident(&styles, prop) {
                    *slot = Some(v);
                }
            }
            // The HTML `dir` attribute is a presentational hint: a declared
            // `direction` wins over it.
            if first_ident(&styles, "direction").is_none() {
                if let Some(dir) = tree.dirs.get(&id) {
                    here.direction = Some(dir.clone());
                }
            }
            // A `<pre>` is `white-space: pre` unless its own rules say otherwise,
            // whatever it inherits (HTML Standard §15.3.7).
            if node.tag.as_deref() == Some("pre") && first_ident(&styles, "white-space").is_none() {
                here.white_space = Some("pre".to_string());
            }
        }
        table[id as usize] = here;
    }
    table
}

/// The inline formatting context a taffy leaf holds, if it holds anything
/// to set in lines.
#[allow(clippy::too_many_arguments)]
fn inline_context<'sty, F: Fn(BoxId) -> ComputedStyles<'sty>>(
    tree: &BoxTree,
    style_for: &F,
    ctx: &CalcContext,
    hooks: &ContentHooks<'_>,
    atomic_tree: &std::collections::HashMap<BoxId, usize>,
    id: BoxId,
    block: BoxId,
    inherited: &Inherited,
) -> Option<InlineContext> {
    let mut collector = FlowCollector {
        tree,
        style_for,
        ctx,
        hooks,
        atomic_tree,
        items: Vec::new(),
        boxes: Vec::new(),
        atomics: Vec::new(),
        edges: Vec::new(),
        spans: Vec::new(),
    };
    collector.collect(id, inherited.size, inherited.line_height);
    let FlowCollector {
        items,
        boxes,
        atomics,
        edges,
        spans,
        ..
    } = collector;
    // Only what white space collapses away is nothing: a no-break space is a
    // character that takes up a line (CSS Text 3 §4.1.1).
    let has_text = items.iter().any(|i| match i {
        FlowItem::Run(r) => r
            .text
            .chars()
            .any(|c| !matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{c}')),
        FlowItem::Break { .. } | FlowItem::Atomic { .. } => true,
        _ => false,
    });
    if !has_text {
        return None;
    }
    let align = match inherited.text_align.as_deref() {
        Some("right") => TextAlign::Right,
        Some("center") => TextAlign::Center,
        Some("justify") => TextAlign::Justify,
        Some("end") => TextAlign::End,
        Some("left") => TextAlign::Left,
        _ => TextAlign::Start,
    };
    let white_space = match inherited.white_space.as_deref() {
        Some("pre") => WhiteSpace::Pre,
        Some("pre-wrap") => WhiteSpace::PreWrap,
        Some("pre-line") => WhiteSpace::PreLine,
        Some("nowrap") => WhiteSpace::Nowrap,
        Some("break-spaces") => {
            warn_unsupported(
                "white-space: break-spaces is laid out as pre-wrap: spaces at the end of a line do \
                 not take room"
                    .into(),
            );
            WhiteSpace::PreWrap
        },
        _ => WhiteSpace::Normal,
    };
    let rtl = match inherited.direction.as_deref() {
        Some("rtl") => true,
        Some("ltr") => false,
        _ => {
            items.iter().find_map(|i| match i {
                FlowItem::Run(r) if r.text.chars().any(|c| c.is_alphabetic()) => {
                    Some(crate::text::bidi::paragraph_is_rtl(&r.text))
                },
                _ => None,
            }) == Some(true)
        },
    };
    Some(InlineContext {
        block,
        items,
        align,
        white_space,
        rtl,
        strut: (inherited.size, inherited.line_height.px(inherited.size)),
        boxes,
        atomics,
        edges,
        spans,
    })
}

/// Run Taffy layout over `tree`, returning per-box positions and sizes.
///
/// Text is measured at half an em a character; use [`run_layout_measured`]
/// to measure it with the font it will be painted in.
///
/// `body_font_size_px` is the font size of text that no rule gives one.
pub fn run_layout<'sty>(
    tree: &BoxTree,
    style_for: impl Fn(BoxId) -> ComputedStyles<'sty>,
    available: Size<f32>,
    ctx: &CalcContext,
    body_font_size_px: f32,
) -> LayoutResult {
    run_layout_measured(tree, style_for, available, ctx, body_font_size_px, &approximate_advance)
}

/// Like [`run_layout`], with the width of text measured by `measure`
/// (source text box, text, font size in px → advance in px).
///
/// A block whose content is all inline-level is a leaf of the Taffy tree
/// whose size Taffy asks of the inline formatter: the text is wrapped at the
/// width Taffy settles on, and the lines are reported in
/// [`LayoutResult::lines`].
pub fn run_layout_measured<'sty>(
    tree: &BoxTree,
    style_for: impl Fn(BoxId) -> ComputedStyles<'sty>,
    available: Size<f32>,
    ctx: &CalcContext,
    body_font_size_px: f32,
    measure: &Measure<'_>,
) -> LayoutResult {
    run_layout_with(
        tree,
        style_for,
        available,
        ctx,
        body_font_size_px,
        measure,
        &ContentHooks::none(),
    )
}

/// Where a box's Taffy node is: in the tree of the document (0) or in the
/// tree of an atomic inline (its index + 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Loc {
    tree: usize,
    node: NodeId,
}

/// The Taffy tree of an atomic inline (CSS 2.1 §10.3.9 and §10.6.6): laid
/// out on its own, at the width its line's block gives it.
struct AtomicTree {
    taffy: TaffyTree<NodeCtx>,
    root: NodeId,
    /// Its margins, `[top, right, bottom, left]`: they are not part of the
    /// root's style, which is laid out as its border box.
    margin: [Lp; 4],
    /// `width: auto`: the box shrinks to fit its content.
    width_auto: bool,
}

/// The size an atomic inline takes in a line.
#[derive(Clone, Copy, Debug)]
struct AtomicSize {
    /// Margin box.
    width: f32,
    height: f32,
    /// From the top of the margin box to the baseline.
    ascent: f32,
    /// The available width the border box was laid out at.
    laid_out_at: f32,
    margin_left: f32,
    margin_top: f32,
}

/// The multi-column state of a box (CSS Multi-column 1).
#[derive(Clone, Debug, PartialEq)]
struct Columns {
    count: u32,
    /// Width of a column, px.
    width: f32,
    gap: f32,
    /// Height of the columns, px; `None` before the content is measured.
    height: Option<f32>,
    /// Where each column starts in the one column the content is laid out
    /// in, px from its top.
    breaks: Vec<f32>,
}

/// A multi-column box: its Taffy node, and the node between it and its
/// children that the content is laid out in as one column.
struct MultiCol {
    source: BoxId,
    loc: Loc,
    flow: NodeId,
    count: Option<u32>,
    width: Option<f32>,
    gap: f32,
    state: Columns,
}

/// What the measure function of every Taffy tree reads: the text measure,
/// the trees of the atomic inlines, and the floats each block keeps clear of.
struct Engine<'m> {
    measure: &'m Measure<'m>,
    atomic: Vec<std::cell::RefCell<AtomicTree>>,
    exclusions: std::cell::RefCell<std::collections::HashMap<BoxId, Vec<Exclusion>>>,
    sizes: std::cell::RefCell<std::collections::HashMap<(usize, u32), AtomicSize>>,
}

impl Engine<'_> {
    /// The size of a leaf.
    fn measure_node(
        &self,
        known: Size<Option<f32>>,
        space: Size<AvailableSpace>,
        context: Option<&mut NodeCtx>,
    ) -> Size<f32> {
        match context {
            None => Size::ZERO,
            Some(NodeCtx::Replaced(r)) => {
                let (w, h) = r.content(known.width, known.height);
                Size {
                    width: w,
                    height: h,
                }
            },
            Some(NodeCtx::Inline(inline)) => {
                let wrap_at = match (known.width, space.width) {
                    (Some(w), _) => w,
                    (None, AvailableSpace::Definite(w)) => w,
                    (None, AvailableSpace::MinContent) => 0.0,
                    (None, AvailableSpace::MaxContent) => f32::INFINITY,
                };
                let lines = self.lines_of(inline, wrap_at.max(0.0));
                Size {
                    width: known.width.unwrap_or_else(|| text_flow::widest(&lines)),
                    height: known
                        .height
                        .unwrap_or_else(|| text_flow::total_height(&lines)),
                }
            },
        }
    }

    /// The items of a context with the sizes of its atomic inlines and edges
    /// at the containing block width `width`.
    fn resolved_items<'c>(
        &self,
        inline: &'c InlineContext,
        width: f32,
    ) -> std::borrow::Cow<'c, [FlowItem]> {
        if inline.atomics.is_empty() && inline.edges.is_empty() {
            return std::borrow::Cow::Borrowed(&inline.items);
        }
        let mut items = inline.items.clone();
        for &(at, source, atomic) in &inline.atomics {
            let (w, h, a) = match atomic {
                Atomic::Replaced(r) => {
                    let s = replaced_size(&r, width);
                    (s.width, s.height, s.height)
                },
                Atomic::Tree(index) => {
                    let s = self.atomic_size(index, width);
                    (s.width, s.height, s.ascent)
                },
            };
            items[at] = FlowItem::atomic(source, w, h, a);
        }
        for &(at, edge) in &inline.edges {
            if let FlowItem::Edge { width: w, .. } = &mut items[at] {
                *w = edge.margin.at(width) + edge.border + edge.padding.at(width);
            }
        }
        std::borrow::Cow::Owned(items)
    }

    /// The lines of a context at `width`, kept clear of its block's floats.
    fn lines_of(&self, inline: &InlineContext, width: f32) -> Vec<text_flow::FlowLine> {
        let items = self.resolved_items(inline, width);
        let exclusions = self.exclusions.borrow();
        let found = exclusions
            .get(&inline.block)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        text_flow::flow_text_with(
            &items,
            width,
            inline.align,
            inline.white_space,
            inline.rtl,
            self.measure,
            FlowOptions {
                strut: Some(inline.strut),
                exclusions: found,
            },
        )
    }

    /// Lay the atomic tree `index` out at the available width `width`.
    fn compute(&self, index: usize, width: AvailableSpace) -> Size<f32> {
        let mut atomic = self.atomic[index].borrow_mut();
        let root = atomic.root;
        let _ = atomic.taffy.compute_layout_with_measure(
            root,
            Size {
                width,
                height: AvailableSpace::MaxContent,
            },
            |inputs, _node, context, style| {
                // taffy 0.14 hands the whole leaf to this function: padding,
                // border and min/max sizes are applied by `compute_leaf_layout`,
                // as taffy did around the measure function before.
                taffy::compute_leaf_layout(
                    inputs,
                    style,
                    |_, _| 0.0,
                    |known, space| self.measure_node(known, space, context),
                )
            },
        );
        atomic.taffy.layout(root).map_or(Size::ZERO, |l| l.size)
    }

    /// The size of the atomic inline `index` in a block `cb_width` wide: an
    /// `auto` width shrinks to fit (CSS 2.1 §10.3.9: the available width
    /// clamped between its min-content and max-content widths); its
    /// baseline is that of its last line, or its bottom margin edge if it
    /// has none (§10.8.1).
    fn atomic_size(&self, index: usize, cb_width: f32) -> AtomicSize {
        let key = (index, cb_width.to_bits());
        if let Some(found) = self.sizes.borrow().get(&key) {
            return *found;
        }
        let (margin, width_auto) = {
            let a = self.atomic[index].borrow();
            (a.margin, a.width_auto)
        };
        let m = margin.map(|lp| lp.at(cb_width));
        let avail = if cb_width.is_finite() {
            (cb_width - m[1] - m[3]).max(0.0)
        } else {
            f32::INFINITY
        };
        let laid_out_at = if width_auto {
            let max_content = self.compute(index, AvailableSpace::MaxContent).width;
            let min_content = self.compute(index, AvailableSpace::MinContent).width;
            if avail.is_finite() {
                min_content.max(avail.min(max_content))
            } else {
                max_content
            }
        } else {
            avail
        };
        let space = if laid_out_at.is_finite() {
            AvailableSpace::Definite(laid_out_at)
        } else {
            AvailableSpace::MaxContent
        };
        let border_box = self.compute(index, space);
        let baseline = {
            let a = self.atomic[index].borrow();
            self.last_baseline(&a.taffy, a.root)
        };
        let size = AtomicSize {
            width: border_box.width + m[1] + m[3],
            height: border_box.height + m[0] + m[2],
            ascent: m[0] + baseline.unwrap_or(border_box.height + m[2]),
            laid_out_at,
            margin_left: m[3],
            margin_top: m[0],
        };
        self.sizes.borrow_mut().insert(key, size);
        size
    }

    /// Lay the atomic tree `index` out again at the width its size was found
    /// at, so that its stored layout is the one its line holds.
    fn settle(&self, index: usize, size: &AtomicSize) {
        let space = if size.laid_out_at.is_finite() {
            AvailableSpace::Definite(size.laid_out_at)
        } else {
            AvailableSpace::MaxContent
        };
        self.compute(index, space);
    }

    /// The baseline of the last line in the flow of `node`, from the top of
    /// its border box: none when it holds no line (CSS 2.1 §10.8.1).
    fn last_baseline(&self, taffy: &TaffyTree<NodeCtx>, node: NodeId) -> Option<f32> {
        let layout = *taffy.layout(node).ok()?;
        if let Some(NodeCtx::Inline(inline)) = taffy.get_node_context(node) {
            let content_w = (layout.size.width
                - layout.border.left
                - layout.border.right
                - layout.padding.left
                - layout.padding.right)
                .max(0.0);
            let lines = self.lines_of(inline, content_w);
            let last = lines.last()?;
            return Some(layout.border.top + layout.padding.top + last.y + last.baseline);
        }
        let children = taffy.children(node).ok()?;
        for &child in children.iter().rev() {
            let style = taffy.style(child).ok()?;
            if style.position == Position::Absolute || style.float != taffy::Float::None {
                continue;
            }
            if let Some(b) = self.last_baseline(taffy, child) {
                let at = taffy.layout(child).ok()?.location.y;
                return Some(at + b);
            }
        }
        None
    }
}

/// The size of an image in a line, in a block `cb_width` wide.
fn replaced_size(r: &ReplacedBox, cb_width: f32) -> AtomicSize {
    let width = r.width.map(|lp| lp.at(cb_width));
    let (mut w, mut h) = r.content(width, r.height);
    // `min-width`, `max-width`, `min-height` and `max-height` (CSS 2.1
    // §10.4, §10.7): a side that is clamped scales the other with the
    // image's ratio when that one was not given.
    let at = |lp: Option<Lp>| lp.map(|lp| lp.at(cb_width));
    let clamp = |v: f32, lo: Option<f32>, hi: Option<f32>| {
        let v = hi.map_or(v, |hi| v.min(hi));
        lo.map_or(v, |lo| v.max(lo))
    };
    let cw = clamp(w, at(r.min_width), at(r.max_width).filter(|m| m.is_finite()));
    if (cw - w).abs() > 1e-4 {
        if r.height.is_none() && w > 0.0 {
            h *= cw / w;
        }
        w = cw;
    }
    let ch = clamp(h, r.min_height, r.max_height);
    if (ch - h).abs() > 1e-4 {
        if width.is_none() && h > 0.0 {
            w *= ch / h;
        }
        h = ch;
    }
    let m = r.margin.map(|lp| lp.at(cb_width));
    let p = r.padding.map(|lp| lp.at(cb_width));
    let b = r.border;
    let height = h + p[0] + p[2] + b[0] + b[2] + m[0] + m[2];
    AtomicSize {
        width: w + p[1] + p[3] + b[1] + b[3] + m[1] + m[3],
        height,
        ascent: height,
        laid_out_at: cb_width,
        margin_left: m[3],
        margin_top: m[0],
    }
}

/// The most times layout is run to settle floats and columns: text beside a
/// float changes the height of its block, which moves what follows.
const MAX_LAYOUT_PASSES: usize = 6;

/// Like [`run_layout_measured`], with the natural sizes of images and the
/// generated text of `::before` and `::after` from `hooks`.
///
/// Floats are placed by Taffy; the lines beside a float are kept clear of
/// it, which changes the height of their block, so layout is run again with
/// the floats where the last run put them until nothing moves (at most
/// `MAX_LAYOUT_PASSES` times; past that a warning says the text beside the
/// floats may overlap them). Multi-column boxes are laid out in one column of
/// the column width, balanced into columns, and given the height of the
/// columns the same way.
#[allow(clippy::too_many_arguments)]
pub fn run_layout_with<'sty>(
    tree: &BoxTree,
    style_for: impl Fn(BoxId) -> ComputedStyles<'sty>,
    available: Size<f32>,
    ctx: &CalcContext,
    body_font_size_px: f32,
    measure: &Measure<'_>,
    hooks: &ContentHooks<'_>,
) -> LayoutResult {
    SAID.with(|said| said.borrow_mut().clear());
    let mut main: TaffyTree<NodeCtx> = TaffyTree::new();
    // Lines are placed from the sizes Taffy computes: keep them as computed.
    main.disable_rounding();
    let mut trees: Vec<TaffyTree<NodeCtx>> = Vec::new();
    let mut tid: Vec<Option<Loc>> = vec![None; tree.boxes.len()];
    let mut positions: Vec<PosInfo> = vec![PosInfo::default(); tree.boxes.len()];

    // The part of a table each box is: the cells and captions of a table are
    // the items of its grid, the rows and row groups between them have no
    // box of their own to lay out.
    let inherited = inherited_table(tree, &style_for, body_font_size_px, ctx);
    let parts: Vec<Option<TablePart>> = (0..tree.boxes.len())
        .map(|i| table_part_of(tree, &style_for, i as BoxId))
        .collect();

    // Each atomic inline is laid out in a tree of its own; everything inside
    // it belongs to that tree, the rest to the document's.
    let order = tree.iter_ids();
    let mut atomic_tree: std::collections::HashMap<BoxId, usize> = std::collections::HashMap::new();
    let mut owner: Vec<usize> = vec![0; tree.boxes.len()];
    for &id in &order {
        let node = tree.get(id);
        let parent_owner = node.parent.map_or(0, |p| owner[p as usize]);
        owner[id as usize] = if id != BoxTree::ROOT && is_atomic_tree_root(node) {
            let index = atomic_tree.len();
            atomic_tree.insert(id, index);
            let mut t: TaffyTree<NodeCtx> = TaffyTree::new();
            t.disable_rounding();
            trees.push(t);
            index + 1
        } else {
            parent_owner
        };
    }
    let mut atomic_meta: Vec<Option<(NodeId, [Lp; 4], bool)>> = vec![None; trees.len()];
    let mut multicols: Vec<MultiCol> = Vec::new();
    let mut collapsed = std::collections::HashMap::new();
    let mut collapsed_tables = std::collections::HashSet::new();
    let mut leaves: Vec<Loc> = Vec::new();

    // Build taffy nodes bottom-up so children exist before parents.
    for &id in order.iter().rev() {
        let node = tree.get(id);
        let which = owner[id as usize];
        let is_atomic_root = atomic_tree.contains_key(&id);
        // Skip boxes that don't get a taffy node (text/inline-level).
        let in_table = matches!(parts[id as usize], Some(TablePart::Cell | TablePart::Caption))
            && table_of(tree, &parts, id).is_some();
        let participates =
            (matches!(node.outside, DisplayOutside::Block | DisplayOutside::ListItem)
                && !matches!(node.kind, BoxKind::Text(_)))
                || in_table
                || is_atomic_root;
        if !participates {
            continue;
        }
        let mut width_auto = true;
        if !matches!(node.kind, BoxKind::AnonymousBlock) {
            positions[id as usize] = position_info(&style_for(id), ctx);
            float_inside_a_line(tree, &style_for, id);
        }
        let replaced = replaced_of(tree, &style_for, ctx, hooks, id);
        let mut style = if matches!(node.kind, BoxKind::AnonymousBlock) {
            // Block-flow anonymous wrapper. Taffy's block layout
            // shrinks `width: auto` to content unless it's told to
            // stretch; for the synthetic root we want it to take the
            // full available width so descendant blocks inherit a
            // sensible containing-block width. Set width: 100% which
            // resolves against the available space at compute_layout
            // time.
            let mut s = base_style();
            s.display = Display::Block;
            s.size = Size {
                width: Dimension::percent(1.0),
                height: Dimension::auto(),
            };
            s
        } else {
            let styles = style_for(id);
            let mut computed = style_to_taffy(&styles, ctx, node.outside, node.inside);
            width_auto = computed.size.width == Dimension::auto();
            if let Some(img) = &replaced {
                // An image is sized by its own size, not stretched (CSS 2.1
                // §10.3.4): its `width` and `height` attributes are hints for
                // the properties, and its natural size gives the ratio.
                computed.item_is_replaced = true;
                let attrs = tree.size_attrs.get(&id).copied().unwrap_or((None, None));
                if computed.size.width == Dimension::auto() {
                    if let Some(w) = attrs.0 {
                        computed.size.width = Dimension::length(w);
                    }
                }
                if computed.size.height == Dimension::auto() {
                    if let Some(h) = attrs.1 {
                        computed.size.height = Dimension::length(h);
                    }
                }
                computed.aspect_ratio = img
                    .natural
                    .filter(|(w, h)| *w > 0.0 && *h > 0.0)
                    .map(|(w, h)| w / h);
            } else if matches!(node.outside, DisplayOutside::Block | DisplayOutside::ListItem)
                && computed.size.width == Dimension::auto()
                && computed.float == taffy::Float::None
            {
                // Block-level boxes with `width: auto` should stretch to
                // fill their containing block — that's how CSS block
                // layout works. Taffy's `Dimension::auto()` shrinks to
                // content; convert to percent(1.0) so non-replaced blocks
                // fill horizontally as expected. A float shrinks to fit
                // (CSS 2.1 §10.3.5), which Taffy does for `auto`.
                computed.size.width = Dimension::percent(1.0);
            }
            if is_atomic_root {
                // The root of an atomic tree is laid out as its border box;
                // its margins are added in the line.
                let mut margin = [Lp::default(); 4];
                for (i, side) in ["top", "right", "bottom", "left"].iter().enumerate() {
                    margin[i] = side_lp(&styles, &format!("margin-{side}"), "margin", i, ctx);
                }
                computed.margin = Rect::zero();
                computed.position = Position::Relative;
                computed.inset = Rect::auto();
                atomic_meta[which - 1] = Some((NodeId::from(0u64), margin, width_auto));
            }
            computed
        };

        let is_table = matches!(node.inside, DisplayInside::Table)
            && (matches!(node.outside, DisplayOutside::Block) || is_atomic_root);
        let mut child_taffy_nodes: Vec<NodeId> = node
            .children
            .iter()
            .filter_map(|&c| tid[c as usize])
            .filter(|loc| loc.tree == which)
            .map(|loc| loc.node)
            .collect();
        // An atomic inline inside this box is an item of its line, not a
        // child of its Taffy node.
        child_taffy_nodes.retain(|n| {
            !node.children.iter().any(|&c| {
                atomic_tree.contains_key(&c)
                    && tid[c as usize].is_some_and(|l| l.node == *n && l.tree == which)
            })
        });
        let taffy = if which == 0 {
            &mut main
        } else {
            &mut trees[which - 1]
        };
        if is_table {
            // The table's grid: one column per column of cells; the captions
            // above, the rows, the captions below, each at its own row (an
            // anonymous box for what is not a table part across every column).
            let plan = place_table(tree, &parts, id, &|c| caption_at_bottom(&style_for(c)));
            if plan.columns > 0 {
                use taffy::geometry::Line;
                use taffy::style::GridPlacement;
                use taffy::style_helpers::{line, span};
                let first_row = plan.top.len() as u32;
                let mut items: Vec<NodeId> = Vec::new();
                let place = |taffy: &mut TaffyTree<NodeCtx>,
                             node: NodeId,
                             row: u32,
                             rows: u32,
                             col: u32,
                             cols: u32| {
                    if let Ok(current) = taffy.style(node) {
                        let mut st = current.clone();
                        st.grid_row = Line {
                            start: line::<GridPlacement>((row + 1).min(i16::MAX as u32) as i16),
                            end: span::<GridPlacement>(rows.min(u16::MAX as u32) as u16),
                        };
                        st.grid_column = Line {
                            start: line::<GridPlacement>((col + 1) as i16),
                            end: span::<GridPlacement>(cols as u16),
                        };
                        let _ = taffy.set_style(node, st);
                    }
                };
                let node_of =
                    |c: BoxId| tid[c as usize].filter(|l| l.tree == which).map(|l| l.node);
                for (i, &caption) in plan.top.iter().enumerate() {
                    if let Some(n) = node_of(caption) {
                        place(taffy, n, i as u32, 1, 0, plan.columns);
                        items.push(n);
                    }
                }
                for p in &plan.placements {
                    if let Some(n) = node_of(p.cell) {
                        place(taffy, n, p.row + first_row, p.rows, p.col, p.cols);
                        items.push(n);
                    }
                }
                for (i, &caption) in plan.bottom.iter().enumerate() {
                    if let Some(n) = node_of(caption) {
                        place(taffy, n, first_row + plan.rows + i as u32, 1, 0, plan.columns);
                        items.push(n);
                    }
                }
                style.grid_template_columns = (0..plan.columns)
                    .map(|_| {
                        taffy::style::GridTemplateComponent::Single(taffy::style_helpers::auto::<
                            taffy::style::TrackSizingFunction,
                        >())
                    })
                    .collect();
                // A table with no width of its own takes the width its
                // columns need; one with a width spreads the columns over it.
                if width_auto {
                    style.justify_content = AlignContent::START;
                }
                // The border models (CSS 2.1 §17.6).
                let table_styles = style_for(id);
                if first_ident(&table_styles, "border-collapse").as_deref() == Some("collapse") {
                    let cells = collapse_borders(tree, &style_for, ctx, id, &plan);
                    let (mut top, mut right, mut bottom, mut left) =
                        (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    let mut ordered: Vec<(&BoxId, &CollapsedBorder)> = cells.iter().collect();
                    ordered.sort_by_key(|(id, _)| **id);
                    for (&cell, border) in ordered {
                        if let Some(n) = node_of(cell) {
                            if let Ok(current) = taffy.style(n) {
                                let mut st = current.clone();
                                st.border = Rect {
                                    top: LengthPercentage::length(border.sides[0].width / 2.0),
                                    right: LengthPercentage::length(border.sides[1].width / 2.0),
                                    bottom: LengthPercentage::length(border.sides[2].width / 2.0),
                                    left: LengthPercentage::length(border.sides[3].width / 2.0),
                                };
                                let _ = taffy.set_style(n, st);
                            }
                        }
                        let w = border.sides.map(|s| s.width / 2.0);
                        if border.outer[0] {
                            top = top.max(w[0]);
                        }
                        if border.outer[1] {
                            right = right.max(w[1]);
                        }
                        if border.outer[2] {
                            bottom = bottom.max(w[2]);
                        }
                        if border.outer[3] {
                            left = left.max(w[3]);
                        }
                    }
                    // The table has no padding, and a border of half its
                    // outer collapsed borders (CSS 2.1 §17.6.2).
                    style.padding = Rect::zero();
                    style.border = Rect {
                        top: LengthPercentage::length(top),
                        right: LengthPercentage::length(right),
                        bottom: LengthPercentage::length(bottom),
                        left: LengthPercentage::length(left),
                    };
                    style.gap = Size::zero();
                    collapsed.extend(cells);
                    collapsed_tables.insert(id);
                } else if let Some((h, v)) = border_spacing(&table_styles, ctx) {
                    // Separated borders: the spacing is between the cells and
                    // between the cells and the table's edge (§17.6.1).
                    style.gap = Size {
                        width: LengthPercentage::length(h),
                        height: LengthPercentage::length(v),
                    };
                    let add = |lp: LengthPercentage, by: f32| {
                        let raw = lp.into_raw();
                        if raw.tag() == taffy::CompactLength::LENGTH_TAG {
                            LengthPercentage::length(raw.value() + by)
                        } else {
                            lp
                        }
                    };
                    style.padding = Rect {
                        top: add(style.padding.top, v),
                        bottom: add(style.padding.bottom, v),
                        left: add(style.padding.left, h),
                        right: add(style.padding.right, h),
                    };
                }
                child_taffy_nodes = items;
            }
        }
        // A multi-column box lays its content out in one column of the column
        // width, the flow node; the columns are cut from it.
        let styles_for_cols =
            (!matches!(node.kind, BoxKind::AnonymousBlock)).then(|| style_for(id));
        let multicol = styles_for_cols
            .as_ref()
            .filter(|_| {
                !is_table && matches!(node.inside, DisplayInside::Flow | DisplayInside::FlowRoot)
            })
            .and_then(|s| read_columns(s, ctx));
        let context_block = id;
        let leaf_context =
            |taffy: &mut TaffyTree<NodeCtx>, style: TaffyStyle, leaves: &mut Vec<Loc>| {
                if let Some(img) = replaced {
                    let n = taffy
                        .new_leaf_with_context(style, NodeCtx::Replaced(img))
                        .expect("taffy leaf");
                    return n;
                }
                match inline_context(
                    tree,
                    &style_for,
                    ctx,
                    hooks,
                    &atomic_tree,
                    id,
                    context_block,
                    &inherited[id as usize],
                ) {
                    // A block of text is a leaf Taffy asks the inline
                    // formatter to size.
                    Some(inline) => {
                        let n = taffy
                            .new_leaf_with_context(style, NodeCtx::Inline(inline))
                            .expect("taffy leaf");
                        leaves.push(Loc {
                            tree: which,
                            node: n,
                        });
                        n
                    },
                    None => taffy.new_leaf(style).expect("taffy leaf"),
                }
            };
        let new_node = if let Some((count, width, gap)) = multicol {
            let mut flow_style = base_style();
            flow_style.display = Display::Block;
            flow_style.box_sizing = BoxSizing::BorderBox;
            let n = count.unwrap_or(1).max(1);
            flow_style.size = Size {
                width: Dimension::percent(1.0 / n as f32),
                height: Dimension::auto(),
            };
            flow_style.padding.right = LengthPercentage::length(gap * (n - 1) as f32 / n as f32);
            let flow = if child_taffy_nodes.is_empty() {
                leaf_context(taffy, flow_style, &mut leaves)
            } else {
                taffy
                    .new_with_children(flow_style, &child_taffy_nodes)
                    .expect("taffy node")
            };
            // The multi-column box establishes a block formatting context.
            if style.display == Display::Block {
                style.display = Display::FlowRoot;
            }
            let outer = taffy.new_with_children(style, &[flow]).expect("taffy node");
            multicols.push(MultiCol {
                source: id,
                loc: Loc {
                    tree: which,
                    node: outer,
                },
                flow,
                count,
                width,
                gap,
                state: Columns {
                    count: n,
                    width: 0.0,
                    gap,
                    height: None,
                    breaks: vec![0.0],
                },
            });
            outer
        } else if child_taffy_nodes.is_empty() {
            leaf_context(taffy, style, &mut leaves)
        } else {
            taffy
                .new_with_children(style, &child_taffy_nodes)
                .expect("taffy node")
        };
        if is_atomic_root {
            if let Some(meta) = atomic_meta[which - 1].as_mut() {
                meta.0 = new_node;
            }
        }
        tid[id as usize] = Some(Loc {
            tree: which,
            node: new_node,
        });
    }

    let engine = Engine {
        measure,
        atomic: trees
            .into_iter()
            .zip(atomic_meta)
            .map(|(taffy, meta)| {
                let (root, margin, width_auto) =
                    meta.unwrap_or((NodeId::from(0u64), [Lp::default(); 4], true));
                std::cell::RefCell::new(AtomicTree {
                    taffy,
                    root,
                    margin,
                    width_auto,
                })
            })
            .collect(),
        exclusions: std::cell::RefCell::new(std::collections::HashMap::new()),
        sizes: std::cell::RefCell::new(std::collections::HashMap::new()),
    };
    let statics = Statics::new(tree, &style_for, &parts, &order, &tid);
    let page = Area {
        x: 0.0,
        y: 0.0,
        w: available.width,
        h: available.height,
    };
    let mut out = LayoutResult::default();
    let mut last_content: std::collections::HashMap<BoxId, Area> = std::collections::HashMap::new();
    for pass in 0..MAX_LAYOUT_PASSES {
        if let Some(root_node) = tid[BoxTree::ROOT as usize] {
            let _ = main.compute_layout_with_measure(
                root_node.node,
                Size {
                    width: AvailableSpace::Definite(available.width),
                    height: AvailableSpace::MaxContent,
                },
                |inputs, _node, context, style| {
                    // taffy 0.14 hands the whole leaf to this function: padding,
                    // border and min/max sizes are applied by `compute_leaf_layout`,
                    // as taffy did around the measure function before.
                    taffy::compute_leaf_layout(
                        inputs,
                        style,
                        |_, _| 0.0,
                        |known, space| engine.measure_node(known, space, context),
                    )
                },
            );
        }
        out = LayoutResult {
            boxes: vec![LayoutBox::zero(); tree.boxes.len()],
            ..LayoutResult::default()
        };
        let mut walk = Walk {
            tree,
            main: &main,
            engine: &engine,
            tid: &tid,
            pos: &positions,
            page,
            multicol_flow: multicols
                .iter()
                .map(|m| (m.source, (m.loc.tree, m.flow)))
                .collect(),
            content: std::collections::HashMap::new(),
            margins: std::collections::HashMap::new(),
            placed: std::collections::HashMap::new(),
            out: &mut out,
        };
        walk.visit(BoxTree::ROOT, 0.0, 0.0, available.width, page, page, page, None);
        let content = std::mem::take(&mut walk.content);
        let margins = std::mem::take(&mut walk.margins);
        last_content = content.clone();
        // Settle the floats and the columns from where this pass put things.
        let exclusions = statics.exclusions(&out, &content, &margins);
        let mut changed = !same_exclusions(&engine.exclusions.borrow(), &exclusions);
        let mut column_changes: Vec<(usize, Columns)> = Vec::new();
        for (i, m) in multicols.iter().enumerate() {
            let next = settle_columns(m, tree, &statics, &out, &content);
            if next != m.state {
                column_changes.push((i, next));
            }
        }
        changed |= !column_changes.is_empty();
        if !changed {
            break;
        }
        if pass + 1 == MAX_LAYOUT_PASSES {
            warn_unsupported(
                "the text beside the floats or in the columns did not settle; lines may overlap \
                 a float or cross a column"
                    .into(),
            );
            break;
        }
        *engine.exclusions.borrow_mut() = exclusions;
        engine.sizes.borrow_mut().clear();
        for (i, next) in column_changes {
            let m = &mut multicols[i];
            let taffy = if m.loc.tree == 0 {
                &mut main
            } else {
                // Columns inside an atomic inline are settled in its tree.
                let mut a = engine.atomic[m.loc.tree - 1].borrow_mut();
                apply_columns(&mut a.taffy, m.flow, &next);
                m.state = next;
                continue;
            };
            apply_columns(taffy, m.flow, &next);
            m.state = next;
        }
        for loc in &leaves {
            if loc.tree == 0 {
                let _ = main.mark_dirty(loc.node);
            } else {
                let _ = engine.atomic[loc.tree - 1]
                    .borrow_mut()
                    .taffy
                    .mark_dirty(loc.node);
            }
        }
    }
    for m in &multicols {
        if m.state.breaks.len() > 1 && m.state.height.is_some_and(|h| h > available.height + 0.5) {
            warn_unsupported(
                "a multi-column box taller than a page is balanced as one box: its columns are \
                 not filled page by page"
                    .into(),
            );
        }
        if let Some(area) = last_content.get(&m.source) {
            cut_columns(m, tree, &style_for, ctx, area.y, &mut out);
        }
    }
    // A row, or a group of rows, has no box Taffy lays out: it covers its cells.
    for id in tree.iter_ids().into_iter().rev() {
        if !matches!(parts[id as usize], Some(TablePart::Row | TablePart::RowGroup))
            || tid[id as usize].is_some()
        {
            continue;
        }
        let (mut x0, mut y0, mut x1, mut y1) =
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &child in &tree.get(id).children {
            let b = out.boxes[child as usize];
            if b.width > 0.0 || b.height > 0.0 {
                x0 = x0.min(b.x);
                y0 = y0.min(b.y);
                x1 = x1.max(b.x + b.width);
                y1 = y1.max(b.y + b.height);
            }
        }
        out.boxes[id as usize] = if x0.is_finite() {
            LayoutBox {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            }
        } else {
            LayoutBox::zero()
        };
    }
    out.collapsed = collapsed;
    out.collapsed_tables = collapsed_tables;
    out
}

/// Say that a float with text before it in its block is placed below that
/// text: the text is a block of its own here, which ends its line, where CSS
/// 2.1 §9.5 would place the float on the current line.
fn float_inside_a_line<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(BoxId) -> ComputedStyles<'sty>,
    id: BoxId,
) {
    let Some(parent) = tree.get(id).parent else {
        return;
    };
    if super::floats::read_float(&style_for(id)) == super::floats::FloatSide::None {
        return;
    }
    let siblings = &tree.get(parent).children;
    let Some(at) = siblings.iter().position(|&c| c == id) else {
        return;
    };
    let has_text = |c: BoxId| {
        let mut stack = vec![c];
        while let Some(b) = stack.pop() {
            if let BoxKind::Text(t) = &tree.get(b).kind {
                if !t.trim().is_empty() {
                    return true;
                }
            }
            if matches!(tree.get(b).outside, DisplayOutside::Inline) || b == c {
                stack.extend(tree.get(b).children.iter().copied());
            }
        }
        false
    };
    let anonymous_text =
        |c: &BoxId| matches!(tree.get(*c).kind, BoxKind::AnonymousBlock) && has_text(*c);
    // Text before the float in its block ends its line here: the float goes
    // below it, where CSS would place it on that line.
    if at > 0 && anonymous_text(&siblings[at - 1]) {
        warn_unsupported(
            "a float after text in a line is placed below the text before it, not on its line"
                .into(),
        );
    }
}

/// Whether two sets of exclusions are the same, to a hundredth of a px.
fn same_exclusions(
    a: &std::collections::HashMap<BoxId, Vec<Exclusion>>,
    b: &std::collections::HashMap<BoxId, Vec<Exclusion>>,
) -> bool {
    let near = |x: f32, y: f32| (x - y).abs() < 0.01;
    a.len() == b.len()
        && a.iter().all(|(k, va)| {
            b.get(k).is_some_and(|vb| {
                va.len() == vb.len()
                    && va.iter().zip(vb).all(|(p, q)| {
                        near(p.top, q.top)
                            && near(p.bottom, q.bottom)
                            && near(p.left, q.left)
                            && near(p.right, q.right)
                    })
            })
        })
}

/// `border-spacing`: one length for both directions, or the horizontal then
/// the vertical one (CSS 2.1 §17.6.1).
fn border_spacing(styles: &ComputedStyles<'_>, ctx: &CalcContext) -> Option<(f32, f32)> {
    let rv = styles.get("border-spacing")?;
    let lengths: Vec<f32> = rv
        .value
        .iter()
        .filter(|cv| !matches!(cv, ComponentValue::Token(Token::Whitespace)))
        .map(|cv| match cv {
            ComponentValue::Token(Token::Dimension { value, unit }) => {
                crate::html_css::css::calc::Unit::parse(unit)
                    .map(|u| u.to_px(value.value as f32, ctx))
            },
            ComponentValue::Token(Token::Number(n)) if n.value == 0.0 => Some(0.0),
            _ => None,
        })
        .collect::<Option<Vec<f32>>>()?;
    let ok = |v: f32| v.is_finite() && v >= 0.0;
    match lengths.as_slice() {
        [a] if ok(*a) => Some((*a, *a)),
        [h, v] if ok(*h) && ok(*v) => Some((*h, *v)),
        _ => None,
    }
}

/// The border each cell of a table in the collapsing border model draws: on
/// each side, the winner among its own border, the borders of the cells it
/// meets there, and on a row's edge the row's, on the table's edge the
/// table's (CSS 2.1 §17.6.2.1).
fn collapse_borders<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(BoxId) -> ComputedStyles<'sty>,
    ctx: &CalcContext,
    table: BoxId,
    plan: &TablePlan,
) -> std::collections::HashMap<BoxId, CollapsedBorder> {
    use super::borders::{resolve_collapsed, BorderOrigin};
    let own: std::collections::HashMap<BoxId, [BorderSide; 4]> = plan
        .placements
        .iter()
        .map(|p| (p.cell, border_sides(&style_for(p.cell), ctx)))
        .collect();
    let table_sides = border_sides(&style_for(table), ctx);
    let row_sides = |cell: BoxId| -> Option<[BorderSide; 4]> {
        let parent = tree.get(cell).parent?;
        (tree.get(parent).tag.as_deref() == Some("tr")
            || first_ident(&style_for(parent), "display").as_deref() == Some("table-row"))
        .then(|| border_sides(&style_for(parent), ctx))
    };
    let rows = plan.rows.max(1);
    let columns = plan.columns.max(1);
    let overlaps = |a0: u32, a1: u32, b0: u32, b1: u32| a0 < b1 && b0 < a1;
    // The cells by the row they start and end in, so that a cell's
    // neighbours are looked for among the cells of one row, not all of them.
    let mut starting: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    let mut ending: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    let mut in_row: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    for (i, q) in plan.placements.iter().enumerate() {
        starting.entry(q.row).or_default().push(i);
        ending.entry(q.row + q.rows).or_default().push(i);
        in_row.entry(q.row).or_default().push(i);
    }
    let tall: Vec<usize> = (0..plan.placements.len())
        .filter(|&i| plan.placements[i].rows > 1)
        .collect();
    let mut out = std::collections::HashMap::new();
    for p in &plan.placements {
        let mine = own[&p.cell];
        let row = row_sides(p.cell);
        let mut sides = [BorderSide::NONE; 4];
        let mut outer = [false; 4];
        for side in 0..4 {
            // The neighbours across this side, and whether the neighbour is
            // before this cell (above or to the left), which wins a tie.
            let (edge_outer, neighbours_before): (bool, bool) = match side {
                0 => (p.row == 0, true),
                1 => (p.col + p.cols >= columns, false),
                2 => (p.row + p.rows >= rows, false),
                _ => (p.col == 0, true),
            };
            let opposite = (side + 2) % 4;
            // Above: the cells that end where this one starts; below: those
            // that start where it ends; beside: those that start in a row it
            // spans.
            let pool: Vec<usize> = match side {
                0 => ending.get(&p.row).cloned().unwrap_or_default(),
                2 => starting.get(&(p.row + p.rows)).cloned().unwrap_or_default(),
                _ => (0..p.rows.min(rows))
                    .flat_map(|r| in_row.get(&(p.row + r)).cloned().unwrap_or_default())
                    .collect(),
            };
            // Beside it too: a cell that starts above and reaches down into it.
            let spanning_in: Vec<usize> = if side == 1 || side == 3 {
                tall.iter()
                    .copied()
                    .filter(|&i| {
                        let q = &plan.placements[i];
                        q.row < p.row && q.row + q.rows > p.row
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let neighbours: Vec<BorderSide> = pool
                .iter()
                .chain(&spanning_in)
                .map(|&i| &plan.placements[i])
                .filter(|q| q.cell != p.cell)
                .filter(|q| match side {
                    0 => {
                        q.row + q.rows == p.row
                            && overlaps(q.col, q.col + q.cols, p.col, p.col + p.cols)
                    },
                    1 => {
                        q.col == p.col + p.cols
                            && overlaps(q.row, q.row + q.rows, p.row, p.row + p.rows)
                    },
                    2 => {
                        q.row == p.row + p.rows
                            && overlaps(q.col, q.col + q.cols, p.col, p.col + p.cols)
                    },
                    _ => {
                        q.col + q.cols == p.col
                            && overlaps(q.row, q.row + q.rows, p.row, p.row + p.rows)
                    },
                })
                .map(|q| own[&q.cell][opposite])
                .collect();
            let mut candidates: Vec<(BorderSide, BorderOrigin)> = Vec::new();
            if neighbours_before {
                candidates.extend(neighbours.iter().map(|&n| (n, BorderOrigin::Cell)));
                candidates.push((mine[side], BorderOrigin::Cell));
            } else {
                candidates.push((mine[side], BorderOrigin::Cell));
                candidates.extend(neighbours.iter().map(|&n| (n, BorderOrigin::Cell)));
            }
            if let Some(r) = row {
                if side == 0 || side == 2 || (side == 3 && p.col == 0) || (side == 1 && edge_outer)
                {
                    candidates.push((r[side], BorderOrigin::Row));
                }
            }
            if edge_outer {
                candidates.push((table_sides[side], BorderOrigin::Table));
            }
            sides[side] = resolve_collapsed(&candidates);
            outer[side] = edge_outer;
        }
        out.insert(p.cell, CollapsedBorder { sides, outer });
    }
    out
}

/// `column-count`, `column-width` and `column-gap` of a multi-column box,
/// when it is one: `(count, width, gap)`.
fn read_columns(
    styles: &ComputedStyles<'_>,
    ctx: &CalcContext,
) -> Option<(Option<u32>, Option<f32>, f32)> {
    let mut count: Option<u32> = None;
    let mut width: Option<f32> = None;
    let mut read = |cv: &ComponentValue<'_>| match cv {
        ComponentValue::Token(Token::Number(n)) if n.is_integer && n.value >= 1.0 => {
            count = Some(n.value.min(1000.0) as u32);
        },
        ComponentValue::Token(Token::Dimension { value, unit }) => {
            if let Some(u) = crate::html_css::css::calc::Unit::parse(unit) {
                let px = u.to_px(value.value as f32, ctx);
                if px.is_finite() && px > 0.0 {
                    width = Some(px);
                }
            }
        },
        _ => {},
    };
    for prop in ["columns", "column-count", "column-width"] {
        if let Some(rv) = styles.get(prop) {
            for cv in &rv.value {
                read(cv);
            }
        }
    }
    if count.is_none() && width.is_none() {
        return None;
    }
    // `normal` is 1em (CSS Multi-column 1 §4.1).
    let gap = match length_value(styles, "column-gap", ctx) {
        Some(LengthOrPercent::Length(px)) if px >= 0.0 => px,
        _ => ctx.font_size_px,
    };
    for (prop, what) in [
        ("column-rule", "column-rule is not painted"),
        ("column-rule-style", "column-rule is not painted"),
    ] {
        if first_ident(styles, prop).is_some_and(|v| v != "none" && v != "hidden") {
            warn_unsupported(what.into());
        }
    }
    if first_ident(styles, "column-span").as_deref() == Some("all") {
        warn_unsupported("column-span: all is not laid out: the box stays in its column".into());
    }
    Some((count, width, gap))
}

/// Give the flow node of a multi-column box the column width and height.
fn apply_columns(taffy: &mut TaffyTree<NodeCtx>, flow: NodeId, cols: &Columns) {
    if let Ok(current) = taffy.style(flow) {
        let mut st = current.clone();
        let n = cols.count.max(1) as f32;
        st.size = Size {
            width: Dimension::percent(1.0 / n),
            height: cols.height.map_or(Dimension::auto(), Dimension::length),
        };
        st.padding.right = LengthPercentage::length(cols.gap * (n - 1.0) / n);
        let _ = taffy.set_style(flow, st);
    }
}

/// The columns of a multi-column box from where the last pass laid its
/// content out in one column (CSS Multi-column 1 §3.4 for the count and
/// width; the content is balanced, `column-fill: balance`, into columns as
/// short as lets it fit in that many, a line or an unbreakable box never cut).
fn settle_columns(
    m: &MultiCol,
    tree: &BoxTree,
    statics: &Statics,
    out: &LayoutResult,
    content: &std::collections::HashMap<BoxId, Area>,
) -> Columns {
    let Some(area) = content.get(&m.source) else {
        return m.state.clone();
    };
    let u = area.w;
    let gap = m.gap;
    let count = match (m.count, m.width) {
        (Some(n), None) => n,
        (None, Some(w)) => (((u + gap) / (w + gap)).floor() as u32).max(1),
        (Some(n), Some(w)) => n.min(((u + gap) / (w + gap)).floor() as u32).max(1),
        (None, None) => 1,
    };
    let width = ((u + gap) / count as f32 - gap).max(0.0);
    // The pieces that may not be cut: every line, and every box of the flow
    // that holds no line and no laid-out box.
    let top = area.y;
    let mut atoms: Vec<(f32, f32)> = Vec::new();
    let inside_list = statics.subtree(tree, m.source);
    let inside: std::collections::HashSet<BoxId> = inside_list.iter().copied().collect();
    let line_blocks: std::collections::HashSet<BoxId> = out.lines.iter().map(|l| l.block).collect();
    for line in &out.lines {
        if inside.contains(&line.block) && !out.hosted.contains_key(&line.block) {
            atoms.push((line.y - top, line.y + line.height - top));
        }
    }
    for &id in &inside_list {
        if id == m.source || !statics.leaf[id as usize] || out.hosted.contains_key(&id) {
            continue;
        }
        let b = out.boxes[id as usize];
        if b.height > 0.0 && !line_blocks.contains(&id) {
            atoms.push((b.y - top, b.y + b.height - top));
        }
    }
    atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total = atoms.iter().map(|a| a.1).fold(0.0f32, f32::max);
    let tallest = atoms.iter().map(|a| a.1 - a.0).fold(0.0f32, f32::max);
    let starts = |height: f32| -> Vec<f32> {
        let mut starts = vec![0.0f32];
        for &(t, b) in &atoms {
            let start = *starts.last().expect("one column");
            if b - start > height + 1e-3 && t > start + 1e-3 {
                starts.push(t);
            }
        }
        starts
    };
    let (mut lo, mut hi) = (tallest, total.max(tallest));
    if count > 1 && !atoms.is_empty() {
        for _ in 0..40 {
            let mid = (lo + hi) / 2.0;
            if starts(mid).len() as u32 <= count {
                hi = mid;
            } else {
                lo = mid;
            }
            if hi - lo < 0.01 {
                break;
            }
        }
    }
    let breaks = if count > 1 { starts(hi) } else { vec![0.0] };
    // The columns are as tall as the tallest of them.
    let mut height = 0.0f32;
    for (k, &start) in breaks.iter().enumerate() {
        let end = breaks.get(k + 1).copied().unwrap_or(f32::INFINITY);
        for &(t, b) in &atoms {
            if t >= start - 1e-3 && t < end - 1e-3 {
                height = height.max(b - start);
            }
        }
    }
    Columns {
        count,
        width,
        gap,
        height: Some(if count > 1 { height } else { total }),
        breaks,
    }
    .rounded(&m.state)
}

impl Columns {
    /// `self`, unless it is the same as `before` to a hundredth of a px: then
    /// `before`, so that a pass that moved nothing is seen to.
    fn rounded(self, before: &Columns) -> Columns {
        let near = |a: f32, b: f32| (a - b).abs() < 0.01;
        let same = self.count == before.count
            && near(self.width, before.width)
            && match (self.height, before.height) {
                (Some(a), Some(b)) => near(a, b),
                (None, None) => true,
                _ => false,
            }
            && self.breaks.len() == before.breaks.len()
            && self
                .breaks
                .iter()
                .zip(&before.breaks)
                .all(|(a, b)| near(*a, *b));
        if same {
            before.clone()
        } else {
            self
        }
    }
}

/// Move what a multi-column box holds from its one column into its columns:
/// each box and line goes to the column its top is in. `origin` is the top
/// of the one column.
fn cut_columns<'sty>(
    m: &MultiCol,
    tree: &BoxTree,
    style_for: &impl Fn(BoxId) -> ComputedStyles<'sty>,
    ctx: &CalcContext,
    origin: f32,
    out: &mut LayoutResult,
) {
    let cols = &m.state;
    if cols.breaks.len() <= 1 {
        return;
    }
    let mut inside: Vec<BoxId> = Vec::new();
    let mut stack = tree.get(m.source).children.clone();
    while let Some(id) = stack.pop() {
        inside.push(id);
        stack.extend(tree.get(id).children.iter().copied());
    }
    let column_of = |y: f32| -> usize {
        cols.breaks
            .iter()
            .rposition(|&b| b <= y - origin + 1e-3)
            .unwrap_or(0)
    };
    let step = cols.width + cols.gap;
    let column_bottom = origin + cols.height.unwrap_or(f32::INFINITY);
    for &id in &inside {
        let b = out.boxes[id as usize];
        if b.width <= 0.0 && b.height <= 0.0 {
            continue;
        }
        let k = column_of(b.y);
        let mut moved = LayoutBox {
            x: b.x + k as f32 * step,
            y: b.y - cols.breaks[k],
            ..b
        };
        if moved.y + moved.height > column_bottom + 0.5 {
            let styles = style_for(id);
            if tree.get(id).element.is_some()
                && (styles.get("background-color").is_some()
                    || border_sides(&styles, ctx).iter().any(|s| s.width > 0.0))
            {
                warn_unsupported(
                    "a box that a column break splits keeps its background and border in the \
                     column it starts in"
                        .into(),
                );
            }
            moved.height = (column_bottom - moved.y).max(0.0);
        }
        out.boxes[id as usize] = moved;
    }
    let in_flow: std::collections::HashSet<BoxId> =
        inside.iter().copied().chain([m.source]).collect();
    for line in &mut out.lines {
        if !in_flow.contains(&line.block) {
            continue;
        }
        let k = column_of(line.y);
        let dx = k as f32 * step;
        line.y -= cols.breaks[k];
        for p in &mut line.pieces {
            p.x += dx;
        }
        for f in &mut line.boxes {
            f.x += dx;
        }
    }
}

/// How a box is positioned (CSS Positioned Layout 3 §2).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum PosKind {
    #[default]
    Static,
    Relative,
    Absolute,
    Fixed,
    Sticky,
}

/// The offsets of a positioned box, `None` for `auto`.
#[derive(Clone, Copy, Default)]
struct Insets {
    left: Option<LengthOrPercent>,
    right: Option<LengthOrPercent>,
    top: Option<LengthOrPercent>,
    bottom: Option<LengthOrPercent>,
}

#[derive(Clone, Copy, Default)]
struct PosInfo {
    kind: PosKind,
    insets: Insets,
}

/// The `position` of a box and the offsets that go with it.
fn position_info(styles: &ComputedStyles<'_>, ctx: &CalcContext) -> PosInfo {
    let kind = match first_ident(styles, "position").as_deref() {
        Some("relative") => PosKind::Relative,
        Some("absolute") => PosKind::Absolute,
        Some("fixed") => PosKind::Fixed,
        Some("sticky") => PosKind::Sticky,
        _ => PosKind::Static,
    };
    if kind == PosKind::Static {
        return PosInfo::default();
    }
    let side = |prop: &str| {
        if is_auto(styles, prop) {
            None
        } else {
            length_value(styles, prop, ctx)
        }
    };
    PosInfo {
        kind,
        insets: Insets {
            left: side("left"),
            right: side("right"),
            top: side("top"),
            bottom: side("bottom"),
        },
    }
}

/// A rectangle in the laid-out document, px.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Area {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

/// How far an absolute box Taffy placed from the padding box `taffy_area` of
/// its parent moves to be placed from `block`, the padding box of its
/// containing block (the nearest positioned ancestor, else the page's content
/// area): the same offsets, from another box. A percentage offset is a share
/// of the containing block, not of the parent. A box with no offset on an axis
/// is where the flow would have put it. The box's own size is the one Taffy
/// worked out against the parent.
fn containing_block_shift(insets: &Insets, taffy_area: Area, block: Area) -> (f32, f32) {
    let share = |v: LengthOrPercent| match v {
        LengthOrPercent::Percent(p) => p / 100.0,
        LengthOrPercent::Length(_) => 0.0,
    };
    let axis = |near: Option<LengthOrPercent>,
                far: Option<LengthOrPercent>,
                from: f32,
                from_block: f32,
                size: f32,
                size_block: f32| {
        if let Some(n) = near {
            (from_block - from) + share(n) * (size_block - size)
        } else if let Some(f) = far {
            (from_block + size_block - from - size) - share(f) * (size_block - size)
        } else {
            0.0
        }
    };
    let dx = axis(insets.left, insets.right, taffy_area.x, block.x, taffy_area.w, block.w);
    let dy = axis(insets.top, insets.bottom, taffy_area.y, block.y, taffy_area.h, block.h);
    (if dx.is_finite() { dx } else { 0.0 }, if dy.is_finite() { dy } else { 0.0 })
}

/// How far a sticky box moves (CSS Positioned Layout 3 §3.4). A page is not
/// scrolled, so the scrollport is the page's content area at its first
/// scroll position: a box closer to an edge than its inset is moved in to
/// the inset, never out of its containing block `cb`. Percentages are of
/// the scrollport.
fn sticky_shift(insets: &Insets, b: Area, cb: Area, port: Area) -> (f32, f32) {
    let px = |v: LengthOrPercent, of: f32| match v {
        LengthOrPercent::Length(px) => px,
        LengthOrPercent::Percent(p) => p / 100.0 * of,
    };
    let axis = |near: Option<LengthOrPercent>,
                far: Option<LengthOrPercent>,
                at: f32,
                size: f32,
                cb_at: f32,
                cb_size: f32,
                port_at: f32,
                port_size: f32| {
        if let Some(n) = near {
            let want = port_at + px(n, port_size) - at;
            let room = cb_at + cb_size - (at + size);
            let d = want.min(room).max(0.0);
            if d > 0.0 {
                return d;
            }
        }
        if let Some(f) = far {
            let want = port_at + port_size - px(f, port_size) - (at + size);
            let room = cb_at - at;
            return want.max(room).min(0.0);
        }
        0.0
    };
    let dx = axis(insets.left, insets.right, b.x, b.w, cb.x, cb.w, port.x, port.w);
    let dy = axis(insets.top, insets.bottom, b.y, b.h, cb.y, cb.h, port.y, port.h);
    (if dx.is_finite() { dx } else { 0.0 }, if dy.is_finite() { dy } else { 0.0 })
}

/// What layout knows of each box before any pass: its document order, the
/// block formatting context its content is in, and whether it floats.
struct Statics {
    /// Pre-order index.
    order: Vec<usize>,
    /// The box whose block formatting context the box is in.
    bfc: Vec<BoxId>,
    /// The box establishes a block formatting context of its own (CSS 2.1
    /// §9.4.1).
    establishes: Vec<bool>,
    /// `Some(true)` for a left float, `Some(false)` for a right one.
    float: Vec<Option<bool>>,
    /// The box has a Taffy node with no laid-out child.
    leaf: Vec<bool>,
}

impl Statics {
    fn new<'sty>(
        tree: &BoxTree,
        style_for: &impl Fn(BoxId) -> ComputedStyles<'sty>,
        parts: &[Option<TablePart>],
        order: &[BoxId],
        tid: &[Option<Loc>],
    ) -> Self {
        let n = tree.boxes.len();
        let mut s = Statics {
            order: vec![0; n],
            bfc: vec![BoxTree::ROOT; n],
            establishes: vec![false; n],
            float: vec![None; n],
            leaf: vec![false; n],
        };
        for (i, &id) in order.iter().enumerate() {
            s.order[id as usize] = i;
        }
        for &id in order {
            let node = tree.get(id);
            let mut establishes = id == BoxTree::ROOT;
            if matches!(node.kind, BoxKind::Element) && tid[id as usize].is_some() {
                let styles = style_for(id);
                let position = first_ident(&styles, "position");
                let floats = match first_ident(&styles, "float").as_deref() {
                    Some("left") => Some(true),
                    Some("right") => Some(false),
                    _ => None,
                }
                .filter(|_| !matches!(position.as_deref(), Some("absolute" | "fixed")));
                s.float[id as usize] = floats;
                let parent_lays_out_items = node.parent.is_some_and(|p| {
                    matches!(tree.get(p).inside, DisplayInside::Flex | DisplayInside::Grid)
                });
                let overflow =
                    first_ident(&styles, "overflow").is_some_and(|v| v != "visible" && v != "clip");
                establishes = floats.is_some()
                    || matches!(position.as_deref(), Some("absolute" | "fixed"))
                    || matches!(
                        node.inside,
                        DisplayInside::FlowRoot
                            | DisplayInside::InlineBlock
                            | DisplayInside::Flex
                            | DisplayInside::Grid
                            | DisplayInside::Table
                    )
                    || is_atomic_tree_root(node)
                    || parent_lays_out_items
                    || matches!(parts[id as usize], Some(TablePart::Cell | TablePart::Caption))
                    || overflow
                    || read_columns_quiet(&styles);
            }
            s.establishes[id as usize] = establishes;
            if let Some(p) = node.parent {
                s.bfc[id as usize] = if s.establishes[p as usize] {
                    p
                } else {
                    s.bfc[p as usize]
                };
            }
            if let Some(loc) = tid[id as usize] {
                s.leaf[id as usize] = !node
                    .children
                    .iter()
                    .any(|&c| tid[c as usize].is_some_and(|l| l.tree == loc.tree));
            }
        }
        s
    }

    /// `id` and every box under it.
    fn subtree(&self, tree: &BoxTree, id: BoxId) -> Vec<BoxId> {
        let mut out = vec![id];
        let mut i = 0;
        while i < out.len() {
            out.extend(tree.get(out[i]).children.iter().copied());
            i += 1;
        }
        out
    }

    /// The floats each block of text keeps clear of, from where the last pass
    /// put them: the floats of the block's formatting context that come
    /// before it in the document and reach below its top (CSS 2.1 §9.5).
    fn exclusions(
        &self,
        out: &LayoutResult,
        content: &std::collections::HashMap<BoxId, Area>,
        margins: &std::collections::HashMap<BoxId, [f32; 4]>,
    ) -> std::collections::HashMap<BoxId, Vec<Exclusion>> {
        let mut floats: std::collections::HashMap<BoxId, Vec<(usize, Area, bool)>> =
            std::collections::HashMap::new();
        for (id, side) in self.float.iter().enumerate() {
            let Some(left) = *side else {
                continue;
            };
            let b = out.boxes[id];
            if b.width <= 0.0 && b.height <= 0.0 {
                continue;
            }
            let m = margins.get(&(id as BoxId)).copied().unwrap_or([0.0; 4]);
            let rect = Area {
                x: b.x - m[3],
                y: b.y - m[0],
                w: b.width + m[1] + m[3],
                h: b.height + m[0] + m[2],
            };
            floats
                .entry(self.bfc[id])
                .or_default()
                .push((self.order[id], rect, left));
        }
        let mut found: std::collections::HashMap<BoxId, Vec<Exclusion>> =
            std::collections::HashMap::new();
        if floats.is_empty() {
            return found;
        }
        let mut blocks: Vec<BoxId> = out.lines.iter().map(|l| l.block).collect();
        blocks.sort_unstable();
        blocks.dedup();
        for block in blocks {
            if self.establishes[block as usize] {
                continue;
            }
            let (Some(c), Some(list)) =
                (content.get(&block), floats.get(&self.bfc[block as usize]))
            else {
                continue;
            };
            let mut here: Vec<Exclusion> = Vec::new();
            for &(at, f, left) in list {
                if at >= self.order[block as usize] || f.y + f.h <= c.y + 1e-3 {
                    continue;
                }
                let (l, r) = if left {
                    ((f.x + f.w - c.x).min(c.w), 0.0)
                } else {
                    (0.0, (c.x + c.w - f.x).min(c.w))
                };
                if l <= 0.0 && r <= 0.0 {
                    continue;
                }
                here.push(Exclusion {
                    top: f.y - c.y,
                    bottom: f.y + f.h - c.y,
                    left: l.max(0.0),
                    right: r.max(0.0),
                });
            }
            if !here.is_empty() {
                found.insert(block, here);
            }
        }
        found
    }
}

/// Whether a box is a multi-column box, without the warnings of reading it.
fn read_columns_quiet(styles: &ComputedStyles<'_>) -> bool {
    ["columns", "column-count", "column-width"].iter().any(|p| {
        styles.get(p).is_some_and(|rv| {
            rv.value.iter().any(|cv| {
                matches!(
                    cv,
                    ComponentValue::Token(Token::Number(_))
                        | ComponentValue::Token(Token::Dimension { .. })
                )
            })
        })
    })
}

/// An atomic inline as its line placed it.
#[derive(Clone, Copy)]
struct Placed {
    /// Top-left of its border box.
    x: f32,
    y: f32,
    /// Index of its line in [`LayoutResult::lines`].
    line: usize,
    size: AtomicSize,
}

/// Turns Taffy's parent-relative locations into positions in the document.
struct Walk<'a, 'm> {
    tree: &'a BoxTree,
    main: &'a TaffyTree<NodeCtx>,
    engine: &'a Engine<'m>,
    tid: &'a [Option<Loc>],
    pos: &'a [PosInfo],
    /// The page's content area: the containing block of a box with no
    /// positioned ancestor, and of a fixed one.
    page: Area,
    /// The flow node of each multi-column box.
    multicol_flow: std::collections::HashMap<BoxId, (usize, NodeId)>,
    /// The content box of each box Taffy laid out.
    content: std::collections::HashMap<BoxId, Area>,
    /// The margins of each box Taffy laid out, `[top, right, bottom, left]`.
    margins: std::collections::HashMap<BoxId, [f32; 4]>,
    /// Where each atomic inline was put by its line.
    placed: std::collections::HashMap<BoxId, Placed>,
    out: &'a mut LayoutResult,
}

impl Walk<'_, '_> {
    fn layout_of(&self, tree: usize, node: NodeId) -> Option<taffy::Layout> {
        if tree == 0 {
            self.main.layout(node).ok().copied()
        } else {
            self.engine.atomic[tree - 1]
                .borrow()
                .taffy
                .layout(node)
                .ok()
                .copied()
        }
    }

    fn has_parent(&self, loc: Loc) -> bool {
        if loc.tree == 0 {
            self.main.parent(loc.node).is_some()
        } else {
            self.engine.atomic[loc.tree - 1]
                .borrow()
                .taffy
                .parent(loc.node)
                .is_some()
        }
    }

    /// `(px, py)` is the document position of the border box of the nearest
    /// ancestor Taffy laid out and `parent_pad` its padding box; `block` is the
    /// padding box of the nearest positioned ancestor; `cb` the content box of
    /// the parent; `host` the line that holds the atomic inline this box is in.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &mut self,
        box_id: BoxId,
        px: f32,
        py: f32,
        pw: f32,
        parent_pad: Area,
        block: Area,
        cb: Area,
        host: Option<usize>,
    ) {
        let (mut self_x, mut self_y, mut self_width) = (px, py, pw);
        let (mut pad, mut block_for_children, mut cb_for_children) = (parent_pad, block, cb);
        let mut host = host;
        let (mut child_x, mut child_y) = (px, py);
        if let Some(loc) = self.tid[box_id as usize] {
            let atomic_root =
                loc.tree > 0 && self.engine.atomic[loc.tree - 1].borrow().root == loc.node;
            let layout = if atomic_root {
                // An atomic inline is where its line put it.
                let Some(placed) = self.placed.get(&box_id).copied() else {
                    warn_unsupported(
                        "an inline block that is in no line of text (the child of a flex or grid \
                         container, say) is not laid out"
                            .into(),
                    );
                    zero_subtree(self.tree, box_id, self.out);
                    return;
                };
                self.engine.settle(loc.tree - 1, &placed.size);
                host = Some(placed.line);
                let Some(layout) = self.layout_of(loc.tree, loc.node) else {
                    return;
                };
                self_x = placed.x - layout.location.x;
                self_y = placed.y - layout.location.y;
                Some(layout)
            } else {
                // A box with a Taffy node that no layout context holds (the
                // child of a table that is not a table part and has no row,
                // say) was never given a place: it and what it holds are left
                // out, and that is said, not painted over whatever is at the
                // origin.
                if box_id != BoxTree::ROOT && !self.has_parent(loc) {
                    warn_unsupported(
                        "a box outside any layout context (a table or row child that is not a \
                         table part) is not laid out"
                            .into(),
                    );
                    zero_subtree(self.tree, box_id, self.out);
                    return;
                }
                self.layout_of(loc.tree, loc.node)
            };
            if let Some(layout) = layout {
                self_x += layout.location.x;
                self_y += layout.location.y;
                self_width = layout.size.width;
                let info = self.pos[box_id as usize];
                if info.kind == PosKind::Relative && atomic_root {
                    // An atomic inline is moved by its relative offsets from
                    // where its line put it (CSS 2.1 §9.4.3); a percentage is
                    // of its containing block.
                    let px = |v: LengthOrPercent, of: f32| match v {
                        LengthOrPercent::Length(px) => px,
                        LengthOrPercent::Percent(p) => p / 100.0 * of,
                    };
                    let dx = match (info.insets.left, info.insets.right) {
                        (Some(l), _) => px(l, cb.w),
                        (None, Some(r)) => -px(r, cb.w),
                        _ => 0.0,
                    };
                    let dy = match (info.insets.top, info.insets.bottom) {
                        (Some(t), _) => px(t, cb.h),
                        (None, Some(b)) => -px(b, cb.h),
                        _ => 0.0,
                    };
                    if dx.is_finite() && dy.is_finite() {
                        self_x += dx;
                        self_y += dy;
                    }
                }
                if matches!(info.kind, PosKind::Absolute | PosKind::Fixed) && !atomic_root {
                    let target = if info.kind == PosKind::Fixed {
                        self.page
                    } else {
                        block
                    };
                    let (dx, dy) = containing_block_shift(&info.insets, parent_pad, target);
                    self_x += dx;
                    self_y += dy;
                }
                if info.kind == PosKind::Sticky {
                    let here = Area {
                        x: self_x,
                        y: self_y,
                        w: layout.size.width,
                        h: layout.size.height,
                    };
                    let (dx, dy) = sticky_shift(&info.insets, here, cb, self.page);
                    self_x += dx;
                    self_y += dy;
                }
                self.out.boxes[box_id as usize] = LayoutBox {
                    x: self_x,
                    y: self_y,
                    width: layout.size.width,
                    height: layout.size.height,
                };
                self.margins.insert(
                    box_id,
                    [
                        layout.margin.top,
                        layout.margin.right,
                        layout.margin.bottom,
                        layout.margin.left,
                    ],
                );
                pad = Area {
                    x: self_x + layout.border.left,
                    y: self_y + layout.border.top,
                    w: (layout.size.width - layout.border.left - layout.border.right).max(0.0),
                    h: (layout.size.height - layout.border.top - layout.border.bottom).max(0.0),
                };
                let content = Area {
                    x: pad.x + layout.padding.left,
                    y: pad.y + layout.padding.top,
                    w: (pad.w - layout.padding.left - layout.padding.right).max(0.0),
                    h: (pad.h - layout.padding.top - layout.padding.bottom).max(0.0),
                };
                self.content.insert(box_id, content);
                cb_for_children = content;
                if info.kind != PosKind::Static {
                    block_for_children = pad;
                }
                child_x = self_x;
                child_y = self_y;
                // The node whose content is set in lines: the box's own, or
                // the flow node of a multi-column box.
                let (text_tree, text_node, origin) = match self.multicol_flow.get(&box_id) {
                    Some(&(t, flow)) => match self.layout_of(t, flow) {
                        Some(f) => {
                            child_x = self_x + f.location.x;
                            child_y = self_y + f.location.y;
                            self_width = f.size.width;
                            (t, flow, Some(f))
                        },
                        None => (loc.tree, loc.node, None),
                    },
                    None => (loc.tree, loc.node, Some(layout)),
                };
                if let Some(l) = origin {
                    let (ox, oy) = if text_node == loc.node {
                        (self_x, self_y)
                    } else {
                        (child_x, child_y)
                    };
                    let text_content = Area {
                        x: ox + l.border.left + l.padding.left,
                        y: oy + l.border.top + l.padding.top,
                        w: (l.size.width
                            - l.border.left
                            - l.border.right
                            - l.padding.left
                            - l.padding.right)
                            .max(0.0),
                        h: 0.0,
                    };
                    let engine = self.engine;
                    let main = self.main;
                    if text_tree == 0 {
                        if let Some(NodeCtx::Inline(inline)) = main.get_node_context(text_node) {
                            self.emit_lines(inline, text_content);
                        }
                    } else {
                        let a = engine.atomic[text_tree - 1].borrow();
                        if let Some(NodeCtx::Inline(inline)) = a.taffy.get_node_context(text_node) {
                            self.emit_lines(inline, text_content);
                        }
                    }
                }
            }
        } else if self.out.in_lines.contains(&box_id) || self.placed.contains_key(&box_id) {
            // Its content is in the block's lines: a text box has no extent of
            // its own, an inline element the one its parts on the lines give.
        } else if self.tree.get(box_id).tag.as_deref() == Some("img") {
            // An image that no line holds (the inline child of a flex
            // container that also holds a block, say) has no place here: it
            // is left out, and that is said, not drawn stretched over a
            // placeholder.
            warn_unsupported(
                "an image that is in no line of text (an inline child of a flex or grid \
                 container, say) is not laid out"
                    .into(),
            );
            self.out.boxes[box_id as usize] = LayoutBox::zero();
        } else {
            // No taffy node for this box (text/inline). Inherit position
            // and width from the parent so the paginator and paint phase
            // see real coordinates. Height is a small default so paginate
            // doesn't filter it out.
            self.out.boxes[box_id as usize] = LayoutBox {
                x: self_x,
                y: self_y,
                width: self_width,
                height: 16.0,
            };
        }
        if let Some(h) = host {
            self.out.hosted.insert(box_id, h);
        }
        for &child in &self.tree.get(box_id).children {
            self.visit(
                child,
                child_x,
                child_y,
                self_width,
                pad,
                block_for_children,
                cb_for_children,
                host,
            );
        }
    }

    /// Set the lines of a context whose content box is at `content`, and put
    /// its atomic inlines and the parts of its inline elements where the
    /// lines have them.
    fn emit_lines(&mut self, inline: &InlineContext, content: Area) {
        let lines = self.engine.lines_of(inline, content.w);
        let atomics: std::collections::HashMap<usize, (BoxId, Atomic)> = inline
            .atomics
            .iter()
            .map(|&(at, source, atomic)| (at, (source, atomic)))
            .collect();
        let mut extents: std::collections::BTreeMap<BoxId, (f32, f32, f32, f32)> =
            std::collections::BTreeMap::new();
        for line in lines {
            let index = self.out.lines.len();
            let line_top = content.y + line.y;
            let mut pieces: Vec<TextPiece> = Vec::with_capacity(line.pieces.len());
            for p in &line.pieces {
                if let Some(&(source, atomic)) = atomics.get(&p.item) {
                    let size = match atomic {
                        Atomic::Replaced(r) => replaced_size(&r, content.w),
                        Atomic::Tree(k) => self.engine.atomic_size(k, content.w),
                    };
                    let top = line_top + line.baseline - size.ascent;
                    let placed = Placed {
                        x: content.x + p.x + size.margin_left,
                        y: top + size.margin_top,
                        line: index,
                        size,
                    };
                    self.placed.insert(source, placed);
                    if let Atomic::Replaced(r) = atomic {
                        let m = r.margin.map(|lp| lp.at(content.w));
                        self.out.boxes[source as usize] = LayoutBox {
                            x: placed.x,
                            y: placed.y,
                            width: (size.width - m[1] - m[3]).max(0.0),
                            height: (size.height - m[0] - m[2]).max(0.0),
                        };
                        self.out.hosted.insert(source, index);
                    }
                    continue;
                }
                if p.text.is_empty() {
                    continue;
                }
                pieces.push(TextPiece {
                    source: p.source,
                    text: p.text.clone(),
                    x: content.x + p.x,
                    width: p.width,
                    font_size_px: p.font_size_px,
                });
            }
            let mut boxes: Vec<InlineFragment> = Vec::new();
            for span in &inline.spans {
                let mut range: Option<(f32, f32)> = None;
                let (mut first, mut last) = (false, false);
                for p in &line.pieces {
                    if p.item < span.start || p.item >= span.end {
                        continue;
                    }
                    let (mut x0, mut x1) = (p.x, p.x + p.width);
                    if p.item == span.start {
                        first = true;
                        x0 += span.margin_start.at(content.w);
                    }
                    if p.item + 1 == span.end {
                        last = true;
                        x1 -= span.margin_end.at(content.w);
                    }
                    range = Some(range.map_or((x0, x1.max(x0)), |(a, b)| (a.min(x0), b.max(x1))));
                }
                let Some((x0, x1)) = range else {
                    continue;
                };
                let fragment = InlineFragment {
                    source: span.source,
                    x: content.x + x0,
                    width: (x1 - x0).max(0.0),
                    top: line.baseline - 0.8 * span.font_size_px,
                    height: span.font_size_px,
                    first,
                    last,
                };
                let (fx0, fy0) = (fragment.x, line_top + fragment.top);
                let (fx1, fy1) = (fx0 + fragment.width, fy0 + fragment.height);
                extents
                    .entry(span.source)
                    .and_modify(|e| *e = (e.0.min(fx0), e.1.min(fy0), e.2.max(fx1), e.3.max(fy1)))
                    .or_insert((fx0, fy0, fx1, fy1));
                boxes.push(fragment);
            }
            self.out.lines.push(TextLine {
                block: inline.block,
                y: line_top,
                height: line.height,
                baseline: line.baseline,
                pieces,
                boxes,
            });
        }
        self.out.in_lines.extend(inline.boxes.iter().copied());
        for (source, (x0, y0, x1, y1)) in extents {
            self.out.boxes[source as usize] = LayoutBox {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            };
        }
    }
}

/// Give a box and everything under it no extent and no lines.
fn zero_subtree(tree: &BoxTree, box_id: BoxId, out: &mut LayoutResult) {
    let mut stack = vec![box_id];
    while let Some(id) = stack.pop() {
        out.boxes[id as usize] = LayoutBox::zero();
        if matches!(tree.get(id).kind, BoxKind::Text(_)) {
            out.in_lines.insert(id);
        }
        stack.extend(tree.get(id).children.iter().copied());
    }
}

// ─────────────────────────────────────────────────────────────────────
// Position, grid and table boxes
// ─────────────────────────────────────────────────────────────────────

/// The most tracks a grid template may name, repeats counted out.
const MAX_GRID_TRACKS: usize = 2000;

thread_local! {
    /// What this layout has already said.
    static SAID: std::cell::RefCell<std::collections::HashSet<String>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

/// Say, once per layout, that something is not done as the document asks:
/// the form the paint phase uses.
pub(crate) fn warn_once(message: String) {
    warn_unsupported(message);
}

/// Say, once per layout, that a CSS feature is not laid out: the page is made
/// without it and the caller can find out why. A document of many boxes that
/// all use the feature raises one warning, not one each.
fn warn_unsupported(message: String) {
    use crate::extractors::warnings::{push_global_warning, Warning, WarningCategory};
    if !SAID.with(|said| said.borrow_mut().insert(message.clone())) {
        return;
    }
    push_global_warning(Warning {
        category: WarningCategory::Layout,
        page: None,
        message,
        spec_section: None,
    });
}

/// One bound of a track: a length, a share of the free space, or a keyword.
#[derive(Clone, Copy)]
enum TrackBound {
    Length(f32),
    Percent(f32),
    Fr(f32),
    Auto,
    MinContent,
    MaxContent,
}

fn bound_of(cv: &ComponentValue<'_>, ctx: &CalcContext) -> Option<TrackBound> {
    use crate::html_css::css::calc::Unit;
    let ComponentValue::Token(token) = cv else {
        return None;
    };
    let bound = match token {
        Token::Dimension { value, unit } if unit.eq_ignore_ascii_case("fr") => {
            TrackBound::Fr(value.value as f32)
        },
        Token::Dimension { value, unit } => {
            TrackBound::Length(Unit::parse(unit)?.to_px(value.value as f32, ctx))
        },
        Token::Percentage(n) => TrackBound::Percent(n.value as f32 / 100.0),
        Token::Number(n) if n.value == 0.0 => TrackBound::Length(0.0),
        Token::Ident(s) => match s.to_ascii_lowercase().as_str() {
            "auto" => TrackBound::Auto,
            "min-content" => TrackBound::MinContent,
            "max-content" => TrackBound::MaxContent,
            _ => return None,
        },
        _ => return None,
    };
    let finite = match bound {
        TrackBound::Length(v) | TrackBound::Percent(v) | TrackBound::Fr(v) => {
            v.is_finite() && v >= 0.0
        },
        _ => true,
    };
    finite.then_some(bound)
}

fn min_track(b: TrackBound) -> Option<taffy::style::MinTrackSizingFunction> {
    use taffy::style::MinTrackSizingFunction as Min;
    use taffy::style_helpers::{auto, length, max_content, min_content, percent};
    Some(match b {
        TrackBound::Length(v) => length::<f32, Min>(v),
        TrackBound::Percent(v) => percent::<f32, Min>(v),
        TrackBound::Auto => auto::<Min>(),
        TrackBound::MinContent => min_content::<Min>(),
        TrackBound::MaxContent => max_content::<Min>(),
        TrackBound::Fr(_) => return None,
    })
}

fn max_track(b: TrackBound) -> taffy::style::MaxTrackSizingFunction {
    use taffy::style::MaxTrackSizingFunction as Max;
    use taffy::style_helpers::{auto, fr, length, max_content, min_content, percent};
    match b {
        TrackBound::Length(v) => length::<f32, Max>(v),
        TrackBound::Percent(v) => percent::<f32, Max>(v),
        TrackBound::Fr(v) => fr::<f32, Max>(v),
        TrackBound::Auto => auto::<Max>(),
        TrackBound::MinContent => min_content::<Max>(),
        TrackBound::MaxContent => max_content::<Max>(),
    }
}

/// A single track: `<length>`, `<percentage>`, `<flex>`, a keyword,
/// `minmax(…)` or `fit-content(…)`.
fn single_track(
    cv: &ComponentValue<'_>,
    ctx: &CalcContext,
) -> Option<taffy::style::TrackSizingFunction> {
    use taffy::style::TrackSizingFunction as Track;
    use taffy::style_helpers::{
        auto, fit_content, fr, length, max_content, min_content, minmax, percent,
    };
    match cv {
        ComponentValue::Function { name, body } if name.eq_ignore_ascii_case("minmax") => {
            let args: Vec<&ComponentValue<'_>> = body
                .iter()
                .filter(|c| !matches!(c, ComponentValue::Token(Token::Whitespace)))
                .collect();
            let [lo, ComponentValue::Token(Token::Comma), hi] = args.as_slice() else {
                return None;
            };
            let min = min_track(bound_of(lo, ctx)?)?;
            let max = max_track(bound_of(hi, ctx)?);
            Some(minmax::<Track>(min, max))
        },
        ComponentValue::Function { name, body } if name.eq_ignore_ascii_case("fit-content") => {
            let arg = body
                .iter()
                .find(|c| !matches!(c, ComponentValue::Token(Token::Whitespace)))?;
            match bound_of(arg, ctx)? {
                TrackBound::Length(v) => {
                    Some(fit_content::<Track>(taffy::style::LengthPercentage::length(v)))
                },
                TrackBound::Percent(v) => {
                    Some(fit_content::<Track>(taffy::style::LengthPercentage::percent(v)))
                },
                _ => None,
            }
        },
        other => Some(match bound_of(other, ctx)? {
            TrackBound::Length(v) => length::<f32, Track>(v),
            TrackBound::Percent(v) => percent::<f32, Track>(v),
            TrackBound::Fr(v) => fr::<f32, Track>(v),
            TrackBound::Auto => auto::<Track>(),
            TrackBound::MinContent => min_content::<Track>(),
            TrackBound::MaxContent => max_content::<Track>(),
        }),
    }
}

/// The tracks of a plain list: names in `[…]` are skipped (and reported),
/// anything unreadable fails the whole list.
fn track_list(
    values: &[ComponentValue<'_>],
    ctx: &CalcContext,
) -> Option<Vec<taffy::style::TrackSizingFunction>> {
    let mut tracks = Vec::new();
    for cv in values {
        match cv {
            ComponentValue::Token(Token::Whitespace) => {},
            ComponentValue::Square(_) => warn_unsupported(
                "grid line names are not laid out; tracks are placed by number".into(),
            ),
            other => tracks.push(single_track(other, ctx)?),
        }
        if tracks.len() > MAX_GRID_TRACKS {
            return None;
        }
    }
    Some(tracks)
}

/// `grid-template-columns` or `-rows`: tracks and `repeat(…)`s.
fn grid_template<S: taffy::style::CheapCloneStr>(
    styles: &ComputedStyles<'_>,
    prop: &str,
    ctx: &CalcContext,
) -> Vec<taffy::style::GridTemplateComponent<S>> {
    use taffy::style::{GridTemplateComponent, GridTemplateRepetition, RepetitionCount};
    let Some(rv) = styles.get(prop) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut total = 0usize;
    for cv in &rv.value {
        let component = match cv {
            ComponentValue::Token(Token::Whitespace) => continue,
            ComponentValue::Token(Token::Ident(s)) if s.eq_ignore_ascii_case("none") => continue,
            ComponentValue::Square(_) => {
                warn_unsupported(
                    "grid line names are not laid out; tracks are placed by number".into(),
                );
                continue;
            },
            ComponentValue::Function { name, body } if name.eq_ignore_ascii_case("repeat") => {
                let split = body
                    .iter()
                    .position(|c| matches!(c, ComponentValue::Token(Token::Comma)));
                let parsed = split.and_then(|at| {
                    let count = body[..at]
                        .iter()
                        .find(|c| !matches!(c, ComponentValue::Token(Token::Whitespace)))?;
                    let tracks = track_list(&body[at + 1..], ctx)?;
                    if tracks.is_empty() {
                        return None;
                    }
                    let count = match count {
                        ComponentValue::Token(Token::Number(n))
                            if n.is_integer
                                && n.value >= 1.0
                                && n.value <= MAX_GRID_TRACKS as f64 =>
                        {
                            RepetitionCount::Count(n.value as u16)
                        },
                        ComponentValue::Token(Token::Ident(s))
                            if s.eq_ignore_ascii_case("auto-fill") =>
                        {
                            RepetitionCount::AutoFill
                        },
                        ComponentValue::Token(Token::Ident(s))
                            if s.eq_ignore_ascii_case("auto-fit") =>
                        {
                            RepetitionCount::AutoFit
                        },
                        _ => return None,
                    };
                    Some((count, tracks))
                });
                let Some((count, tracks)) = parsed else {
                    warn_unsupported(format!(
                        "{prop}: a repeat() that could not be read was dropped"
                    ));
                    return Vec::new();
                };
                total += match count {
                    RepetitionCount::Count(n) => usize::from(n) * tracks.len(),
                    _ => tracks.len(),
                };
                GridTemplateComponent::Repeat(GridTemplateRepetition {
                    count,
                    line_names: vec![Vec::new(); tracks.len() + 1],
                    tracks,
                })
            },
            other => match single_track(other, ctx) {
                Some(t) => {
                    total += 1;
                    GridTemplateComponent::Single(t)
                },
                None => {
                    warn_unsupported(format!("{prop}: a track that could not be read was dropped"));
                    return Vec::new();
                },
            },
        };
        out.push(component);
        if total > MAX_GRID_TRACKS {
            warn_unsupported(format!(
                "{prop}: more than {MAX_GRID_TRACKS} tracks; the template was dropped"
            ));
            return Vec::new();
        }
    }
    out
}

/// `grid-auto-columns` or `-rows`.
fn grid_auto_tracks(
    styles: &ComputedStyles<'_>,
    prop: &str,
    ctx: &CalcContext,
) -> Vec<taffy::style::TrackSizingFunction> {
    let Some(rv) = styles.get(prop) else {
        return Vec::new();
    };
    track_list(&rv.value, ctx).unwrap_or_default()
}

/// One end of a grid placement: `auto`, a line number, or `span n`.
fn grid_end(parts: &[&ComponentValue<'_>]) -> Option<taffy::style::GridPlacement> {
    use taffy::style::GridPlacement;
    use taffy::style_helpers::{line, span};
    match parts {
        [ComponentValue::Token(Token::Ident(s))] if s.eq_ignore_ascii_case("auto") => {
            Some(GridPlacement::Auto)
        },
        [ComponentValue::Token(Token::Number(n))] if n.is_integer && n.value != 0.0 => {
            let at = n
                .value
                .clamp(-(MAX_GRID_TRACKS as f64), MAX_GRID_TRACKS as f64)
                as i16;
            Some(line::<GridPlacement>(at))
        },
        [ComponentValue::Token(Token::Ident(s)), ComponentValue::Token(Token::Number(n))]
            if s.eq_ignore_ascii_case("span") && n.is_integer && n.value >= 1.0 =>
        {
            Some(span::<GridPlacement>(n.value.min(MAX_GRID_TRACKS as f64) as u16))
        },
        _ => None,
    }
}

/// The slash-separated parts of a placement value, each as its tokens.
fn placement_parts<'a, 'i>(values: &'a [ComponentValue<'i>]) -> Vec<Vec<&'a ComponentValue<'i>>> {
    let mut parts: Vec<Vec<&ComponentValue<'i>>> = vec![Vec::new()];
    for cv in values {
        match cv {
            ComponentValue::Token(Token::Whitespace) => {},
            ComponentValue::Token(Token::Delim('/')) => parts.push(Vec::new()),
            other => parts.last_mut().expect("one part").push(other),
        }
    }
    parts
}

/// `grid-row`, `grid-column` and their `-start` and `-end` longhands.
fn grid_axis(
    styles: &ComputedStyles<'_>,
    shorthand: &str,
    start: &str,
    end: &str,
) -> taffy::geometry::Line<taffy::style::GridPlacement> {
    use taffy::style::GridPlacement;
    let mut line = taffy::geometry::Line {
        start: GridPlacement::Auto,
        end: GridPlacement::Auto,
    };
    if let Some(rv) = styles.get(shorthand) {
        let parts = placement_parts(&rv.value);
        match parts.as_slice() {
            [one] => {
                if let Some(p) = grid_end(one) {
                    line.start = p;
                    // A single line number ends nowhere in particular; a
                    // span is one end of a span with `auto` for the other.
                    line.end = GridPlacement::Auto;
                } else {
                    warn_unsupported(format!("{shorthand}: a named line or area is not laid out"));
                }
            },
            [a, b] => match (grid_end(a), grid_end(b)) {
                (Some(s), Some(e)) => {
                    line.start = s;
                    line.end = e;
                },
                _ => warn_unsupported(format!("{shorthand}: a named line or area is not laid out")),
            },
            _ => warn_unsupported(format!("{shorthand}: not understood")),
        }
    }
    for (prop, is_start) in [(start, true), (end, false)] {
        if let Some(rv) = styles.get(prop) {
            let parts = placement_parts(&rv.value);
            if let [one] = parts.as_slice() {
                if let Some(p) = grid_end(one) {
                    if is_start {
                        line.start = p;
                    } else {
                        line.end = p;
                    }
                    continue;
                }
            }
            warn_unsupported(format!("{prop}: a named line or area is not laid out"));
        }
    }
    line
}

// ─────────────────────────────────────────────────────────────────────
// Tables
// ─────────────────────────────────────────────────────────────────────

/// Whether a caption is `caption-side: bottom`.
fn caption_at_bottom(styles: &ComputedStyles<'_>) -> bool {
    first_ident(styles, "caption-side").as_deref() == Some("bottom")
}

/// The part of a table a box is (CSS 2.1 §17.2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TablePart {
    Row,
    RowGroup,
    Cell,
    Caption,
}

/// The table part a box is, from its `display`, else from its tag.
fn table_part_of<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(BoxId) -> ComputedStyles<'sty>,
    id: BoxId,
) -> Option<TablePart> {
    let node = tree.get(id);
    if !matches!(node.kind, BoxKind::Element) || !matches!(node.outside, DisplayOutside::Other) {
        return None;
    }
    let declared = first_ident(&style_for(id), "display");
    let by_tag = match node.tag.as_deref() {
        Some("tr") => Some("table-row"),
        Some("td" | "th") => Some("table-cell"),
        Some("thead" | "tbody" | "tfoot") => Some("table-row-group"),
        Some("caption") => Some("table-caption"),
        _ => None,
    };
    match declared.as_deref().or(by_tag)? {
        "table-row" => Some(TablePart::Row),
        "table-cell" => Some(TablePart::Cell),
        "table-row-group" | "table-header-group" | "table-footer-group" => {
            Some(TablePart::RowGroup)
        },
        "table-caption" => Some(TablePart::Caption),
        _ => None,
    }
}

/// Whether a cell or caption sits in a table: through rows and row groups,
/// a `display: table` box.
fn table_of(tree: &BoxTree, parts: &[Option<TablePart>], id: BoxId) -> Option<BoxId> {
    let mut cur = tree.get(id).parent;
    while let Some(b) = cur {
        match parts[b as usize] {
            Some(TablePart::Row | TablePart::RowGroup) => cur = tree.get(b).parent,
            _ => {
                return (matches!(tree.get(b).inside, DisplayInside::Table)
                    && matches!(
                        tree.get(b).outside,
                        DisplayOutside::Block | DisplayOutside::Inline
                    ))
                .then_some(b);
            },
        }
    }
    None
}

/// The most columns a table lays out.
const MAX_TABLE_COLUMNS: u32 = 1000;

/// The most rows a table lays out: a grid line is a signed 16-bit number.
const MAX_TABLE_ROWS: u32 = 30_000;

/// Where one cell goes in the table grid (CSS 2.1 §17.5, with the HTML
/// `colspan` and `rowspan` of the cell).
struct CellPlacement {
    cell: BoxId,
    /// Zero-based.
    row: u32,
    /// Zero-based.
    col: u32,
    rows: u32,
    cols: u32,
}

/// The grid of a table.
struct TablePlan {
    /// Captions above the rows, in order, one row each.
    top: Vec<BoxId>,
    /// Captions below the rows, in order, one row each.
    bottom: Vec<BoxId>,
    /// Cells, and the anonymous boxes that span every column, by row of the
    /// rows alone (the captions above are not counted).
    placements: Vec<CellPlacement>,
    columns: u32,
    rows: u32,
}

/// One row of the table model: its cells, or the anonymous box that stands in
/// for what the table holds that is not a table part.
enum ModelRow {
    Cells(Vec<BoxId>),
    Stray(BoxId),
}

/// The grid of a table: its captions, and its cells placed by the table-model
/// algorithm (CSS 2.1 §17.5). `caption_at_bottom` says whether a caption is
/// `caption-side: bottom`.
fn place_table(
    tree: &BoxTree,
    parts: &[Option<TablePart>],
    table: BoxId,
    caption_at_bottom: &dyn Fn(BoxId) -> bool,
) -> TablePlan {
    let cells_of = |row: BoxId| -> Vec<BoxId> {
        tree.get(row)
            .children
            .iter()
            .copied()
            .filter(|&c| parts[c as usize] == Some(TablePart::Cell))
            .collect()
    };
    let mut rows: Vec<ModelRow> = Vec::new();
    let (mut top, mut bottom): (Vec<BoxId>, Vec<BoxId>) = (Vec::new(), Vec::new());
    // Cells that sit in the table itself share an implicit row.
    let mut loose: Vec<BoxId> = Vec::new();
    let flush_loose = |rows: &mut Vec<ModelRow>, loose: &mut Vec<BoxId>| {
        if !loose.is_empty() {
            rows.push(ModelRow::Cells(std::mem::take(loose)));
        }
    };
    for &child in &tree.get(table).children {
        match parts[child as usize] {
            Some(TablePart::Row) => {
                flush_loose(&mut rows, &mut loose);
                rows.push(ModelRow::Cells(cells_of(child)));
            },
            Some(TablePart::RowGroup) => {
                flush_loose(&mut rows, &mut loose);
                for &g in &tree.get(child).children {
                    if parts[g as usize] == Some(TablePart::Row) {
                        rows.push(ModelRow::Cells(cells_of(g)));
                    }
                }
            },
            Some(TablePart::Cell) => loose.push(child),
            Some(TablePart::Caption) => {
                if caption_at_bottom(child) {
                    bottom.push(child);
                } else {
                    top.push(child);
                }
            },
            None => {
                if matches!(tree.get(child).kind, BoxKind::AnonymousBlock) {
                    flush_loose(&mut rows, &mut loose);
                    rows.push(ModelRow::Stray(child));
                }
            },
        }
    }
    flush_loose(&mut rows, &mut loose);
    if rows.len() + top.len() + bottom.len() > MAX_TABLE_ROWS as usize {
        warn_unsupported(format!(
            "a table with more than {MAX_TABLE_ROWS} rows: the rows past them are not laid out"
        ));
        let room = (MAX_TABLE_ROWS as usize).saturating_sub(top.len() + bottom.len());
        rows.truncate(room);
    }
    let span_of = |cell: BoxId| -> (u32, u32) {
        tree.spans
            .get(&cell)
            .map_or((1, 1), |&(r, c)| (r.clamp(1, MAX_TABLE_ROWS), c.clamp(1, MAX_TABLE_COLUMNS)))
    };
    let total_rows = rows.len() as u32;
    // Columns an earlier cell's `rowspan` still holds, with the rows left.
    let mut held: Vec<u32> = Vec::new();
    let mut placements: Vec<CellPlacement> = Vec::new();
    let mut strays: Vec<(u32, BoxId)> = Vec::new();
    let mut columns = 0u32;
    for (r, row) in rows.iter().enumerate() {
        let r = r as u32;
        let row = match row {
            ModelRow::Stray(b) => {
                strays.push((r, *b));
                for h in &mut held {
                    *h = h.saturating_sub(1);
                }
                continue;
            },
            ModelRow::Cells(cells) => cells,
        };
        let mut col = 0usize;
        for &cell in row {
            while col < held.len() && held[col] > 0 {
                col += 1;
            }
            let (row_span, col_span) = span_of(cell);
            let row_span = row_span.min(total_rows - r);
            if col as u32 + col_span > MAX_TABLE_COLUMNS {
                warn_unsupported(format!(
                    "a table with more than {MAX_TABLE_COLUMNS} columns: the cells past them are not laid out"
                ));
                continue;
            }
            let end = col + col_span as usize;
            if held.len() < end {
                held.resize(end, 0);
            }
            for h in &mut held[col..end] {
                *h = row_span;
            }
            columns = columns.max(end as u32);
            placements.push(CellPlacement {
                cell,
                row: r,
                col: col as u32,
                rows: row_span,
                cols: col_span,
            });
            col = end;
        }
        for h in &mut held {
            *h = h.saturating_sub(1);
        }
    }
    // What is not a table part is a row across every column; a table of
    // nothing else, or of captions alone, has the one.
    if !strays.is_empty() || !top.is_empty() || !bottom.is_empty() {
        columns = columns.max(1);
    }
    for (row, cell) in strays {
        placements.push(CellPlacement {
            cell,
            row,
            col: 0,
            rows: 1,
            cols: columns,
        });
    }
    TablePlan {
        top,
        bottom,
        placements,
        columns,
        rows: total_rows,
    }
}

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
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
}
