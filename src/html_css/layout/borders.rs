//! Borders: the width, style and colour of each side of a box, from the
//! `border` shorthands and longhands (CSS Backgrounds 3 §3), and the
//! conflict resolution of the collapsing border model of tables (CSS 2.1
//! §17.6.2.1).
//!
//! A side whose style is `none` or `hidden` has no width, whatever width was
//! declared (CSS Backgrounds 3 §3.3): `border-left-width: 10px` alone draws
//! nothing and takes no room.

use crate::html_css::css::calc::Unit;
use crate::html_css::css::parser::ComponentValue;
use crate::html_css::css::tokenizer::Token;
use crate::html_css::css::{parse_color, CalcContext, ComputedStyles, ResolvedValue};

/// `border-style` (CSS Backgrounds 3 §3.2), in the order the collapsing
/// border model ranks styles: a later one wins over an earlier one of the
/// same width (CSS 2.1 §17.6.2.1), `hidden` over all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BorderStyle {
    /// No border.
    None,
    /// Inset.
    Inset,
    /// Groove.
    Groove,
    /// Outset.
    Outset,
    /// Ridge.
    Ridge,
    /// Dotted.
    Dotted,
    /// Dashed.
    Dashed,
    /// Solid.
    Solid,
    /// Double.
    Double,
    /// No border, and in a collapsed table no border of a neighbour either.
    Hidden,
}

impl BorderStyle {
    fn parse(word: &str) -> Option<Self> {
        Some(match word.to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "hidden" => Self::Hidden,
            "dotted" => Self::Dotted,
            "dashed" => Self::Dashed,
            "solid" => Self::Solid,
            "double" => Self::Double,
            "groove" => Self::Groove,
            "ridge" => Self::Ridge,
            "inset" => Self::Inset,
            "outset" => Self::Outset,
            _ => return None,
        })
    }

    /// Whether the side is drawn at all.
    pub fn is_visible(self) -> bool {
        !matches!(self, Self::None | Self::Hidden)
    }

    /// The name of the style, as CSS writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Hidden => "hidden",
            Self::Dotted => "dotted",
            Self::Dashed => "dashed",
            Self::Solid => "solid",
            Self::Double => "double",
            Self::Groove => "groove",
            Self::Ridge => "ridge",
            Self::Inset => "inset",
            Self::Outset => "outset",
        }
    }
}

/// One side of a box's border.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorderSide {
    /// Width in px; 0 when the style is `none` or `hidden`.
    pub width: f32,
    /// Style.
    pub style: BorderStyle,
    /// RGBA, or `None` for `currentColor`, the box's text colour.
    pub color: Option<[f32; 4]>,
}

impl BorderSide {
    /// No border.
    pub const NONE: Self = Self {
        width: 0.0,
        style: BorderStyle::None,
        color: None,
    };
}

/// Sides in the order CSS lists them.
const SIDES: [&str; 4] = ["top", "right", "bottom", "left"];

/// `medium` (CSS Backgrounds 3 §3.3).
const MEDIUM_PX: f32 = 3.0;

/// The part of a side a declaration sets.
#[derive(Clone, Copy)]
enum Part {
    Width(f32),
    Style(BorderStyle),
    Color(Option<[f32; 4]>),
}

/// Which declaration wins: `!important`, then specificity, then the later.
type Rank = (bool, crate::html_css::css::Specificity, usize);

fn rank(rv: &ResolvedValue<'_>) -> Rank {
    (rv.important, rv.specificity, rv.source_order)
}

/// The values of a declaration, split at white space.
fn words<'a, 'i>(rv: &'a ResolvedValue<'i>) -> Vec<&'a ComponentValue<'i>> {
    rv.value
        .iter()
        .filter(|cv| !matches!(cv, ComponentValue::Token(Token::Whitespace)))
        .collect()
}

fn width_of(cv: &ComponentValue<'_>, ctx: &CalcContext) -> Option<f32> {
    let ComponentValue::Token(token) = cv else {
        return None;
    };
    let px = match token {
        Token::Dimension { value, unit } => Unit::parse(unit)?.to_px(value.value as f32, ctx),
        Token::Number(n) if n.value == 0.0 => 0.0,
        Token::Ident(s) => match s.to_ascii_lowercase().as_str() {
            "thin" => 1.0,
            "medium" => MEDIUM_PX,
            "thick" => 5.0,
            _ => return None,
        },
        _ => return None,
    };
    (px.is_finite() && px >= 0.0).then_some(px)
}

fn style_of(cv: &ComponentValue<'_>) -> Option<BorderStyle> {
    match cv {
        ComponentValue::Token(Token::Ident(s)) => BorderStyle::parse(s),
        _ => None,
    }
}

fn color_of(cv: &ComponentValue<'_>) -> Option<Option<[f32; 4]>> {
    if let ComponentValue::Token(Token::Ident(s)) = cv {
        if s.eq_ignore_ascii_case("currentcolor") {
            return Some(None);
        }
    }
    let c = parse_color(std::slice::from_ref(cv), "border-color").ok()?;
    Some(Some([c.r, c.g, c.b, c.a]))
}

/// The parts a `border` or `border-<side>` shorthand sets: every part, the
/// ones it does not name at their initial values.
fn shorthand_parts(rv: &ResolvedValue<'_>, ctx: &CalcContext) -> Option<[Part; 3]> {
    let (mut width, mut style, mut color) = (MEDIUM_PX, BorderStyle::None, None);
    for cv in words(rv) {
        if let Some(w) = width_of(cv, ctx) {
            width = w;
        } else if let Some(s) = style_of(cv) {
            style = s;
        } else {
            color = color_of(cv)?;
        }
    }
    Some([Part::Width(width), Part::Style(style), Part::Color(color)])
}

/// The four sides a `border-width`, `-style` or `-color` value list gives
/// (one to four values, CSS's top, right, bottom, left order).
fn four<T: Copy>(values: &[T]) -> Option<[T; 4]> {
    Some(match values {
        [a] => [*a, *a, *a, *a],
        [v, h] => [*v, *h, *v, *h],
        [t, h, b] => [*t, *h, *b, *h],
        [t, r, b, l] => [*t, *r, *b, *l],
        _ => return None,
    })
}

/// The border of each side of a box: `[top, right, bottom, left]`.
///
/// Every declaration that sets a part of a side — `border`, `border-<side>`,
/// `border-width` / `-style` / `-color` and the longhands — is weighed, and
/// the one that wins the cascade (importance, specificity, then order) sets
/// it, as if the shorthands had been expanded where they were written.
pub fn border_sides(styles: &ComputedStyles<'_>, ctx: &CalcContext) -> [BorderSide; 4] {
    // Best declaration so far for each side's width, style and colour.
    let mut best: [[Option<(Rank, Part)>; 3]; 4] = [[None; 3]; 4];
    let mut offer = |side: usize, part: Part, r: Rank| {
        let slot = match part {
            Part::Width(_) => 0,
            Part::Style(_) => 1,
            Part::Color(_) => 2,
        };
        if best[side][slot].is_none_or(|(have, _)| r >= have) {
            best[side][slot] = Some((r, part));
        }
    };
    if let Some(rv) = styles.get("border") {
        if let Some(parts) = shorthand_parts(rv, ctx) {
            for side in 0..4 {
                for part in parts {
                    offer(side, part, rank(rv));
                }
            }
        }
    }
    for (kind, slot) in [("width", 0usize), ("style", 1), ("color", 2)] {
        let Some(rv) = styles.get(&format!("border-{kind}")) else {
            continue;
        };
        let values: Option<Vec<Part>> = words(rv)
            .into_iter()
            .map(|cv| match slot {
                0 => width_of(cv, ctx).map(Part::Width),
                1 => style_of(cv).map(Part::Style),
                _ => color_of(cv).map(Part::Color),
            })
            .collect();
        if let Some(sides) = values.as_deref().and_then(four) {
            for (side, part) in sides.into_iter().enumerate() {
                offer(side, part, rank(rv));
            }
        }
    }
    for (side, name) in SIDES.iter().enumerate() {
        if let Some(rv) = styles.get(&format!("border-{name}")) {
            if let Some(parts) = shorthand_parts(rv, ctx) {
                for part in parts {
                    offer(side, part, rank(rv));
                }
            }
        }
        if let Some(rv) = styles.get(&format!("border-{name}-width")) {
            if let [cv] = words(rv).as_slice() {
                if let Some(w) = width_of(cv, ctx) {
                    offer(side, Part::Width(w), rank(rv));
                }
            }
        }
        if let Some(rv) = styles.get(&format!("border-{name}-style")) {
            if let [cv] = words(rv).as_slice() {
                if let Some(s) = style_of(cv) {
                    offer(side, Part::Style(s), rank(rv));
                }
            }
        }
        if let Some(rv) = styles.get(&format!("border-{name}-color")) {
            if let [cv] = words(rv).as_slice() {
                if let Some(c) = color_of(cv) {
                    offer(side, Part::Color(c), rank(rv));
                }
            }
        }
    }
    let mut out = [BorderSide::NONE; 4];
    for (side, parts) in best.iter().enumerate() {
        let style = match parts[1] {
            Some((_, Part::Style(s))) => s,
            _ => BorderStyle::None,
        };
        let width = match parts[0] {
            Some((_, Part::Width(w))) => w,
            _ => MEDIUM_PX,
        };
        let color = match parts[2] {
            Some((_, Part::Color(c))) => c,
            _ => None,
        };
        out[side] = BorderSide {
            width: if style.is_visible() { width } else { 0.0 },
            style,
            color,
        };
    }
    out
}

/// What a border in a collapsed table comes from, which breaks a tie between
/// borders of the same width and style (CSS 2.1 §17.6.2.1, rule 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BorderOrigin {
    /// The table.
    Table,
    /// A row group.
    RowGroup,
    /// A row.
    Row,
    /// A cell.
    Cell,
}

/// The border drawn where the borders of `candidates` meet, in a table in the
/// collapsing border model (CSS 2.1 §17.6.2.1): `hidden` suppresses them all;
/// else the widest visible one, then the one of the higher-ranked style, then
/// the one from the higher-ranked origin, then the first given (the caller
/// lists them from left to right and top to bottom). `None` is no border.
pub fn resolve_collapsed(candidates: &[(BorderSide, BorderOrigin)]) -> BorderSide {
    if candidates
        .iter()
        .any(|(s, _)| s.style == BorderStyle::Hidden)
    {
        return BorderSide {
            width: 0.0,
            style: BorderStyle::Hidden,
            color: None,
        };
    }
    let mut winner: Option<(BorderSide, BorderOrigin)> = None;
    for &(side, origin) in candidates {
        if !side.style.is_visible() || side.width <= 0.0 {
            continue;
        }
        let better = match winner {
            None => true,
            Some((w, o)) => {
                (side.width, side.style, origin) > (w.width, w.style, o)
                    && !(side.width == w.width && side.style == w.style && origin == o)
            },
        };
        if better {
            winner = Some((side, origin));
        }
    }
    winner.map_or(BorderSide::NONE, |(s, _)| s)
}

#[cfg(test)]
#[path = "_tests/borders__tests.rs"]
mod tests;
