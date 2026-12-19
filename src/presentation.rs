//! Presentation and navigation parameters of a page: its transition and
//! display duration (ISO 32000-1 §12.4.4.1, Table 162) and its tab order
//! (Table 30).
//!
//! Read-only: a viewer uses them to run the document as a slide show or to
//! move between annotations. They do not change what a page shows.

use crate::object::Object;
use std::collections::HashMap;

/// The visual effect a page is shown with when a presentation moves to it
/// (Table 162 `/S`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum TransitionStyle {
    /// Two lines sweep across the screen.
    Split,
    /// Evenly spaced lines sweep in the same direction.
    Blinds,
    /// A rectangular box sweeps inward or outward.
    Box,
    /// A single line sweeps from one edge to the other.
    Wipe,
    /// The old page dissolves into the new one.
    Dissolve,
    /// A dissolve that sweeps across the page in a band.
    Glitter,
    /// The new page replaces the old one with no effect (the default).
    Replace,
    /// Changes fly in or out (PDF 1.5).
    Fly,
    /// The old page is pushed off by the new one (PDF 1.5).
    Push,
    /// The new page slides over the old one (PDF 1.5).
    Cover,
    /// The old page slides off, uncovering the new one (PDF 1.5).
    Uncover,
    /// The new page fades in through the old one (PDF 1.5).
    Fade,
    /// A style name this version of the standard does not define, kept as
    /// written.
    Other(String),
}

impl TransitionStyle {
    fn from_name(name: &str) -> Self {
        match name {
            "Split" => Self::Split,
            "Blinds" => Self::Blinds,
            "Box" => Self::Box,
            "Wipe" => Self::Wipe,
            "Dissolve" => Self::Dissolve,
            "Glitter" => Self::Glitter,
            "R" => Self::Replace,
            "Fly" => Self::Fly,
            "Push" => Self::Push,
            "Cover" => Self::Cover,
            "Uncover" => Self::Uncover,
            "Fade" => Self::Fade,
            other => Self::Other(other.to_string()),
        }
    }
}

impl TransitionStyle {
    /// The name `/S` holds for this style.
    pub fn pdf_name(&self) -> &str {
        match self {
            Self::Split => "Split",
            Self::Blinds => "Blinds",
            Self::Box => "Box",
            Self::Wipe => "Wipe",
            Self::Dissolve => "Dissolve",
            Self::Glitter => "Glitter",
            Self::Replace => "R",
            Self::Fly => "Fly",
            Self::Push => "Push",
            Self::Cover => "Cover",
            Self::Uncover => "Uncover",
            Self::Fade => "Fade",
            Self::Other(name) => name,
        }
    }
}

/// The direction a transition moves in (Table 162 `/Di`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub enum TransitionDirection {
    /// Degrees counterclockwise from left-to-right: 0, 90, 180, 270 or 315.
    Degrees(f32),
    /// `/None`: for a Fly transition whose scale is not 1.
    None,
}

/// A page's transition dictionary (Table 162), with the defaults applied.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct PageTransition {
    /// `/S`, default `R` (replace).
    pub style: TransitionStyle,
    /// `/D`: the transition's duration in seconds, default 1.
    pub duration: f32,
    /// `/Dm`: true for vertical, false for horizontal (the default). Split and
    /// Blinds only.
    pub vertical: bool,
    /// `/M`: true for outward from the centre, false for inward from the
    /// edges (the default). Split, Box and Fly only.
    pub outward: bool,
    /// `/Di`, default 0 degrees.
    pub direction: TransitionDirection,
    /// `/SS`: the starting or ending scale of a Fly transition, default 1.
    pub scale: f32,
    /// `/B`: whether a Fly transition's area is rectangular and opaque,
    /// default false.
    pub opaque: bool,
}

impl PageTransition {
    /// Read a transition dictionary, taking each absent or ill-typed entry at
    /// its default.
    pub(crate) fn from_dict(d: &HashMap<String, Object>) -> Self {
        let number = |key: &str| match d.get(key) {
            Some(Object::Integer(i)) => Some(*i as f32),
            Some(Object::Real(r)) => Some(*r as f32),
            _ => None,
        };
        let name = |key: &str| d.get(key).and_then(Object::as_name);
        Self {
            style: name("S").map_or(TransitionStyle::Replace, TransitionStyle::from_name),
            duration: number("D")
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(1.0),
            vertical: name("Dm") == Some("V"),
            outward: name("M") == Some("O"),
            direction: match d.get("Di") {
                Some(Object::Name(n)) if n == "None" => TransitionDirection::None,
                _ => TransitionDirection::Degrees(
                    number("Di").filter(|v| v.is_finite()).unwrap_or(0.0),
                ),
            },
            scale: number("SS").filter(|v| v.is_finite()).unwrap_or(1.0),
            opaque: matches!(d.get("B"), Some(Object::Boolean(true))),
        }
    }
}

impl PageTransition {
    /// A transition of `style` with every other entry at its default.
    pub fn new(style: TransitionStyle) -> Self {
        Self {
            style,
            duration: 1.0,
            vertical: false,
            outward: false,
            direction: TransitionDirection::Degrees(0.0),
            scale: 1.0,
            opaque: false,
        }
    }

    /// The duration of the effect in seconds (`/D`); a value that is not a
    /// finite number of zero or more is left out.
    pub fn with_duration(mut self, seconds: f32) -> Self {
        if seconds.is_finite() && seconds >= 0.0 {
            self.duration = seconds;
        }
        self
    }

    /// Whether Split and Blinds run vertically (`/Dm`).
    pub fn with_vertical(mut self, vertical: bool) -> Self {
        self.vertical = vertical;
        self
    }

    /// Whether Split, Box and Fly move outward from the centre (`/M`).
    pub fn with_outward(mut self, outward: bool) -> Self {
        self.outward = outward;
        self
    }

    /// The direction of the effect (`/Di`); degrees other than 0, 90, 180,
    /// 270 and 315 are left out.
    pub fn with_direction(mut self, direction: TransitionDirection) -> Self {
        let valid = match direction {
            TransitionDirection::None => true,
            TransitionDirection::Degrees(d) => [0.0, 90.0, 180.0, 270.0, 315.0].contains(&d),
        };
        if valid {
            self.direction = direction;
        }
        self
    }

    /// The scale a Fly transition starts or ends at (`/SS`); a value that is
    /// not a finite positive number is left out.
    pub fn with_scale(mut self, scale: f32) -> Self {
        if scale.is_finite() && scale > 0.0 {
            self.scale = scale;
        }
        self
    }

    /// Whether a Fly transition's area is rectangular and opaque (`/B`).
    pub fn with_opaque(mut self, opaque: bool) -> Self {
        self.opaque = opaque;
        self
    }

    /// The transition dictionary (Table 162), each entry written only when
    /// it differs from its default.
    pub(crate) fn to_dict(&self) -> HashMap<String, Object> {
        let mut d = HashMap::new();
        d.insert("Type".to_string(), Object::Name("Trans".to_string()));
        d.insert("S".to_string(), Object::Name(self.style.pdf_name().to_string()));
        if self.duration != 1.0 {
            d.insert("D".to_string(), Object::Real(f64::from(self.duration)));
        }
        if self.vertical {
            d.insert("Dm".to_string(), Object::Name("V".to_string()));
        }
        if self.outward {
            d.insert("M".to_string(), Object::Name("O".to_string()));
        }
        match self.direction {
            TransitionDirection::Degrees(0.0) => {},
            TransitionDirection::Degrees(deg) => {
                d.insert("Di".to_string(), Object::Integer(deg as i64));
            },
            TransitionDirection::None => {
                d.insert("Di".to_string(), Object::Name("None".to_string()));
            },
        }
        if self.scale != 1.0 {
            d.insert("SS".to_string(), Object::Real(f64::from(self.scale)));
        }
        if self.opaque {
            d.insert("B".to_string(), Object::Boolean(true));
        }
        d
    }
}

/// A page's display duration (`/Dur`): the seconds it is shown before a
/// presentation advances by itself. `None` when absent: the page does not
/// advance automatically.
pub(crate) fn display_duration(page: &HashMap<String, Object>) -> Option<f32> {
    match page.get("Dur") {
        Some(Object::Integer(i)) => Some(*i as f32),
        Some(Object::Real(r)) => Some(*r as f32),
        _ => None,
    }
    .filter(|v| v.is_finite() && *v >= 0.0)
}

/// The order a viewer moves between a page's annotations with the keyboard
/// (Table 30 `/Tabs`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum TabOrder {
    /// `R`: row order.
    Row,
    /// `C`: column order.
    Column,
    /// `S`: structure order.
    Structure,
    /// `A` (ISO 32000-2): the order of the /Annots array.
    Annotations,
    /// `W` (ISO 32000-2): widget order, then other annotations.
    Widgets,
    /// A name neither standard defines, kept as written.
    Other(String),
}

impl TabOrder {
    pub(crate) fn from_name(name: &str) -> Self {
        match name {
            "R" => Self::Row,
            "C" => Self::Column,
            "S" => Self::Structure,
            "A" => Self::Annotations,
            "W" => Self::Widgets,
            other => Self::Other(other.to_string()),
        }
    }
}
