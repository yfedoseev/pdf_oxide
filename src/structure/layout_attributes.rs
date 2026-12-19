//! Typed standard structure attributes (ISO 32000-1:2008 §14.8.5.4, Tables
//! 343-346, and the PrintField attributes of Table 348).
//!
//! A structure element's raw attributes are in [`StructElem::attributes`]. This
//! module reads them into typed values with the specification's defaults, and
//! resolves the inheritable ones from the parent's resolved values, so a
//! consumer asks one question ("what is the writing mode here?") and gets the
//! answer the specification gives, whichever element states it.

use super::types::{StructChild, StructElem, StructTreeRoot};
use crate::object::Object;

/// `Placement` (Table 343). Not inheritable; default `Inline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Stacked in the block-progression direction.
    Block,
    /// Packed in the inline-progression direction.
    Inline,
    /// Placed at the before edge of the enclosing reference area.
    Before,
    /// Placed at the start edge.
    Start,
    /// Placed at the end edge.
    End,
}

/// `WritingMode` (Table 343). Inheritable; default `LrTb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritingMode {
    /// Left to right, top to bottom.
    LrTb,
    /// Right to left, top to bottom.
    RlTb,
    /// Top to bottom, right to left.
    TbRl,
}

/// `TextAlign` (Table 344). Inheritable; default `Start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextAlign {
    /// Aligned with the start edge.
    Start,
    /// Centered.
    Center,
    /// Aligned with the end edge.
    End,
    /// Aligned with both edges.
    Justify,
}

/// `BlockAlign` (Table 344, table cells). Inheritable; default `Before`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockAlign {
    /// Before edge.
    Before,
    /// Centered.
    Middle,
    /// After edge.
    After,
    /// Spread over the cell.
    Justify,
}

/// `InlineAlign` (Table 344, table cells). Inheritable; default `Start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineAlign {
    /// Start edge.
    Start,
    /// Centered.
    Center,
    /// End edge.
    End,
}

/// A width or height (Table 344): a length or `Auto`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dimension {
    /// No constraint (the default).
    Auto,
    /// A length in default user space units.
    Value(f64),
}

/// A border style (`BorderStyle`, `TBorderStyle`; Table 343).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderStyle {
    /// No border.
    None,
    /// Hidden border (wins conflicts in collapsed tables).
    Hidden,
    /// Solid line.
    Solid,
    /// Dashed line.
    Dashed,
    /// Dotted line.
    Dotted,
    /// Double line.
    Double,
    /// Grooved.
    Groove,
    /// Ridged.
    Ridge,
    /// Inset.
    Inset,
    /// Outset.
    Outset,
}

/// A value given once for all four edges or per edge in the order before,
/// after, start, end; `None` for an edge means it is not drawn.
#[derive(Debug, Clone, PartialEq)]
pub enum Edges<T> {
    /// One value for all four edges.
    Uniform(T),
    /// One entry per edge.
    PerEdge([Option<T>; 4]),
}

/// `TextDecorationType` (Table 345). Not inheritable; default `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextDecoration {
    /// No decoration.
    #[default]
    None,
    /// Line below.
    Underline,
    /// Line above.
    Overline,
    /// Line through.
    LineThrough,
}

/// `LineHeight` (Table 345).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LineHeight {
    /// Based on the font size, including any `BaselineShift`.
    Normal,
    /// Based on the font size, ignoring `BaselineShift`.
    Auto,
    /// A length in default user space units.
    Value(f64),
}

/// `Role` of a PrintField (Table 348).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrintFieldRole {
    /// Radio button.
    RadioButton,
    /// Check box.
    CheckBox,
    /// Push button.
    PushButton,
    /// Text-value field.
    TextValue,
}

/// `checked` state of a PrintField radio button or check box (Table 348).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckedState {
    /// Selected.
    On,
    /// Not selected (the default).
    Off,
    /// Neither (a mixed state).
    Neutral,
}

/// The resolved standard attributes of one structure element.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutAttributes {
    /// `Placement`.
    pub placement: Placement,
    /// `WritingMode` (inherited).
    pub writing_mode: WritingMode,
    /// `BackgroundColor` (RGB).
    pub background_color: Option<[f64; 3]>,
    /// `BorderColor` (RGB, inherited).
    pub border_color: Option<Edges<[f64; 3]>>,
    /// `BorderStyle`.
    pub border_style: Option<Edges<BorderStyle>>,
    /// `BorderThickness` (inherited).
    pub border_thickness: Option<Edges<f64>>,
    /// `Padding`.
    pub padding: Option<Edges<f64>>,
    /// `Color` (RGB, inherited).
    pub color: Option<[f64; 3]>,
    /// `SpaceBefore`; default 0.
    pub space_before: f64,
    /// `SpaceAfter`; default 0.
    pub space_after: f64,
    /// `StartIndent` (inherited); default 0.
    pub start_indent: f64,
    /// `EndIndent` (inherited); default 0.
    pub end_indent: f64,
    /// `TextIndent` (inherited); default 0.
    pub text_indent: f64,
    /// `TextAlign` (inherited).
    pub text_align: TextAlign,
    /// `BBox` as left, bottom, right, top.
    pub bbox: Option<[f64; 4]>,
    /// `Width`.
    pub width: Dimension,
    /// `Height`.
    pub height: Dimension,
    /// `BlockAlign` (inherited).
    pub block_align: BlockAlign,
    /// `InlineAlign` (inherited).
    pub inline_align: InlineAlign,
    /// `TBorderStyle` (inherited); default none.
    pub t_border_style: Option<Edges<BorderStyle>>,
    /// `TPadding` (inherited).
    pub t_padding: Option<Edges<f64>>,
    /// `BaselineShift`; default 0.
    pub baseline_shift: f64,
    /// `LineHeight` (inherited); default `Normal`.
    pub line_height: LineHeight,
    /// `TextDecorationColor` (RGB, inherited).
    pub text_decoration_color: Option<[f64; 3]>,
    /// `TextDecorationThickness` (inherited).
    pub text_decoration_thickness: Option<f64>,
    /// `TextDecorationType`.
    pub text_decoration: TextDecoration,
    /// `ColumnCount`; default 1.
    pub column_count: u32,
    /// `ColumnGap`, as given (a number is a one-entry list).
    pub column_gap: Vec<f64>,
    /// `ColumnWidths`, as given (a number is a one-entry list).
    pub column_widths: Vec<f64>,
}

impl Default for LayoutAttributes {
    fn default() -> Self {
        Self {
            placement: Placement::Inline,
            writing_mode: WritingMode::LrTb,
            background_color: None,
            border_color: None,
            border_style: None,
            border_thickness: None,
            padding: None,
            color: None,
            space_before: 0.0,
            space_after: 0.0,
            start_indent: 0.0,
            end_indent: 0.0,
            text_indent: 0.0,
            text_align: TextAlign::Start,
            bbox: None,
            width: Dimension::Auto,
            height: Dimension::Auto,
            block_align: BlockAlign::Before,
            inline_align: InlineAlign::Start,
            t_border_style: None,
            t_padding: None,
            baseline_shift: 0.0,
            line_height: LineHeight::Normal,
            text_decoration_color: None,
            text_decoration_thickness: None,
            text_decoration: TextDecoration::None,
            column_count: 1,
            column_gap: Vec::new(),
            column_widths: Vec::new(),
        }
    }
}

fn number(v: &Object) -> Option<f64> {
    match v {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(r) => Some(*r),
        _ => None,
    }
}

fn rgb(v: &Object) -> Option<[f64; 3]> {
    let a = v.as_array()?;
    if a.len() != 3 {
        return None;
    }
    let c = [number(&a[0])?, number(&a[1])?, number(&a[2])?];
    c.iter().all(|x| (0.0..=1.0).contains(x)).then_some(c)
}

/// A value given once or per edge (four entries, `null` for an edge not
/// drawn). `one` reads a single value.
fn edges<T: Clone>(v: &Object, one: impl Fn(&Object) -> Option<T>) -> Option<Edges<T>> {
    if let Some(t) = one(v) {
        return Some(Edges::Uniform(t));
    }
    let a = v.as_array()?;
    if a.len() != 4 {
        return None;
    }
    let mut out: [Option<T>; 4] = [None, None, None, None];
    for (slot, item) in out.iter_mut().zip(a) {
        *slot = match item {
            Object::Null => None,
            other => Some(one(other)?),
        };
    }
    Some(Edges::PerEdge(out))
}

fn border_style(v: &Object) -> Option<BorderStyle> {
    Some(match v.as_name()? {
        "None" => BorderStyle::None,
        "Hidden" => BorderStyle::Hidden,
        "Solid" => BorderStyle::Solid,
        "Dashed" => BorderStyle::Dashed,
        "Dotted" => BorderStyle::Dotted,
        "Double" => BorderStyle::Double,
        "Groove" => BorderStyle::Groove,
        "Ridge" => BorderStyle::Ridge,
        "Inset" => BorderStyle::Inset,
        "Outset" => BorderStyle::Outset,
        _ => return None,
    })
}

fn numbers(v: &Object) -> Option<Vec<f64>> {
    match v {
        Object::Array(a) => a.iter().map(number).collect(),
        other => number(other).map(|n| vec![n]),
    }
}

impl LayoutAttributes {
    /// The attributes of `elem`: what it states itself, otherwise (for the
    /// inheritable ones) what `parent` resolved to, otherwise the default.
    /// An attribute with a value of the wrong type is read as absent.
    #[allow(clippy::field_reassign_with_default)]
    pub fn resolve(elem: &StructElem, parent: Option<&LayoutAttributes>) -> Self {
        let inherited = parent.cloned().unwrap_or_default();
        let get = |key: &str| elem.attributes.get(key);
        let name = |key: &str| get(key).and_then(|v| v.as_name());
        let num = |key: &str| get(key).and_then(number);
        let mut out = Self::default();

        // Not inherited.
        out.placement = match name("Placement") {
            Some("Block") => Placement::Block,
            Some("Before") => Placement::Before,
            Some("Start") => Placement::Start,
            Some("End") => Placement::End,
            _ => Placement::Inline,
        };
        out.background_color = get("BackgroundColor").and_then(rgb);
        out.border_style = get("BorderStyle").and_then(|v| edges(v, border_style));
        out.padding = get("Padding").and_then(|v| edges(v, number));
        out.space_before = num("SpaceBefore").unwrap_or(0.0);
        out.space_after = num("SpaceAfter").unwrap_or(0.0);
        out.bbox = get("BBox").and_then(|v| {
            let a = v.as_array()?;
            (a.len() == 4).then_some(())?;
            Some([
                number(&a[0])?,
                number(&a[1])?,
                number(&a[2])?,
                number(&a[3])?,
            ])
        });
        let dimension = |key: &str| match get(key) {
            Some(Object::Name(n)) if n == "Auto" => Dimension::Auto,
            Some(v) => number(v).map_or(Dimension::Auto, Dimension::Value),
            None => Dimension::Auto,
        };
        out.width = dimension("Width");
        out.height = dimension("Height");
        out.baseline_shift = num("BaselineShift").unwrap_or(0.0);
        out.text_decoration = match name("TextDecorationType") {
            Some("Underline") => TextDecoration::Underline,
            Some("Overline") => TextDecoration::Overline,
            Some("LineThrough") => TextDecoration::LineThrough,
            _ => TextDecoration::None,
        };
        out.column_count = get("ColumnCount")
            .and_then(|v| v.as_integer())
            .filter(|n| *n >= 1)
            .map_or(1, |n| n.min(i64::from(u16::MAX)) as u32);
        out.column_gap = get("ColumnGap").and_then(numbers).unwrap_or_default();
        out.column_widths = get("ColumnWidths").and_then(numbers).unwrap_or_default();

        // Inheritable: the element's own value, else the parent's.
        out.writing_mode = match name("WritingMode") {
            Some("LrTb") => WritingMode::LrTb,
            Some("RlTb") => WritingMode::RlTb,
            Some("TbRl") => WritingMode::TbRl,
            _ => inherited.writing_mode,
        };
        out.border_color = get("BorderColor")
            .and_then(|v| edges(v, rgb))
            .or(inherited.border_color);
        out.border_thickness = get("BorderThickness")
            .and_then(|v| edges(v, number))
            .or(inherited.border_thickness);
        out.color = get("Color").and_then(rgb).or(inherited.color);
        out.start_indent = num("StartIndent").unwrap_or(inherited.start_indent);
        out.end_indent = num("EndIndent").unwrap_or(inherited.end_indent);
        out.text_indent = num("TextIndent").unwrap_or(inherited.text_indent);
        out.text_align = match name("TextAlign") {
            Some("Start") => TextAlign::Start,
            Some("Center") => TextAlign::Center,
            Some("End") => TextAlign::End,
            Some("Justify") => TextAlign::Justify,
            _ => inherited.text_align,
        };
        out.block_align = match name("BlockAlign") {
            Some("Before") => BlockAlign::Before,
            Some("Middle") => BlockAlign::Middle,
            Some("After") => BlockAlign::After,
            Some("Justify") => BlockAlign::Justify,
            _ => inherited.block_align,
        };
        out.inline_align = match name("InlineAlign") {
            Some("Start") => InlineAlign::Start,
            Some("Center") => InlineAlign::Center,
            Some("End") => InlineAlign::End,
            _ => inherited.inline_align,
        };
        out.t_border_style = get("TBorderStyle")
            .and_then(|v| edges(v, border_style))
            .or(inherited.t_border_style);
        out.t_padding = get("TPadding")
            .and_then(|v| edges(v, number))
            .or(inherited.t_padding);
        out.line_height = match get("LineHeight") {
            Some(Object::Name(n)) if n == "Normal" => LineHeight::Normal,
            Some(Object::Name(n)) if n == "Auto" => LineHeight::Auto,
            Some(v) => number(v).map_or(inherited.line_height, LineHeight::Value),
            None => inherited.line_height,
        };
        out.text_decoration_color = get("TextDecorationColor")
            .and_then(rgb)
            .or(inherited.text_decoration_color);
        out.text_decoration_thickness =
            num("TextDecorationThickness").or(inherited.text_decoration_thickness);
        out
    }

    /// Whether text in this writing mode runs right to left.
    pub fn is_right_to_left(&self) -> bool {
        self.writing_mode == WritingMode::RlTb
    }
}

/// The PrintField attributes of a form element (Table 348).
#[derive(Debug, Clone, PartialEq)]
pub struct PrintField {
    /// `Role`: what kind of field was printed.
    pub role: Option<PrintFieldRole>,
    /// `checked`: the state of a radio button or check box; default `Off`.
    pub checked: CheckedState,
    /// `Desc`: the field's description.
    pub description: Option<String>,
}

impl PrintField {
    /// The PrintField attributes of `elem`, None when it has none.
    pub fn of(elem: &StructElem) -> Option<Self> {
        let role = match elem.attributes.get("Role").and_then(|v| v.as_name()) {
            Some("rb") => Some(PrintFieldRole::RadioButton),
            Some("cb") => Some(PrintFieldRole::CheckBox),
            Some("pb") => Some(PrintFieldRole::PushButton),
            Some("tv") => Some(PrintFieldRole::TextValue),
            _ => None,
        };
        let checked = elem.attributes.get("checked").and_then(|v| v.as_name());
        let description = elem.attr_text("Desc");
        if role.is_none() && checked.is_none() && description.is_none() {
            return None;
        }
        Some(Self {
            role,
            checked: match checked {
                Some("on") => CheckedState::On,
                Some("neutral") => CheckedState::Neutral,
                Some("off") | None => CheckedState::Off,
                // Table 348 defines on, off and neutral only.
                Some(other) => {
                    log::warn!(
                        "PrintField /checked {other:?} is not on, off or neutral; read as off"
                    );
                    CheckedState::Off
                },
            },
            description,
        })
    }
}

impl StructTreeRoot {
    /// Visit every element in document order with its resolved attributes
    /// (inheritable ones taken from the nearest ancestor that states them).
    pub fn walk_layouts(&self, f: &mut impl FnMut(&StructElem, &LayoutAttributes)) {
        fn walk(
            elem: &StructElem,
            parent: Option<&LayoutAttributes>,
            f: &mut impl FnMut(&StructElem, &LayoutAttributes),
        ) {
            let resolved = LayoutAttributes::resolve(elem, parent);
            f(elem, &resolved);
            for child in &elem.children {
                if let StructChild::StructElem(k) = child {
                    walk(k, Some(&resolved), f);
                }
            }
        }
        for root in &self.root_elements {
            walk(root, None, f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::StructType;
    use std::collections::HashMap;

    fn elem(attrs: &[(&str, Object)]) -> StructElem {
        let mut e = StructElem::new(StructType::P);
        e.attributes = attrs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect::<HashMap<_, _>>();
        e
    }
    fn name(s: &str) -> Object {
        Object::Name(s.to_string())
    }
    fn nums(v: &[f64]) -> Object {
        Object::Array(v.iter().map(|x| Object::Real(*x)).collect())
    }

    #[test]
    fn test_defaults_are_the_specifications() {
        let a = LayoutAttributes::resolve(&elem(&[]), None);
        assert_eq!(a, LayoutAttributes::default());
        assert_eq!(a.placement, Placement::Inline);
        assert_eq!(a.writing_mode, WritingMode::LrTb);
        assert_eq!(a.text_align, TextAlign::Start);
        assert_eq!(a.column_count, 1);
        assert_eq!(a.width, Dimension::Auto);
        assert_eq!(a.text_decoration, TextDecoration::None);
        assert_eq!(a.space_before, 0.0);
    }

    #[test]
    fn test_own_values_read_with_their_types() {
        let a = LayoutAttributes::resolve(
            &elem(&[
                ("Placement", name("Block")),
                ("SpaceBefore", Object::Integer(6)),
                ("SpaceAfter", Object::Real(3.5)),
                ("BBox", nums(&[10.0, 20.0, 110.0, 220.0])),
                ("Width", Object::Integer(100)),
                ("Height", name("Auto")),
                ("BackgroundColor", nums(&[1.0, 0.0, 0.5])),
                ("BorderStyle", name("Solid")),
                ("Padding", nums(&[1.0, 2.0, 3.0, 4.0])),
                ("BaselineShift", Object::Real(4.0)),
                ("TextDecorationType", name("Underline")),
                ("ColumnCount", Object::Integer(3)),
                ("ColumnGap", Object::Integer(12)),
                ("ColumnWidths", nums(&[100.0, 120.0])),
            ]),
            None,
        );
        assert_eq!(a.placement, Placement::Block);
        assert_eq!((a.space_before, a.space_after), (6.0, 3.5));
        assert_eq!(a.bbox, Some([10.0, 20.0, 110.0, 220.0]));
        assert_eq!((a.width, a.height), (Dimension::Value(100.0), Dimension::Auto));
        assert_eq!(a.background_color, Some([1.0, 0.0, 0.5]));
        assert_eq!(a.border_style, Some(Edges::Uniform(BorderStyle::Solid)));
        assert_eq!(a.padding, Some(Edges::PerEdge([Some(1.0), Some(2.0), Some(3.0), Some(4.0)])));
        assert_eq!(a.baseline_shift, 4.0);
        assert_eq!(a.text_decoration, TextDecoration::Underline);
        assert_eq!(a.column_count, 3);
        assert_eq!(a.column_gap, vec![12.0]);
        assert_eq!(a.column_widths, vec![100.0, 120.0]);
    }

    #[test]
    fn test_inheritable_attributes_come_from_the_parent_and_the_rest_do_not() {
        let parent = LayoutAttributes::resolve(
            &elem(&[
                ("WritingMode", name("RlTb")),
                ("TextAlign", name("Justify")),
                ("Color", nums(&[0.0, 0.0, 1.0])),
                ("TextIndent", Object::Integer(8)),
                ("Placement", name("Block")),
                ("SpaceBefore", Object::Integer(9)),
                ("TextDecorationType", name("LineThrough")),
                ("BackgroundColor", nums(&[0.5, 0.5, 0.5])),
            ]),
            None,
        );
        let child = LayoutAttributes::resolve(&elem(&[]), Some(&parent));
        assert_eq!(child.writing_mode, WritingMode::RlTb);
        assert!(child.is_right_to_left());
        assert_eq!(child.text_align, TextAlign::Justify);
        assert_eq!(child.color, Some([0.0, 0.0, 1.0]));
        assert_eq!(child.text_indent, 8.0);
        // Not inheritable: Placement, SpaceBefore, TextDecorationType, BackgroundColor.
        assert_eq!(child.placement, Placement::Inline);
        assert_eq!(child.space_before, 0.0);
        assert_eq!(child.text_decoration, TextDecoration::None);
        assert_eq!(child.background_color, None);
        // The child's own value wins over the parent's.
        let own = LayoutAttributes::resolve(&elem(&[("WritingMode", name("LrTb"))]), Some(&parent));
        assert_eq!(own.writing_mode, WritingMode::LrTb);
    }

    #[test]
    fn test_a_value_of_the_wrong_type_is_absent() {
        let a = LayoutAttributes::resolve(
            &elem(&[
                ("SpaceBefore", name("Big")),
                ("ColumnCount", Object::Integer(0)),
                ("BackgroundColor", nums(&[2.0, 0.0, 0.0])),
                ("Placement", name("Sideways")),
            ]),
            None,
        );
        assert_eq!(a, LayoutAttributes::default());
    }

    #[test]
    fn test_print_field_attributes() {
        let f = PrintField::of(&elem(&[
            ("Role", name("cb")),
            ("checked", name("on")),
            ("Desc", Object::String(b"Agree".to_vec())),
        ]))
        .unwrap();
        assert_eq!(f.role, Some(PrintFieldRole::CheckBox));
        assert_eq!(f.checked, CheckedState::On);
        assert_eq!(f.description.as_deref(), Some("Agree"));
        let g = PrintField::of(&elem(&[("Role", name("tv"))])).unwrap();
        assert_eq!(g.checked, CheckedState::Off);
        assert!(PrintField::of(&elem(&[])).is_none());
    }
}
