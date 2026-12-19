//! Structure tree traversal for extracting reading order.
//!
//! Implements pre-order traversal of structure trees to determine correct reading order.

use super::types::{
    object_reference_mcid, ActualTextIndex, McidScope, StructChild, StructElem, StructObjectKind,
    StructTreeRoot, StructType,
};
use crate::error::Error;
use crate::object::ObjectRef;
use std::sync::Arc;

/// A block-level structure role whose content converters set apart from the
/// running text (ISO 32000-1:2008 Table 333).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructContainer {
    /// `BlockQuote`: a quotation of one or more paragraphs.
    BlockQuote,
    /// `Caption`: the caption of a figure or table.
    Caption,
    /// `TOC`: a table of contents (its `TOCI` entries are part of it).
    Toc,
    /// Reference matter (Table 338): an `Index`, a `BibEntry`, or a
    /// `Reference` that is a block of its own rather than cited in a
    /// paragraph. Body text whatever its type size, never a section heading.
    Reference,
}

/// Role this content plays inside a List (PDF spec §14.8.4.3).
///
/// MCRs nested under list-context ancestors carry their role so the
/// markdown converter can emit `- item` / `1. item` correctly even when
/// the immediate parent of the MCR is a Span or P (the common Word /
/// Acrobat output shape `LI → LBody → Span → MCR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListRole {
    /// Inside an LI (list item) but not under Lbl/LBody yet (or LI
    /// itself holds the MCR directly).
    LI,
    /// Inside the Lbl (label) sub-element of an LI — the bullet/number.
    Lbl,
    /// Inside the LBody (body) sub-element of an LI — the item text.
    LBody,
}

/// How a list's items are numbered: the List attribute `/ListNumbering` of
/// its `L` element (ISO 32000-1:2008 §14.8.5.5, Table 347).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListNumbering {
    /// No autonumbering; the items carry whatever labels they have.
    None,
    /// Solid circular bullet.
    Disc,
    /// Open circular bullet.
    Circle,
    /// Solid square bullet.
    Square,
    /// Decimal Arabic numerals (1-9, 10-99, …).
    Decimal,
    /// Uppercase Roman numerals.
    UpperRoman,
    /// Lowercase Roman numerals.
    LowerRoman,
    /// Uppercase letters.
    UpperAlpha,
    /// Lowercase letters.
    LowerAlpha,
}

impl ListNumbering {
    /// The value Table 347 names `name`; `None` for a name it does not.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "None" => Self::None,
            "Disc" => Self::Disc,
            "Circle" => Self::Circle,
            "Square" => Self::Square,
            "Decimal" => Self::Decimal,
            "UpperRoman" => Self::UpperRoman,
            "LowerRoman" => Self::LowerRoman,
            "UpperAlpha" => Self::UpperAlpha,
            "LowerAlpha" => Self::LowerAlpha,
            _ => return Option::None,
        })
    }

    /// Whether the items are numbered (an ordered list).
    pub fn is_ordered(self) -> bool {
        matches!(
            self,
            Self::Decimal
                | Self::UpperRoman
                | Self::LowerRoman
                | Self::UpperAlpha
                | Self::LowerAlpha
        )
    }

    /// The HTML `<ol type>` of a numbering other than decimal.
    pub fn html_type(self) -> Option<&'static str> {
        match self {
            Self::UpperRoman => Some("I"),
            Self::LowerRoman => Some("i"),
            Self::UpperAlpha => Some("A"),
            Self::LowerAlpha => Some("a"),
            _ => Option::None,
        }
    }
}

/// Represents an ordered content item extracted from structure tree.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OrderedContent {
    /// Page number
    pub page: u32,

    /// Marked Content ID (None for word break markers)
    pub mcid: Option<u32>,

    /// Structure type (for semantic information)
    pub struct_type: String,

    /// Pre-parsed structure type for efficient access
    pub parsed_type: StructType,

    /// Is this a heading?
    ///
    /// True when the MCR is nested under any heading ancestor (H, H1..H6),
    /// not just when the immediate parent is a heading. Word-generated
    /// tagged PDFs commonly wrap heading text in `H1 → Span → MCR`, where
    /// the heading semantic must still be recovered.
    pub is_heading: bool,

    /// If the MCR is nested under any heading ancestor, the level of that
    /// ancestor (H1 → 1, …, H6 → 6, generic H → 1). None otherwise.
    pub heading_level: Option<u8>,

    /// Role inside a list, when nested under any L/LI ancestor. None if
    /// this MCR has no list ancestor.
    pub list_role: Option<ListRole>,

    /// The `/ListNumbering` of the nearest list ancestor, when it declares
    /// one; `None` when it declares none (the item's label text decides).
    pub list_numbering: Option<ListNumbering>,

    /// Is this a block-level element?
    pub is_block: bool,

    /// Is this a word break marker (WB element)?
    ///
    /// When true, a space should be inserted at this position during
    /// text assembly. This supports CJK text that uses WB elements
    /// to mark word boundaries.
    pub is_word_break: bool,

    /// Identifier of the nearest block-level ancestor (P, H*, LI, Sect,
    /// Div, Art, …) — increments each time the traversal enters a new
    /// block element. Two MCRs that share a `block_id` belong to the
    /// same logical paragraph; a change in `block_id` between adjacent
    /// MCRs is the structure-tree-authoritative paragraph boundary
    /// (PDF spec ISO 32000-1:2008 §14.8.4). The markdown / HTML
    /// converters rely on this to split paragraphs when a tagged PDF's
    /// inter-paragraph gap is too small for the geometric heuristic.
    /// 0 means "no enclosing block element seen" (root-level Span).
    pub block_id: u32,

    /// True when this MCR is nested under a table grouping element
    /// (Table / THead / TBody / TFoot / TR / TH / TD). The plain-text
    /// assembler separates consecutive table rows with a single newline
    /// rather than the geometric multi-line gap.
    pub in_table: bool,

    /// Identifier of the nearest table row (`TR`) or list item (`LI`)
    /// ancestor, or `None` outside any. Two MCRs that share a `row_id` are
    /// parts of one row or item (§14.8.4.3.3, §14.8.4.3.4): a cell and its
    /// neighbour, a label and its body.
    pub row_id: Option<u32>,

    /// True when this MCR is nested under a `Code` element. Preformatted —
    /// its line breaks are significant and converters must not reflow them.
    pub preformatted: bool,

    /// Identifier of the nearest `Sect` / `Art` / `Part` grouping-element
    /// ancestor (ISO 32000-1:2008 §14.8.4.2), or `None` at the document level.
    /// Two MCRs that share a `section_id` belong to the same logical section —
    /// the spec-authoritative, page-independent grouping that
    /// `extract_structured` surfaces as a per-region section index, so chapters
    /// stay grouped across pages without geometric guessing (§5/§6).
    pub section_id: Option<u32>,

    /// Actual text replacement from /ActualText (optional)
    /// Per PDF spec Section 14.9.4, when present this replaces all
    /// descendant content with the specified text.
    pub actual_text: Option<String>,

    /// Content-stream scope of the MCID (ISO 32000-1:2008 §14.7.4.3).
    ///
    /// `McidScope::Page(page)` for MCIDs drawn directly by the page's
    /// content stream (the dominant case). `Form(_)` / `Pattern(_)`
    /// when the structure tree's MCR carried a `/Stm` reference into
    /// a Form XObject or Tiling Pattern, so the ActualText applier can
    /// look up `(scope, mcid)` without colliding with same-mcid keys
    /// in other namespaces. None when this `OrderedContent` is a word-
    /// break marker (no MCID).
    pub mcid_scope: Option<McidScope>,

    /// The annotation or XObject this item stands for when the element's
    /// content is a whole object rather than marked content (an object
    /// reference, ISO 32000-1:2008 §14.7.4.3). For an annotation `mcid` is
    /// [`object_reference_mcid`], under which the annotation's text travels.
    pub object: Option<(ObjectRef, StructObjectKind)>,

    /// The block-level container (block quotation, caption, table of
    /// contents) this content sits in, with the id of the outermost such
    /// element; two items with the same container and id belong to one
    /// container. None outside any.
    pub container: Option<(StructContainer, u32)>,

    /// Natural language of the content (`/Lang`, ISO 32000-1:2008 §14.9.2):
    /// the nearest enclosing structure element's, None when none states one
    /// (the catalog's then applies).
    pub lang: Option<Arc<str>>,

    /// True when the element's writing mode runs inline text right to left
    /// (`/WritingMode /RlTb`, inheritable; §14.8.5.4, Table 343).
    pub rtl: bool,

    /// The state of the printed check box or radio button this content is
    /// (`PrintField` attribute owner, `/Role` `cb` or `rb`, `/checked`;
    /// §14.8.5.6, Table 348). None for any other content.
    pub print_field: Option<super::layout_attributes::CheckedState>,

    /// The layout attributes the content takes from its element and its
    /// ancestors (§14.8.5.4): text decoration, baseline shift, alignment,
    /// placement.
    pub layout: InlineLayout,
}

/// Inheritable context propagated down the structure tree during traversal.
///
/// Tracks the nearest heading and list ancestors so deeply nested MCRs
/// (`H1 → Span → MCR`, `LI → LBody → Span → MCR`) carry the correct
/// semantic role on the resulting `OrderedContent`. Without this, the
/// markdown converter saw the immediate parent (Span / P) and lost the
/// heading / list-item information altogether.
#[derive(Debug, Clone, Copy, Default)]
struct InheritedContext {
    heading_level: Option<u8>,
    list_role: Option<ListRole>,
    /// The nearest list's declared `/ListNumbering`.
    list_numbering: Option<ListNumbering>,
    /// Outermost block-level container above the content — see
    /// `OrderedContent::container`.
    container: Option<(StructContainer, u32)>,
    /// Identifier of the nearest block-level ancestor — see
    /// `OrderedContent::block_id`.
    block_id: u32,
    /// Identifier of the nearest `Sect`/`Art`/`Part` ancestor — see
    /// `OrderedContent::section_id`.
    section_id: Option<u32>,
    /// True when the MCR is nested under a table grouping element
    /// (Table / THead / TBody / TFoot / TR / TH / TD). Used by the
    /// plain-text assembler to separate table rows with a single newline
    /// instead of the geometric multi-line gap (ISO 32000-1 §14.8.4.3.4:
    /// table rows are stacked block-level rows, not free-leading paragraphs).
    in_table: bool,
    /// The nearest `TR` or `LI` ancestor's id — see `OrderedContent::row_id`.
    row_id: Option<u32>,
    /// True when the MCR is nested under a `Code` element — preformatted
    /// content whose line breaks are significant. The converters must NOT
    /// reflow such lines into a single paragraph.
    preformatted: bool,
    /// True directly under an `LI` — or an `L`, where a producer leaves the
    /// `LI` out: only there are `Lbl` and `LBody` an item's label and body.
    under_li: bool,
    /// The writing mode's direction stated by the nearest ancestor that
    /// states one: Some(true) for `RlTb`.
    rtl: Option<bool>,
    /// The state of the printed check box or radio button the content is.
    print_field: Option<super::layout_attributes::CheckedState>,
    /// The layout attributes that say how the content is set (§14.8.5.4).
    layout: InlineLayout,
    /// The nearest block-level ancestor holds text (a paragraph, heading,
    /// label, list body, cell, caption, …), not other blocks (a `Sect`,
    /// `Div`, list or table): only there is an inline-level element inline
    /// content of a paragraph.
    in_paragraph: bool,
    /// This is the context of a `Note` itself: an `Lbl` directly in it is the
    /// note's label.
    at_note: bool,
}

/// The layout attributes a run of tagged content takes from its element and
/// its ancestors (ISO 32000-1:2008 §14.8.5.4, Tables 343-344).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InlineLayout {
    /// `TextDecorationType` of the nearest element that states one: it applies
    /// to all the element's content.
    pub decoration: super::layout_attributes::TextDecoration,
    /// The sum of the `BaselineShift`s of the element and its ancestors, in
    /// default user space units: positive raised, negative lowered.
    pub baseline_shift: f32,
    /// `TextAlign` of the nearest element that states one (inheritable);
    /// `None` when none does.
    pub text_align: Option<super::layout_attributes::TextAlign>,
    /// A table cell's `BlockAlign` and `InlineAlign` (inheritable), `None`
    /// when neither is stated.
    pub cell_align:
        Option<(super::layout_attributes::BlockAlign, super::layout_attributes::InlineAlign)>,
    /// The table cell's box (Tables 343-344): its border, padding and
    /// background, from the cell's own `BorderStyle`, `Padding` and
    /// `BackgroundColor` or the table's `TBorderStyle` and `TPadding`; `None`
    /// outside a cell.
    pub cell_box: Option<CellBox>,
    /// `TBorderStyle` and `TPadding` (inheritable), per edge, of the nearest
    /// table or cell that states them.
    pub table_border: Option<Edges4<TableBorder>>,
    /// See `table_border`.
    pub table_padding: Option<Edges4<f32>>,
    /// `BorderThickness` (inheritable), per edge.
    pub border_thickness: Option<Edges4<f32>>,
    /// `BorderColor` (inheritable), per edge, RGB in 0..=1.
    pub border_color: Option<Edges4<[f32; 3]>>,
    /// The block id of the inline-level element whose `Placement` is not
    /// `Inline` (it "shall be treated as" a block, §14.8.5.4.2) the content
    /// is in, if any. Two runs on either side of such an element's edge are
    /// in different blocks.
    pub placed_block: Option<u32>,
    /// The content's own element is an inline-level element (a `Span`,
    /// `Quote`, `Link`, …) inside a block: inline content of that block.
    pub inline_element: bool,
    /// The content is in a `Private` element (Table 333: neither it nor any of
    /// its descendants shall be interpreted or exported).
    pub private: bool,
    /// The `Note` element (Table 338: a footnote or endnote) the content is
    /// in, by the note's block id.
    pub note: Option<u32>,
    /// The content is the note's label (an `Lbl` inside the `Note`).
    pub note_label: bool,
    /// The content is in a `Reference` element: in the body, the reference to
    /// a note.
    pub reference: bool,
    /// The inline `Quote` (Table 338) the content is in, by an id unique to
    /// that element.
    pub quote: Option<u32>,
    /// The part of a `Ruby` element (Table 338) the content is.
    pub ruby: Option<RubyPart>,
    /// `StartIndent`, `EndIndent` and `TextIndent` (Table 344, inheritable),
    /// in default user space units; 0 when no element states one.
    pub start_indent: f32,
    /// See `start_indent`.
    pub end_indent: f32,
    /// See `start_indent`: the first line's further indent.
    pub text_indent: f32,
}

/// A value per edge of a box, in the order of Table 343: before, after,
/// start, end (top, bottom, left, right in left-to-right horizontal text).
pub type Edges4<T> = [Option<T>; 4];

/// A table cell's box (ISO 32000-1:2008 Tables 343-344), per edge.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CellBox {
    /// The border style of each edge.
    pub border: Edges4<TableBorder>,
    /// The padding of each edge, in default user space units.
    pub padding: Edges4<f32>,
    /// `BackgroundColor`, RGB in 0..=1.
    pub background: Option<[f32; 3]>,
    /// `BorderThickness` of each edge, in default user space units.
    pub border_thickness: Edges4<f32>,
    /// `BorderColor` of each edge, RGB in 0..=1.
    pub border_color: Edges4<[f32; 3]>,
}

/// A border style (Table 343 `BorderStyle`). `Hidden` is `None`: either way the
/// edge is no rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableBorder {
    /// `None` or `Hidden`.
    None,
    /// `Solid`.
    Solid,
    /// `Dashed`.
    Dashed,
    /// `Dotted`.
    Dotted,
    /// `Double`.
    Double,
    /// `Groove`.
    Groove,
    /// `Ridge`.
    Ridge,
    /// `Inset`.
    Inset,
    /// `Outset`.
    Outset,
}

impl TableBorder {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "None" | "Hidden" => Self::None,
            "Solid" => Self::Solid,
            "Dashed" => Self::Dashed,
            "Dotted" => Self::Dotted,
            "Double" => Self::Double,
            "Groove" => Self::Groove,
            "Ridge" => Self::Ridge,
            "Inset" => Self::Inset,
            "Outset" => Self::Outset,
            _ => return None,
        })
    }

    /// The CSS `border-style` keyword.
    pub fn css(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Solid => "solid",
            Self::Dashed => "dashed",
            Self::Dotted => "dotted",
            Self::Double => "double",
            Self::Groove => "groove",
            Self::Ridge => "ridge",
            Self::Inset => "inset",
            Self::Outset => "outset",
        }
    }
}

/// The parts of a `Ruby` element (ISO 32000-1:2008 Table 338).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RubyPart {
    /// `RB`: the base text.
    Base,
    /// `RT`: the ruby annotation text.
    Text,
    /// `RP`: ruby punctuation, shown only by a reader that cannot set ruby.
    Punct,
}

impl InheritedContext {
    /// Returns true when `t` is a block-level element that should bump
    /// the paragraph counter on entry. Spans, links, and similar inline
    /// elements do not.
    fn is_paragraph_block(t: &StructType) -> bool {
        matches!(
            t,
            StructType::P
                | StructType::H
                | StructType::H1
                | StructType::H2
                | StructType::H3
                | StructType::H4
                | StructType::H5
                | StructType::H6
                | StructType::LI
                | StructType::Lbl
                | StructType::LBody
                | StructType::Sect
                | StructType::Div
                | StructType::Art
                | StructType::Part
                | StructType::Note
                | StructType::Reference
                | StructType::BibEntry
                | StructType::Code
                | StructType::TR
                | StructType::TH
                | StructType::TD
                | StructType::BlockQuote
                | StructType::Caption
                | StructType::TOC
                | StructType::TOCI
                | StructType::Index
                | StructType::Aside
                | StructType::Title
                | StructType::FENote
        )
    }

    /// The grouping elements of §14.8.4.2 that hold other elements.
    fn is_grouping(t: &StructType) -> bool {
        matches!(
            t,
            StructType::Document
                | StructType::Part
                | StructType::Art
                | StructType::Sect
                | StructType::Div
                | StructType::BlockQuote
                | StructType::TOC
                | StructType::TOCI
                | StructType::Index
                | StructType::NonStruct
        )
    }

    /// The standard inline-level elements (Table 338; §14.8.2.5 of ISO
    /// 32000-2 adds `Em`, `Strong`, `Sub`).
    fn is_inline_level(t: &StructType) -> bool {
        matches!(
            t,
            StructType::Span
                | StructType::Quote
                | StructType::Link
                | StructType::Annot
                | StructType::Ruby
                | StructType::RB
                | StructType::RT
                | StructType::RP
                | StructType::Warichu
                | StructType::WT
                | StructType::WP
                | StructType::Em
                | StructType::Strong
                | StructType::Sub
        )
    }

    /// Elements that may stand inside a heading's text without starting a
    /// block of their own: the inline-level elements, plus those Table 338
    /// also lists as inline (`Reference`, `BibEntry`, `Code`, `Note`). A
    /// custom type the role map leaves unmapped says nothing about its level
    /// and is taken as inline too, as the heading level was passed before.
    fn stays_in_a_heading(t: &StructType) -> bool {
        Self::is_inline_level(t)
            || matches!(
                t,
                StructType::Reference
                    | StructType::BibEntry
                    | StructType::Code
                    | StructType::Note
                    | StructType::Custom(_)
            )
    }

    /// Whether grouping element `elem` holds content of its own: some
    /// element under it, looking through nested grouping elements, that is
    /// not of a heading's text (a paragraph, a heading, a list, a table).
    /// The walk stops at `MAX_GROUPING_DEPTH` levels of nested grouping
    /// elements and then answers that it holds content of its own, so a
    /// crafted deep tree costs a bounded walk and keeps no heading level.
    fn groups_content_of_its_own(elem: &StructElem, depth: usize) -> bool {
        const MAX_GROUPING_DEPTH: usize = 16;
        if depth >= MAX_GROUPING_DEPTH {
            return true;
        }
        elem.children.iter().any(|c| match c {
            StructChild::StructElem(e) if Self::is_grouping(&e.struct_type) => {
                Self::groups_content_of_its_own(e, depth + 1)
            },
            StructChild::StructElem(e) => !Self::stays_in_a_heading(&e.struct_type),
            _ => false,
        })
    }

    /// Block-level elements whose content is text (a paragraph of it), as
    /// against grouping elements whose content is other blocks.
    fn holds_text(t: &StructType) -> bool {
        matches!(
            t,
            StructType::P
                | StructType::H
                | StructType::H1
                | StructType::H2
                | StructType::H3
                | StructType::H4
                | StructType::H5
                | StructType::H6
                | StructType::Lbl
                | StructType::LBody
                | StructType::TH
                | StructType::TD
                | StructType::Caption
                | StructType::TOCI
                | StructType::Title
                | StructType::BibEntry
                | StructType::Reference
                | StructType::Code
        )
    }

    /// [`Self::descend`] into `elem`, a list taking its own `/ListNumbering`
    /// (§14.8.5.5) — a nested list declares its own or none.
    fn descend_into(self, elem: &StructElem, counter: &mut u32) -> Self {
        use super::layout_attributes::{BlockAlign, InlineAlign, TextAlign, TextDecoration};
        let attr = |key: &str| elem.attributes.get(key);
        let name = |key: &str| attr(key).and_then(|v| v.as_name());
        // §14.8.5.4.2: an inline-level element whose Placement is not Inline is
        // treated as a block-level one: it starts a block of its own.
        let placed_block = Self::is_inline_level(&elem.struct_type)
            && matches!(name("Placement"), Some("Block" | "Before" | "Start" | "End"));
        let mut next = if placed_block {
            let mut n = self.descend(&elem.struct_type, counter);
            *counter += 1;
            n.block_id = *counter;
            n
        } else {
            self.descend(&elem.struct_type, counter)
        };
        // A grouping element (§14.8.4.2) under a heading is judged by its
        // shape: one that holds block-level elements (paragraphs, headings,
        // lists, tables) holds content of its own, not the heading's text — a
        // document whose title element wraps every section under it was read
        // as one heading. One that holds only the heading's runs (a word
        // processor wraps them in a Sect) passes the level on.
        if next.heading_level.is_some()
            && Self::is_grouping(&elem.struct_type)
            && Self::groups_content_of_its_own(elem, 0)
        {
            next.heading_level = None;
        }
        let number = |key: &str| {
            attr(key).and_then(|v| {
                v.as_real()
                    .map(|r| r as f32)
                    .or_else(|| v.as_integer().map(|i| i as f32))
            })
        };
        next.layout.decoration = match name("TextDecorationType") {
            Some("Underline") => TextDecoration::Underline,
            Some("Overline") => TextDecoration::Overline,
            Some("LineThrough") => TextDecoration::LineThrough,
            // Table 344: a decoration "shall not apply to nested BLSEs".
            _ if Self::is_paragraph_block(&elem.struct_type) || elem.struct_type.is_block() => {
                TextDecoration::None
            },
            _ => self.layout.decoration,
        };
        next.layout.baseline_shift = self.layout.baseline_shift
            + number("BaselineShift")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
        next.layout.text_align = match name("TextAlign") {
            Some("Start") => Some(TextAlign::Start),
            Some("Center") => Some(TextAlign::Center),
            Some("End") => Some(TextAlign::End),
            Some("Justify") => Some(TextAlign::Justify),
            _ => self.layout.text_align,
        };
        let block_align = match name("BlockAlign") {
            Some("Before") => Some(BlockAlign::Before),
            Some("Middle") => Some(BlockAlign::Middle),
            Some("After") => Some(BlockAlign::After),
            Some("Justify") => Some(BlockAlign::Justify),
            _ => None,
        };
        let inline_align = match name("InlineAlign") {
            Some("Start") => Some(InlineAlign::Start),
            Some("Center") => Some(InlineAlign::Center),
            Some("End") => Some(InlineAlign::End),
            _ => None,
        };
        next.layout.cell_align = if block_align.is_some() || inline_align.is_some() {
            let (b, i) = self
                .layout
                .cell_align
                .unwrap_or((BlockAlign::Before, InlineAlign::Start));
            Some((block_align.unwrap_or(b), inline_align.unwrap_or(i)))
        } else {
            self.layout.cell_align
        };
        // Table 343: a value for every edge, or an array of four (before,
        // after, start, end), where a null border style means the edge is not
        // drawn.
        let num = |o: &crate::object::Object| {
            o.as_real()
                .map(|r| r as f32)
                .or_else(|| o.as_integer().map(|i| i as f32))
                .filter(|x| x.is_finite())
        };
        let rgb = |o: &crate::object::Object| {
            let a = o.as_array()?;
            (a.len() == 3).then(|| Some([num(&a[0])?, num(&a[1])?, num(&a[2])?]))?
        };
        let border_of = |key: &str| -> Option<Edges4<TableBorder>> {
            let v = attr(key)?;
            if let Some(n) = v.as_name() {
                return TableBorder::from_name(n).map(|b| [Some(b); 4]);
            }
            let a = v.as_array().filter(|a| a.len() == 4)?;
            let edge = |o: &crate::object::Object| match o.as_name() {
                Some(n) => TableBorder::from_name(n),
                None => Some(TableBorder::None),
            };
            Some([edge(&a[0]), edge(&a[1]), edge(&a[2]), edge(&a[3])])
        };
        let lengths_of = |key: &str| -> Option<Edges4<f32>> {
            let v = attr(key)?;
            if let Some(x) = num(v) {
                return Some([Some(x); 4]);
            }
            let a = v.as_array().filter(|a| a.len() == 4)?;
            Some([num(&a[0]), num(&a[1]), num(&a[2]), num(&a[3])])
        };
        let colours_of = |key: &str| -> Option<Edges4<[f32; 3]>> {
            let v = attr(key)?;
            if let Some(c) = rgb(v) {
                return Some([Some(c); 4]);
            }
            let a = v.as_array().filter(|a| a.len() == 4)?;
            Some([rgb(&a[0]), rgb(&a[1]), rgb(&a[2]), rgb(&a[3])])
        };
        // TBorderStyle, TPadding, BorderColor and BorderThickness are
        // inheritable (Tables 343-344).
        next.layout.table_border = border_of("TBorderStyle").or(self.layout.table_border);
        next.layout.table_padding = lengths_of("TPadding").or(self.layout.table_padding);
        next.layout.border_thickness =
            lengths_of("BorderThickness").or(self.layout.border_thickness);
        next.layout.border_color = colours_of("BorderColor").or(self.layout.border_color);
        next.layout.cell_box = if matches!(elem.struct_type, StructType::TD | StructType::TH) {
            Some(CellBox {
                // `BorderStyle` and `Padding` supersede `TBorderStyle` and
                // `TPadding` (Table 344).
                border: border_of("BorderStyle")
                    .or(next.layout.table_border)
                    .unwrap_or_default(),
                padding: lengths_of("Padding")
                    .or(next.layout.table_padding)
                    .unwrap_or_default(),
                background: attr("BackgroundColor").and_then(rgb),
                border_thickness: next.layout.border_thickness.unwrap_or_default(),
                border_color: next.layout.border_color.unwrap_or_default(),
            })
        } else {
            self.layout.cell_box
        };
        next.layout.placed_block = if placed_block {
            Some(next.block_id)
        } else {
            self.layout.placed_block
        };
        next.layout.private =
            self.layout.private || matches!(elem.struct_type, StructType::Private);
        next.layout.note = match elem.struct_type {
            StructType::Note => Some(next.block_id),
            _ => self.layout.note,
        };
        next.at_note = matches!(elem.struct_type, StructType::Note);
        next.layout.note_label =
            self.layout.note_label || (self.at_note && matches!(elem.struct_type, StructType::Lbl));
        next.layout.reference =
            self.layout.reference || matches!(elem.struct_type, StructType::Reference);
        next.layout.quote = if matches!(elem.struct_type, StructType::Quote) {
            *counter += 1;
            Some(*counter)
        } else {
            self.layout.quote
        };
        next.layout.ruby = match elem.struct_type {
            StructType::RB => Some(RubyPart::Base),
            StructType::RT => Some(RubyPart::Text),
            StructType::RP => Some(RubyPart::Punct),
            _ => self.layout.ruby,
        };
        let length = |key: &str| number(key).filter(|v| v.is_finite());
        next.layout.start_indent = length("StartIndent").unwrap_or(self.layout.start_indent);
        next.layout.end_indent = length("EndIndent").unwrap_or(self.layout.end_indent);
        next.layout.text_indent = length("TextIndent").unwrap_or(self.layout.text_indent);
        next.layout.inline_element = Self::is_inline_level(&elem.struct_type) && self.in_paragraph;
        next.in_paragraph = if Self::holds_text(&elem.struct_type) {
            true
        } else if Self::is_inline_level(&elem.struct_type)
            || matches!(elem.struct_type, StructType::NonStruct)
        {
            self.in_paragraph
        } else {
            false
        };
        // `/WritingMode` is inheritable (Table 343): RlTb is right to left.
        next.rtl = match elem.attributes.get("WritingMode").and_then(|v| v.as_name()) {
            Some("RlTb") => Some(true),
            Some("LrTb" | "TbRl") => Some(false),
            _ => self.rtl,
        };
        next.print_field = match super::layout_attributes::PrintField::of(elem) {
            Some(field)
                if matches!(
                    field.role,
                    Some(
                        super::layout_attributes::PrintFieldRole::CheckBox
                            | super::layout_attributes::PrintFieldRole::RadioButton
                    )
                ) =>
            {
                Some(field.checked)
            },
            _ => self.print_field,
        };
        if elem.struct_type == StructType::L {
            next.list_numbering = elem
                .attributes
                .get("ListNumbering")
                .and_then(|n| n.as_name())
                .and_then(ListNumbering::from_name);
        }
        next
    }

    fn descend(self, child: &StructType, counter: &mut u32) -> Self {
        let heading_level = match child {
            StructType::H1 => Some(1),
            StructType::H2 => Some(2),
            StructType::H3 => Some(3),
            StructType::H4 => Some(4),
            StructType::H5 => Some(5),
            StructType::H6 => Some(6),
            // Generic /H carries no level on its own.
            StructType::H => Some(self.heading_level.unwrap_or(1)),
            // A heading's inline children (its text, a Span, Link or the
            // Reference to a footnote) are part of it. Elements that start
            // content of their own are not, even when a producer nests them
            // where their reference sits: a Note or FENote (§14.8.4.5) is the
            // footnote, drawn at the foot of the page, and a Figure, Formula,
            // Table, list, Caption or Aside is a block of its own. A grouping
            // element is judged by what it holds (`descend_into`).
            StructType::Note
            | StructType::FENote
            | StructType::Figure
            | StructType::Formula
            | StructType::Table
            | StructType::L
            | StructType::Caption
            | StructType::Aside => None,
            _ => self.heading_level,
        };
        // A label or body is a list item's only directly under an `LI`:
        // `Lbl` also labels other elements (§14.8.4.3) — a contents entry's
        // page number, a note's number — and there it is no list item.
        let list_role = match child {
            StructType::Lbl if self.under_li => Some(ListRole::Lbl),
            StructType::LBody if self.under_li => Some(ListRole::LBody),
            StructType::Lbl | StructType::LBody => self.list_role,
            // A list nested in an item's body stays part of that body.
            StructType::LI => Some(self.list_role.unwrap_or(ListRole::LI)),
            // L starts list context but doesn't itself hold MCRs as items;
            // its LI children promote to ListRole::LI on descent.
            StructType::L => self.list_role,
            _ => self.list_role,
        };
        let block_id = if Self::is_paragraph_block(child) {
            *counter += 1;
            *counter
        } else {
            self.block_id
        };
        // A Sect/Art/Part opens a new logical section (§14.8.4.2); its own
        // block_id (just bumped above) becomes the section id its descendants
        // inherit. Other elements keep the enclosing section.
        let section_id = match child {
            StructType::Sect | StructType::Art | StructType::Part => Some(block_id),
            _ => self.section_id,
        };
        let in_table = self.in_table
            || matches!(
                child,
                StructType::Table
                    | StructType::THead
                    | StructType::TBody
                    | StructType::TFoot
                    | StructType::TR
                    | StructType::TH
                    | StructType::TD
            );
        let preformatted = self.preformatted || matches!(child, StructType::Code);
        Self {
            heading_level,
            list_role,
            list_numbering: self.list_numbering,
            // The outermost container wins: a quotation inside a quotation is
            // one quotation, and the entries of a contents list stay in it.
            container: self.container.or(match child {
                StructType::BlockQuote => Some((StructContainer::BlockQuote, block_id)),
                StructType::Caption => Some((StructContainer::Caption, block_id)),
                StructType::TOC => Some((StructContainer::Toc, block_id)),
                StructType::Index | StructType::BibEntry => {
                    Some((StructContainer::Reference, block_id))
                },
                StructType::Reference if !self.in_paragraph => {
                    Some((StructContainer::Reference, block_id))
                },
                _ => None,
            }),
            block_id,
            section_id,
            in_table,
            row_id: match child {
                StructType::TR | StructType::LI => Some(block_id),
                _ => self.row_id,
            },
            preformatted,
            under_li: matches!(child, StructType::LI | StructType::L),
            rtl: self.rtl,
            print_field: self.print_field,
            // The placed element a run is in stays its region; `descend_into`
            // decides inline content and the paragraph context.
            layout: InlineLayout {
                inline_element: false,
                ..self.layout
            },
            in_paragraph: self.in_paragraph,
            at_note: false,
        }
    }
}

/// Traverse the structure tree and extract ordered content for a specific page.
///
/// This performs a pre-order traversal of the structure tree, extracting
/// marked content references in document order.
///
/// # Arguments
/// * `struct_tree` - The structure tree root
/// * `page_num` - The page number to extract content for
///
/// # Returns
/// * Vector of ordered content items for the specified page
pub fn traverse_structure_tree(
    struct_tree: &StructTreeRoot,
    page_num: u32,
) -> Result<Vec<OrderedContent>, Error> {
    let mut result = Vec::new();
    let mut block_counter = 0u32;

    // Traverse each root element
    for root_elem in &struct_tree.root_elements {
        traverse_element(
            root_elem,
            page_num,
            InheritedContext::default(),
            &mut block_counter,
            &mut result,
        )?;
    }

    Ok(result)
}

/// Traverse the structure tree once and build content for ALL pages.
///
/// This is much more efficient than calling `traverse_structure_tree` once per page,
/// which would walk the entire tree N times. Instead, we walk the tree once and
/// collect content items into per-page buckets.
///
/// Returns a HashMap mapping page numbers to their ordered content items.
pub fn traverse_structure_tree_all_pages(
    struct_tree: &StructTreeRoot,
) -> std::collections::HashMap<u32, Vec<OrderedContent>> {
    let mut result: std::collections::HashMap<u32, Vec<OrderedContent>> =
        std::collections::HashMap::new();

    let mut block_counter = 0u32;
    for root_elem in &struct_tree.root_elements {
        traverse_element_all_pages(
            root_elem,
            InheritedContext::default(),
            &mut block_counter,
            &mut result,
        );
    }

    result
}

/// Recursively traverse a structure element, collecting content for all pages.
///
/// `ctx` carries inherited semantics from heading and list ancestors so deeply
/// nested MCRs (e.g. `H1 → Span → MCR`, `LI → LBody → Span → MCR`) emit
/// content tagged with the right role, not just the immediate parent's role.
fn traverse_element_all_pages(
    elem: &StructElem,
    ctx: InheritedContext,
    block_counter: &mut u32,
    result: &mut std::collections::HashMap<u32, Vec<OrderedContent>>,
) {
    let struct_type_str = format!("{:?}", elem.struct_type);
    let parsed_type = elem.struct_type.clone();
    let descended = ctx.descend_into(elem, block_counter);
    let is_heading_inherited = descended.heading_level.is_some();
    let is_block = elem.struct_type.is_block();
    let is_word_break = elem.struct_type.is_word_break();

    // /ActualText is resolved separately via `build_actualtext_index`
    // — assemblers consult the index to position the replacement and to
    // suppress descendant MCIDs (per ISO 32000-1:2008 §14.9.4 the
    // replacement covers the entire subtree, but emitting it has to
    // respect the multi-page emit-once rule which a per-page traversal
    // cannot enforce). The traversal therefore continues to record
    // descendant MCIDs so the structure-order MCID list stays complete;
    // the assembler drops the suppressed ones at emit time.

    // Process children in order
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef {
                mcid,
                page,
                scope: mcid_scope,
            } => {
                result.entry(*page).or_default().push(OrderedContent {
                    page: *page,
                    mcid: Some(*mcid),
                    struct_type: struct_type_str.clone(),
                    parsed_type: parsed_type.clone(),
                    is_heading: is_heading_inherited,
                    heading_level: descended.heading_level,
                    list_role: descended.list_role,
                    list_numbering: descended.list_numbering,
                    is_block,
                    is_word_break: false,
                    block_id: descended.block_id,
                    section_id: descended.section_id,
                    in_table: descended.in_table,
                    row_id: descended.row_id,
                    preformatted: descended.preformatted,
                    actual_text: None,
                    mcid_scope: Some(mcid_scope.clone()),
                    object: None,
                    container: descended.container,
                    lang: elem.lang.clone(),
                    rtl: descended.rtl == Some(true),
                    print_field: descended.print_field,
                    layout: descended.layout,
                });
            },

            StructChild::StructElem(child_elem) => {
                // If parent is WB, emit word break markers before processing child
                if is_word_break {
                    let child_pages = collect_pages(child_elem);
                    for page in child_pages {
                        result.entry(page).or_default().push(OrderedContent {
                            page,
                            mcid: None,
                            struct_type: struct_type_str.clone(),
                            parsed_type: parsed_type.clone(),
                            is_heading: false,
                            heading_level: None,
                            list_role: descended.list_role,
                            list_numbering: descended.list_numbering,
                            is_block: false,
                            is_word_break: true,
                            block_id: descended.block_id,
                            section_id: descended.section_id,
                            in_table: descended.in_table,
                            row_id: descended.row_id,
                            preformatted: descended.preformatted,
                            actual_text: None,
                            mcid_scope: None,
                            object: None,
                            container: descended.container,
                            lang: elem.lang.clone(),
                            rtl: descended.rtl == Some(true),
                            print_field: descended.print_field,
                            layout: descended.layout,
                        });
                    }
                }
                traverse_element_all_pages(child_elem, descended, block_counter, result);
            },

            StructChild::ObjectRef(_obj_num, _gen) => {
                log::debug!("Skipping unresolved ObjectRef({}, {})", _obj_num, _gen);
            },

            StructChild::ObjectReference { obj, page, kind } => {
                let page = page.or(elem.page).unwrap_or(0);
                let item =
                    object_item(page, *obj, *kind, &struct_type_str, &parsed_type, &descended);
                result.entry(page).or_default().push(item);
            },
        }
    }
}

/// The content item for an element whose content is the whole object `obj`.
/// An annotation travels under [`object_reference_mcid`] so that its text
/// spans are ordered like marked content; so does a form XObject, whose text
/// spans carry the form's scope; an image XObject has no text spans and
/// carries no id.
fn object_item(
    page: u32,
    obj: ObjectRef,
    kind: StructObjectKind,
    struct_type_str: &str,
    parsed_type: &StructType,
    descended: &InheritedContext,
) -> OrderedContent {
    OrderedContent {
        page,
        mcid: (kind.is_annotation() || kind.is_form()).then(|| object_reference_mcid(obj)),
        struct_type: struct_type_str.to_string(),
        parsed_type: parsed_type.clone(),
        is_heading: descended.heading_level.is_some(),
        heading_level: descended.heading_level,
        list_role: descended.list_role,
        list_numbering: descended.list_numbering,
        is_block: parsed_type.is_block(),
        is_word_break: false,
        block_id: descended.block_id,
        section_id: descended.section_id,
        in_table: descended.in_table,
        row_id: descended.row_id,
        preformatted: descended.preformatted,
        actual_text: None,
        // A form's text spans carry the form's own scope: the text drawn by
        // the form XObject is read under the id the reference gives it.
        mcid_scope: if kind.is_annotation() {
            Some(McidScope::Page(page))
        } else if kind.is_form() {
            Some(McidScope::Form(obj))
        } else {
            None
        },
        object: Some((obj, kind)),
        container: descended.container,
        lang: None,
        rtl: descended.rtl == Some(true),
        print_field: descended.print_field,
        layout: descended.layout,
    }
}

/// Collect all page numbers that a structure element has content on.
fn collect_pages(elem: &StructElem) -> Vec<u32> {
    let mut pages = Vec::new();
    collect_pages_recursive(elem, &mut pages);
    pages.sort_unstable();
    pages.dedup();
    pages
}

fn collect_pages_recursive(elem: &StructElem, pages: &mut Vec<u32>) {
    if let Some(page) = elem.page {
        pages.push(page);
    }
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { page, .. } => {
                pages.push(*page);
            },
            StructChild::StructElem(child_elem) => {
                collect_pages_recursive(child_elem, pages);
            },
            _ => {},
        }
    }
}

/// Recursively traverse a structure element.
///
/// Performs pre-order traversal:
/// 1. Process current element's marked content (if on target page)
/// 2. Recursively process children in order
/// 3. Handle WB (word break) elements by emitting markers
fn traverse_element(
    elem: &StructElem,
    target_page: u32,
    ctx: InheritedContext,
    block_counter: &mut u32,
    result: &mut Vec<OrderedContent>,
) -> Result<(), Error> {
    let struct_type_str = format!("{:?}", elem.struct_type);
    let parsed_type = elem.struct_type.clone();
    let descended = ctx.descend_into(elem, block_counter);
    let is_heading_inherited = descended.heading_level.is_some();
    let is_block = elem.struct_type.is_block();
    let is_word_break = elem.struct_type.is_word_break();

    // /ActualText is resolved separately via `build_actualtext_index`;
    // see `traverse_element_all_pages` for the rationale.

    // If this is a WB (word break) element, emit a word break marker
    if is_word_break {
        result.push(OrderedContent {
            page: target_page,
            mcid: None,
            struct_type: struct_type_str.clone(),
            parsed_type: parsed_type.clone(),
            is_heading: false,
            heading_level: None,
            list_role: descended.list_role,
            list_numbering: descended.list_numbering,
            is_block: false,
            is_word_break: true,
            block_id: descended.block_id,
            section_id: descended.section_id,
            in_table: descended.in_table,
            row_id: descended.row_id,
            preformatted: descended.preformatted,
            actual_text: None,
            mcid_scope: None,
            object: None,
            container: descended.container,
            lang: elem.lang.clone(),
            rtl: descended.rtl == Some(true),
            print_field: descended.print_field,
            layout: descended.layout,
        });
        // WB elements typically have no children, but process any just in case
    }

    // Process children in order
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef {
                mcid,
                page,
                scope: mcid_scope,
            } => {
                // If this marked content is on the target page, add it
                if *page == target_page {
                    result.push(OrderedContent {
                        page: *page,
                        mcid: Some(*mcid),
                        struct_type: struct_type_str.clone(),
                        parsed_type: parsed_type.clone(),
                        is_heading: is_heading_inherited,
                        heading_level: descended.heading_level,
                        list_role: descended.list_role,
                        list_numbering: descended.list_numbering,
                        is_block,
                        is_word_break: false,
                        block_id: descended.block_id,
                        section_id: descended.section_id,
                        in_table: descended.in_table,
                        row_id: descended.row_id,
                        preformatted: descended.preformatted,
                        actual_text: None,
                        mcid_scope: Some(mcid_scope.clone()),
                        object: None,
                        container: descended.container,
                        lang: elem.lang.clone(),
                        rtl: descended.rtl == Some(true),
                        print_field: descended.print_field,
                        layout: descended.layout,
                    });
                }
            },

            StructChild::StructElem(child_elem) => {
                // Recursively traverse child element
                traverse_element(child_elem, target_page, descended, block_counter, result)?;
            },

            StructChild::ObjectRef(_obj_num, _gen) => {
                // ObjectRef should be resolved at parse time (structure/parser.rs).
                // If we encounter one here, it means the reference couldn't be resolved.
                log::debug!("Skipping unresolved ObjectRef({}, {})", _obj_num, _gen);
            },

            StructChild::ObjectReference { obj, page, kind } => {
                let page = page.or(elem.page).unwrap_or(0);
                if page == target_page {
                    result.push(object_item(
                        page,
                        *obj,
                        *kind,
                        &struct_type_str,
                        &parsed_type,
                        &descended,
                    ));
                }
            },
        }
    }

    Ok(())
}

/// Check if a structure element has any content on the target page.
///
/// Used only by tests since per-element ActualText gating moved into
/// the [`ActualTextIndex`] (which records per-emission `first_page`).
#[cfg(test)]
fn has_content_on_page(elem: &StructElem, target_page: u32) -> bool {
    if elem.page == Some(target_page) {
        return true;
    }
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { page, .. } => {
                if *page == target_page {
                    return true;
                }
            },
            StructChild::StructElem(child_elem) => {
                if has_content_on_page(child_elem, target_page) {
                    return true;
                }
            },
            _ => {},
        }
    }
    false
}

/// Build an [`ActualTextIndex`] resolving every structure-tree
/// `/ActualText` declaration in a single pre-order traversal.
///
/// Per ISO 32000-1:2008 §14.9.4, a structure element may carry an
/// `/ActualText` entry that replaces all of its descendant content for
/// text-extraction purposes. The replacement scope is the bearing
/// element's subtree. When ActualText scopes nest, the inner
/// replacement wins for the `(page, mcid)` pairs the inner element
/// covers.
///
/// The returned index lets every extraction surface apply ActualText
/// consistently:
///   - `covered_mcids` lists `(page, mcid)` pairs whose raw glyph spans
///     must be suppressed.
///   - `mcid_to_actual_text` resolves the innermost replacement for
///     each covered `(page, mcid)` whose pair sits on the bearing
///     element's first page (or the inner scope's first page when
///     nested) — consumers iterate per-page MCIDs in structure-tree
///     order and emit `mcid_to_actual_text[(page, mcid)]` whenever the
///     value changes across consecutive covered MCIDs, giving
///     correct one-emission-per-replacement output.
///   - `suppress_only` is the rest: `(page, mcid)` pairs on a non-first
///     page of a multi-page subtree, where the replacement has already
///     fired on the bearing element's first page; the raw glyphs are
///     still suppressed but no second emission is produced.
///
/// Empty `/ActualText` strings and elements with no descendant MCID
/// contribute nothing.
pub fn build_actualtext_index(struct_tree: &StructTreeRoot) -> ActualTextIndex {
    let mut idx = ActualTextIndex::new();
    for root in &struct_tree.root_elements {
        walk_actualtext(root, None, &mut idx);
    }
    idx
}

/// One ActualText scope, threaded down the traversal so descendant
/// `(scope, mcid)` pairs know which scope to attribute them to.
#[derive(Clone)]
struct ActiveScope {
    /// Innermost active replacement text.
    text: Arc<str>,
    /// First page (in pre-order) on which a Page-scoped descendant
    /// MCID of this ActualText scope appears. The emit-once-across-
    /// pages rule applies *only* to Page-scoped descendants: a
    /// multi-page subtree emits once on `first_page` and `suppress_only`
    /// covers the rest. Form- and Pattern-scoped descendants live in
    /// their own per-stream namespace (ISO 32000-1:2008 §14.7.4.3); each
    /// one emits at its own anchor.
    ///
    /// `None` when the subtree has no Page-scoped MCR descendant — in
    /// which case the suppress-only fallback is irrelevant.
    first_page: Option<u32>,
}

/// Pre-order walker for [`build_actualtext_index`].
///
/// `inherited` carries the innermost active scope from our ancestors.
/// For each element bearing `/ActualText` we pre-scan our own subtree
/// to find the first Page-scoped page (so the across-pages emit-once
/// rule still works), then walk children with our scope active.
fn walk_actualtext(elem: &StructElem, inherited: Option<ActiveScope>, idx: &mut ActualTextIndex) {
    let own_text: Option<Arc<str>> = elem
        .actual_text
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(Arc::from);

    let active = if let Some(text) = own_text {
        // Pre-scan to find this scope's first Page-scoped descendant.
        // Subtrees with *only* Form/Pattern descendants get
        // `first_page = None` — the per-stream namespaces don't share
        // an emit-once rule (there is no "first page" for a Form
        // XObject's content stream from the structure tree's
        // perspective).
        //
        // When the subtree has no descendant MCR of any kind, drop
        // the scope: nothing to attach to.
        if has_any_mcr(elem) {
            Some(ActiveScope {
                text,
                first_page: first_page_in_subtree(elem),
            })
        } else {
            None
        }
    } else {
        None
    };

    // The active scope for our subtree: our own if any, else inherited.
    // Inner-wins: when our own scope exists, we override inherited for
    // every descendant.
    let scope = active.clone().or(inherited.clone());

    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef {
                mcid,
                page,
                scope: mcid_scope,
            } => {
                if let Some(ref s) = scope {
                    let key = (mcid_scope.clone(), *mcid);
                    idx.covered_mcids.insert(key.clone());

                    // Emit-once rule:
                    // - Page-scoped: emit on the first page seen, suppress
                    //   on the others (cross-page subtrees).
                    // - Form/Pattern-scoped: emit on every covered key;
                    //   each form/pattern is its own namespace and the
                    //   StructElem covers one such stream at most for
                    //   each contained MCID.
                    let should_emit = match mcid_scope {
                        crate::structure::McidScope::Page(_) => s.first_page == Some(*page),
                        crate::structure::McidScope::Form(_)
                        | crate::structure::McidScope::Pattern(_) => true,
                    };

                    if should_emit {
                        idx.mcid_to_actual_text.insert(key, s.text.clone());
                    } else {
                        // Non-first-page coverage for a multi-page Page
                        // subtree: suppress raw glyphs but do not
                        // re-emit; the replacement already fired on
                        // `s.first_page`.
                        idx.suppress_only.insert(key);
                    }
                }
            },
            StructChild::StructElem(child_elem) => {
                walk_actualtext(child_elem, scope.clone(), idx);
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {
                // Unresolved external reference — consistent with the
                // rest of the traversal, we skip.
            },
        }
    }
}

/// Find the first Page-scoped page (in pre-order) on which any
/// descendant MCR inside `elem`'s subtree sits. `None` when no
/// descendant is Page-scoped (the subtree may still have Form- or
/// Pattern-scoped descendants).
fn first_page_in_subtree(elem: &StructElem) -> Option<u32> {
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { page, scope, .. } => {
                if matches!(scope, crate::structure::McidScope::Page(_)) {
                    return Some(*page);
                }
            },
            StructChild::StructElem(c) => {
                if let Some(p) = first_page_in_subtree(c) {
                    return Some(p);
                }
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {},
        }
    }
    None
}

/// Returns true when `elem`'s subtree contains at least one
/// `MarkedContentRef` of any scope.
fn has_any_mcr(elem: &StructElem) -> bool {
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { .. } => return true,
            StructChild::StructElem(c) => {
                if has_any_mcr(c) {
                    return true;
                }
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {},
        }
    }
    false
}

/// Extract all marked content IDs in reading order for a page.
///
/// This is a simpler interface that just returns the MCIDs in order,
/// which can be used to reorder extracted text blocks.
///
/// Note: Word break (WB) markers are filtered out since they don't have MCIDs.
/// Use `traverse_structure_tree` directly if you need word break information.
///
/// # Arguments
/// * `struct_tree` - The structure tree root
/// * `page_num` - The page number
///
/// # Returns
/// * Vector of MCIDs in reading order
pub fn extract_reading_order(
    struct_tree: &StructTreeRoot,
    page_num: u32,
) -> Result<Vec<u32>, Error> {
    let ordered_content = traverse_structure_tree(struct_tree, page_num)?;
    Ok(ordered_content
        .into_iter()
        .filter_map(|c| c.mcid) // Filter out word break markers (mcid=None)
        .collect())
}

#[cfg(test)]
mod tests {
    /// The outermost container wins: a quotation inside a quotation is one
    /// quotation, and a caption inside it does not start another container.
    #[test]
    fn test_the_outermost_container_wins() {
        let page = McidScope::Page(0);
        let mcr = |mcid| StructChild::MarkedContentRef {
            mcid,
            page: 0,
            scope: page.clone(),
        };
        let mut inner_quote = StructElem::new(StructType::BlockQuote);
        inner_quote.add_child(mcr(1));
        let mut caption = StructElem::new(StructType::Caption);
        caption.add_child(mcr(2));
        let mut outer = StructElem::new(StructType::BlockQuote);
        outer.add_child(mcr(0));
        outer.add_child(StructChild::StructElem(Box::new(inner_quote)));
        outer.add_child(StructChild::StructElem(Box::new(caption)));
        let mut after = StructElem::new(StructType::BlockQuote);
        after.add_child(mcr(3));
        let mut root = StructElem::new(StructType::Document);
        root.add_child(StructChild::StructElem(Box::new(outer)));
        root.add_child(StructChild::StructElem(Box::new(after)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(root);

        let items = traverse_structure_tree_all_pages(&tree);
        let containers: Vec<_> = items[&0].iter().map(|c| c.container).collect();
        let first = containers[0].expect("in a container");
        assert_eq!(first.0, StructContainer::BlockQuote);
        assert_eq!(containers[1], Some(first));
        assert_eq!(containers[2], Some(first), "a caption inside a quotation stays in it");
        let second = containers[3].expect("the next quotation");
        assert_ne!(second.1, first.1, "a separate quotation is a separate container");
    }

    /// A heading's inline children keep its level; a footnote, figure,
    /// table, list or caption nested in it starts content of its own.
    #[test]
    fn test_blocks_nested_in_a_heading_do_not_inherit_its_level() {
        let mut counter = 0;
        let h1 = InheritedContext::default().descend(&StructType::H1, &mut counter);
        assert_eq!(h1.heading_level, Some(1));
        for inline in [StructType::Span, StructType::Link, StructType::Reference] {
            assert_eq!(h1.descend(&inline, &mut counter).heading_level, Some(1));
        }
        for block in [
            StructType::Note,
            StructType::FENote,
            StructType::Figure,
            StructType::Table,
            StructType::L,
            StructType::Caption,
        ] {
            let ctx = h1.descend(&StructType::Reference, &mut counter);
            assert_eq!(ctx.descend(&block, &mut counter).heading_level, None, "{block:?}");
        }
    }

    use super::*;
    use crate::structure::types::{StructChild, StructElem, StructType};

    /// The layout context each run of a small tagged tree takes, by MCID.
    fn layouts(root: StructElem) -> std::collections::HashMap<u32, InlineLayout> {
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(root);
        traverse_structure_tree_all_pages(&tree)[&0]
            .iter()
            .filter_map(|c| Some((c.mcid?, c.layout)))
            .collect()
    }

    fn mcr(mcid: u32) -> StructChild {
        StructChild::MarkedContentRef {
            mcid,
            page: 0,
            scope: McidScope::Page(0),
        }
    }

    fn elem(t: StructType, kids: Vec<StructChild>) -> StructChild {
        let mut e = StructElem::new(t);
        for k in kids {
            e.add_child(k);
        }
        StructChild::StructElem(Box::new(e))
    }

    fn root(kids: Vec<StructChild>) -> StructElem {
        let mut r = StructElem::new(StructType::Document);
        for k in kids {
            r.add_child(k);
        }
        r
    }

    #[test]
    fn test_a_cells_own_border_and_padding_supersede_the_tables() {
        use crate::object::Object;
        let name = |n: &str| Object::Name(n.into());
        let mut td = StructElem::new(StructType::TD);
        td.attributes.insert("BorderStyle".into(), name("Hidden"));
        td.attributes.insert(
            "BackgroundColor".into(),
            Object::Array(vec![Object::Real(1.0), Object::Real(1.0), Object::Integer(0)]),
        );
        td.add_child(mcr(0));
        let mut other = StructElem::new(StructType::TD);
        other.add_child(mcr(1));
        let mut tr = StructElem::new(StructType::TR);
        tr.add_child(StructChild::StructElem(Box::new(td)));
        tr.add_child(StructChild::StructElem(Box::new(other)));
        let mut table = StructElem::new(StructType::Table);
        table
            .attributes
            .insert("TBorderStyle".into(), name("Solid"));
        table
            .attributes
            .insert("TPadding".into(), Object::Integer(3));
        table.add_child(StructChild::StructElem(Box::new(tr)));
        let l = layouts(root(vec![StructChild::StructElem(Box::new(table))]));
        let own = l[&0].cell_box.expect("a cell");
        assert_eq!(own.border, [Some(TableBorder::None); 4]);
        assert_eq!(own.padding, [Some(3.0); 4]);
        assert_eq!(own.background, Some([1.0, 1.0, 0.0]));
        assert_eq!(l[&1].cell_box.expect("a cell").border, [Some(TableBorder::Solid); 4]);
    }

    #[test]
    fn test_only_an_inline_element_in_a_paragraph_is_inline_content() {
        let l = layouts(root(vec![
            elem(
                StructType::Sect,
                vec![
                    elem(StructType::NonStruct, vec![mcr(0)]),
                    elem(StructType::Span, vec![mcr(1)]),
                ],
            ),
            elem(StructType::P, vec![mcr(2), elem(StructType::Span, vec![mcr(3)])]),
        ]));
        assert!(!l[&0].inline_element, "a NonStruct is no inline element");
        assert!(!l[&1].inline_element, "a Span directly in a Sect is in no paragraph");
        assert!(!l[&2].inline_element && l[&3].inline_element);
    }

    #[test]
    fn test_a_placed_element_is_a_region_and_decoration_and_quotes_are_scoped() {
        let mut span = StructElem::new(StructType::Span);
        span.attributes
            .insert("Placement".into(), crate::object::Object::Name("Block".into()));
        span.add_child(mcr(1));
        let mut div = StructElem::new(StructType::Div);
        div.attributes
            .insert("TextDecorationType".into(), crate::object::Object::Name("Underline".into()));
        div.add_child(mcr(4));
        div.add_child(elem(StructType::P, vec![mcr(5)]));
        let l = layouts(root(vec![
            elem(StructType::P, vec![mcr(0), StructChild::StructElem(Box::new(span))]),
            elem(
                StructType::P,
                vec![
                    elem(StructType::Quote, vec![mcr(2)]),
                    elem(StructType::Quote, vec![mcr(3)]),
                ],
            ),
            StructChild::StructElem(Box::new(div)),
            elem(
                StructType::Note,
                vec![
                    elem(StructType::Lbl, vec![mcr(6)]),
                    elem(
                        StructType::L,
                        vec![elem(
                            StructType::LI,
                            vec![elem(StructType::Lbl, vec![mcr(7)])],
                        )],
                    ),
                ],
            ),
        ]));
        assert!(l[&0].placed_block.is_none() && l[&1].placed_block.is_some());
        assert!(l[&2].quote.is_some() && l[&3].quote.is_some() && l[&2].quote != l[&3].quote);
        use super::super::layout_attributes::TextDecoration;
        assert_eq!(l[&4].decoration, TextDecoration::Underline, "the Div's own content");
        assert_eq!(l[&5].decoration, TextDecoration::None, "a nested paragraph");
        assert!(l[&6].note_label, "the note's own label");
        assert!(!l[&7].note_label, "a list bullet inside the note");
    }

    #[test]
    fn test_simple_traversal() {
        // Create a simple structure tree:
        // Document
        //   ├─ P (MCID=0, page=0)
        //   └─ P (MCID=1, page=0)
        let mut root = StructElem::new(StructType::Document);

        let mut p1 = StructElem::new(StructType::P);
        p1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut p2 = StructElem::new(StructType::P);
        p2.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        root.add_child(StructChild::StructElem(Box::new(p1)));
        root.add_child(StructChild::StructElem(Box::new(p2)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        // Extract reading order
        let order = extract_reading_order(&struct_tree, 0).unwrap();
        assert_eq!(order, vec![0, 1]);
    }

    #[test]
    fn test_page_filtering() {
        // Create structure with content on different pages
        let mut root = StructElem::new(StructType::Document);

        let mut p1 = StructElem::new(StructType::P);
        p1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut p2 = StructElem::new(StructType::P);
        p2.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });

        root.add_child(StructChild::StructElem(Box::new(p1)));
        root.add_child(StructChild::StructElem(Box::new(p2)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        // Extract page 0 - should only get MCID 0
        let order_page_0 = extract_reading_order(&struct_tree, 0).unwrap();
        assert_eq!(order_page_0, vec![0]);

        // Extract page 1 - should only get MCID 1
        let order_page_1 = extract_reading_order(&struct_tree, 1).unwrap();
        assert_eq!(order_page_1, vec![1]);
    }

    #[test]
    fn test_nested_structure() {
        // Create nested structure:
        // Document
        //   └─ Sect
        //       ├─ H1 (MCID=0)
        //       └─ P (MCID=1)
        let mut root = StructElem::new(StructType::Document);

        let mut sect = StructElem::new(StructType::Sect);

        let mut h1 = StructElem::new(StructType::H1);
        h1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut p = StructElem::new(StructType::P);
        p.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        sect.add_child(StructChild::StructElem(Box::new(h1)));
        sect.add_child(StructChild::StructElem(Box::new(p)));

        root.add_child(StructChild::StructElem(Box::new(sect)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        // Should traverse in order: H1 (MCID 0), then P (MCID 1)
        let order = extract_reading_order(&struct_tree, 0).unwrap();
        assert_eq!(order, vec![0, 1]);
    }

    #[test]
    fn test_word_break_elements() {
        // Create structure with WB (word break) elements for CJK text:
        // P
        //   ├─ Span (MCID=0) - "你好"
        //   ├─ WB             - word boundary marker
        //   └─ Span (MCID=1) - "世界"
        let mut root = StructElem::new(StructType::P);

        let mut span1 = StructElem::new(StructType::Span);
        span1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let wb = StructElem::new(StructType::WB);

        let mut span2 = StructElem::new(StructType::Span);
        span2.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        root.add_child(StructChild::StructElem(Box::new(span1)));
        root.add_child(StructChild::StructElem(Box::new(wb)));
        root.add_child(StructChild::StructElem(Box::new(span2)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        // traverse_structure_tree should include the word break marker
        let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
        assert_eq!(ordered.len(), 3); // MCID 0, WB, MCID 1
        assert_eq!(ordered[0].mcid, Some(0));
        assert!(!ordered[0].is_word_break);
        assert_eq!(ordered[1].mcid, None); // WB has no MCID
        assert!(ordered[1].is_word_break);
        assert_eq!(ordered[2].mcid, Some(1));
        assert!(!ordered[2].is_word_break);

        // extract_reading_order should filter out WB markers
        let mcids = extract_reading_order(&struct_tree, 0).unwrap();
        assert_eq!(mcids, vec![0, 1]); // Only MCIDs, no WB
    }

    #[test]
    fn test_empty_tree() {
        let struct_tree = StructTreeRoot::new();
        let order = extract_reading_order(&struct_tree, 0).unwrap();
        assert!(order.is_empty());
    }

    #[test]
    fn test_empty_page() {
        let mut root = StructElem::new(StructType::Document);
        let mut p = StructElem::new(StructType::P);
        p.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        root.add_child(StructChild::StructElem(Box::new(p)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        // Page 5 has no content
        let order = extract_reading_order(&struct_tree, 5).unwrap();
        assert!(order.is_empty());
    }

    #[test]
    fn test_nested_heading_propagates_is_heading_to_inner_mcr() {
        // Word365 / docling pattern: H1 wraps Span which holds the actual MCR.
        // The MCR must inherit is_heading from its H1 ancestor, not from
        // the immediate Span parent (Span.is_heading() == false).
        // Reproduces an earlier report word365_structure regression.
        let mut h1 = StructElem::new(StructType::H1);
        let mut span = StructElem::new(StructType::Span);
        span.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        h1.add_child(StructChild::StructElem(Box::new(span)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(h1);

        let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
        let heading_mcrs: Vec<_> = ordered.iter().filter(|c| c.is_heading).collect();
        assert_eq!(
            heading_mcrs.len(),
            1,
            "H1 → Span → MCR must propagate is_heading=true to the inner MCR"
        );
        assert_eq!(heading_mcrs[0].mcid, Some(0));
        // Same expectation from the all-pages traversal used by markdown.
        let by_page = traverse_structure_tree_all_pages(&struct_tree);
        let heading_mcrs_all: Vec<_> = by_page
            .get(&0)
            .unwrap()
            .iter()
            .filter(|c| c.is_heading)
            .collect();
        assert_eq!(heading_mcrs_all.len(), 1);
    }

    #[test]
    fn test_nested_li_lbody_keeps_list_context() {
        // word365 / pdfa pattern: LI → LBody → MCR. LBody is the list-item
        // body and must be tagged as such; LI ancestry must be discoverable
        // when emitting markdown bullets.
        let mut li = StructElem::new(StructType::LI);
        let mut lbody = StructElem::new(StructType::LBody);
        lbody.add_child(StructChild::MarkedContentRef {
            mcid: 7,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        li.add_child(StructChild::StructElem(Box::new(lbody)));
        let mut l = StructElem::new(StructType::L);
        l.add_child(StructChild::StructElem(Box::new(li)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(l);

        let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
        let li_mcrs: Vec<_> = ordered
            .iter()
            .filter(|c| matches!(c.list_role, Some(crate::structure::ListRole::LBody)))
            .collect();
        assert_eq!(
            li_mcrs.len(),
            1,
            "LI → LBody → MCR must carry list_role=LBody on the inner MCR"
        );
    }

    /// A grouping element under a heading is judged by what it holds: with
    /// a paragraph in it, its content is its own; with only the heading's
    /// runs, the heading's level passes on.
    #[test]
    fn test_a_grouping_element_in_a_heading_is_judged_by_its_children() {
        let level_of = |group: StructType, child: StructType| {
            let mut head = StructElem::new(StructType::H1);
            let mut grouping = StructElem::new(group);
            let mut inner = StructElem::new(child);
            inner.add_child(StructChild::MarkedContentRef {
                mcid: 7,
                page: 0,
                scope: crate::structure::McidScope::Page(0),
            });
            grouping.add_child(StructChild::StructElem(Box::new(inner)));
            head.add_child(StructChild::StructElem(Box::new(grouping)));
            let mut tree = StructTreeRoot::new();
            tree.add_root_element(head);
            let ordered = traverse_structure_tree(&tree, 0).unwrap();
            ordered
                .iter()
                .find(|c| c.mcid == Some(7))
                .unwrap()
                .heading_level
        };
        assert_eq!(level_of(StructType::Div, StructType::P), None);
        assert_eq!(level_of(StructType::Sect, StructType::P), None);
        assert_eq!(level_of(StructType::Div, StructType::Span), Some(1));
        assert_eq!(level_of(StructType::Sect, StructType::Span), Some(1));
    }

    /// A grouping element in a heading is judged by what stands under it,
    /// looking through nested grouping elements: a section in a section
    /// holding only the heading's runs passes the level, one holding a
    /// paragraph does not; code, a reference and an unmapped custom type
    /// stay in the heading's text; a grouping chain past the depth cap keeps
    /// no level.
    #[test]
    fn test_a_grouping_element_in_a_heading_is_judged_through_nested_groups() {
        let level_under = |path: &[StructType]| {
            let mut inner = StructElem::new(path[path.len() - 1].clone());
            inner.add_child(StructChild::MarkedContentRef {
                mcid: 7,
                page: 0,
                scope: crate::structure::McidScope::Page(0),
            });
            for t in path[..path.len() - 1].iter().rev() {
                let mut outer = StructElem::new(t.clone());
                outer.add_child(StructChild::StructElem(Box::new(inner)));
                inner = outer;
            }
            let mut head = StructElem::new(StructType::H1);
            head.add_child(StructChild::StructElem(Box::new(inner)));
            let mut tree = StructTreeRoot::new();
            tree.add_root_element(head);
            let ordered = traverse_structure_tree(&tree, 0).unwrap();
            ordered
                .iter()
                .find(|c| c.mcid == Some(7))
                .unwrap()
                .heading_level
        };
        use StructType::{Code, Custom, Div, Reference, Sect, Span, P};
        assert_eq!(level_under(&[Sect, Sect, Span]), Some(1));
        assert_eq!(level_under(&[Sect, Div, Span]), Some(1));
        assert_eq!(level_under(&[Sect, Sect, P]), None);
        assert_eq!(level_under(&[Sect, Code]), Some(1));
        assert_eq!(level_under(&[Sect, Reference]), Some(1));
        assert_eq!(level_under(&[Sect, Custom("Marker".into())]), Some(1));
        let mut deep = vec![Sect; 40];
        deep.push(Span);
        assert_eq!(level_under(&deep), None);
    }

    /// D8b coverage — every standard heading level (H1..H6) propagates
    /// to a deeply nested MCR. Parametrised over all six levels in the
    /// same test to keep the lock-in compact.
    #[test]
    fn test_nested_heading_propagates_for_h1_through_h6() {
        let levels = [
            (StructType::H1, 1u8),
            (StructType::H2, 2),
            (StructType::H3, 3),
            (StructType::H4, 4),
            (StructType::H5, 5),
            (StructType::H6, 6),
        ];
        for (h_type, expected_level) in levels {
            // H? → Sect → Span → MCR (3-level nesting, reflects the
            // worst-case shape seen in word365_structure-class fixtures).
            let mut head = StructElem::new(h_type.clone());
            let mut sect = StructElem::new(StructType::Sect);
            let mut span = StructElem::new(StructType::Span);
            span.add_child(StructChild::MarkedContentRef {
                mcid: 42,
                page: 0,
                scope: crate::structure::McidScope::Page(0),
            });
            sect.add_child(StructChild::StructElem(Box::new(span)));
            head.add_child(StructChild::StructElem(Box::new(sect)));
            let mut tree = StructTreeRoot::new();
            tree.add_root_element(head);

            let ordered = traverse_structure_tree(&tree, 0).unwrap();
            let item = ordered.iter().find(|c| c.mcid == Some(42)).unwrap();
            assert!(
                item.is_heading,
                "H{} → Sect → Span → MCR must carry is_heading=true",
                expected_level
            );
            assert_eq!(
                item.heading_level,
                Some(expected_level),
                "H{} ancestor must propagate heading_level={}",
                expected_level,
                expected_level
            );
        }
    }

    /// D8b coverage — generic /H without an explicit level reports
    /// heading_level=Some(1) (the only sensible default per spec
    /// §14.8.4.2 when no surrounding heading exists).
    #[test]
    fn test_generic_h_without_level_defaults_to_h1() {
        let mut h = StructElem::new(StructType::H);
        let mut span = StructElem::new(StructType::Span);
        span.add_child(StructChild::MarkedContentRef {
            mcid: 9,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        h.add_child(StructChild::StructElem(Box::new(span)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(h);
        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        let item = ordered.iter().find(|c| c.mcid == Some(9)).unwrap();
        assert!(item.is_heading);
        assert_eq!(item.heading_level, Some(1));
    }

    /// D8b negative case — adjacent heading and body MCRs at the same
    /// nesting level must keep their respective roles. A bug that
    /// "leaked" heading flag from a prior sibling into the next would
    /// flip every body paragraph after a heading into a heading.
    #[test]
    fn test_heading_role_does_not_bleed_into_following_paragraph() {
        let mut doc = StructElem::new(StructType::Document);
        let mut h1 = StructElem::new(StructType::H1);
        h1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut p = StructElem::new(StructType::P);
        p.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        doc.add_child(StructChild::StructElem(Box::new(h1)));
        doc.add_child(StructChild::StructElem(Box::new(p)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(doc);

        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        let h_item = ordered.iter().find(|c| c.mcid == Some(0)).unwrap();
        let p_item = ordered.iter().find(|c| c.mcid == Some(1)).unwrap();
        assert!(h_item.is_heading);
        assert!(!p_item.is_heading, "sibling P must not inherit H1's flag");
        assert_eq!(p_item.heading_level, None);
    }

    /// D8b coverage — list role variants on direct MCRs (LI carrying
    /// its own MCR without LBody/Lbl wrappers) and LBody siblings
    /// inside one LI.
    #[test]
    fn test_list_numbering_names_follow_table_347() {
        assert_eq!(ListNumbering::from_name("Decimal"), Some(ListNumbering::Decimal));
        assert_eq!(ListNumbering::from_name("None"), Some(ListNumbering::None));
        assert_eq!(ListNumbering::from_name("Bogus"), None);
        assert!(ListNumbering::UpperRoman.is_ordered() && !ListNumbering::Disc.is_ordered());
        assert!(!ListNumbering::None.is_ordered());
        assert_eq!(ListNumbering::LowerAlpha.html_type(), Some("a"));
        assert_eq!(ListNumbering::Decimal.html_type(), None);
    }

    /// Only an `LI`'s own `Lbl` is a list label: one inside the item's body
    /// (a note's number, a contents entry's page) labels its own element.
    #[test]
    fn test_only_an_items_own_label_is_a_list_label() {
        let mut counter = 0;
        let item = InheritedContext::default()
            .descend(&StructType::L, &mut counter)
            .descend(&StructType::LI, &mut counter);
        assert_eq!(item.descend(&StructType::Lbl, &mut counter).list_role, Some(ListRole::Lbl));
        let body = item.descend(&StructType::LBody, &mut counter);
        let note_label = body
            .descend(&StructType::Note, &mut counter)
            .descend(&StructType::Lbl, &mut counter);
        assert_eq!(note_label.list_role, Some(ListRole::LBody), "a note's label in the body");
        // A list nested in the body stays body text; its items' labels are
        // labels again.
        let nested = body
            .descend(&StructType::L, &mut counter)
            .descend(&StructType::LI, &mut counter)
            .descend(&StructType::Lbl, &mut counter);
        assert_eq!(nested.list_role, Some(ListRole::Lbl));
        // A list whose producer left out the `LI`: its labels are labels.
        let bare = InheritedContext::default()
            .descend(&StructType::L, &mut counter)
            .descend(&StructType::Lbl, &mut counter);
        assert_eq!(bare.list_role, Some(ListRole::Lbl));
    }

    /// A list's `/ListNumbering` reaches its items; a list nested in it
    /// declares its own or none.
    #[test]
    fn test_a_list_passes_its_numbering_to_its_items_only() {
        let mut counter = 0;
        let mut list = StructElem::new(StructType::L);
        list.attributes
            .insert("ListNumbering".into(), crate::object::Object::Name("UpperRoman".into()));
        let in_list = InheritedContext::default().descend_into(&list, &mut counter);
        let item = in_list.descend(&StructType::LI, &mut counter);
        assert_eq!(item.list_numbering, Some(ListNumbering::UpperRoman));
        let nested = item.descend_into(&StructElem::new(StructType::L), &mut counter);
        assert_eq!(nested.list_numbering, None, "the nested list declares none");
    }

    #[test]
    fn test_list_role_variants() {
        // Tree:
        // L
        //   ├─ LI (mcid=0, direct)         → role = LI
        //   └─ LI
        //        ├─ Lbl  (mcid=1)          → role = Lbl
        //        └─ LBody (mcid=2)         → role = LBody
        let mut l = StructElem::new(StructType::L);
        let mut li_a = StructElem::new(StructType::LI);
        li_a.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut li_b = StructElem::new(StructType::LI);
        let mut lbl = StructElem::new(StructType::Lbl);
        lbl.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut lbody = StructElem::new(StructType::LBody);
        lbody.add_child(StructChild::MarkedContentRef {
            mcid: 2,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        li_b.add_child(StructChild::StructElem(Box::new(lbl)));
        li_b.add_child(StructChild::StructElem(Box::new(lbody)));
        l.add_child(StructChild::StructElem(Box::new(li_a)));
        l.add_child(StructChild::StructElem(Box::new(li_b)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(l);

        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        let m0 = ordered.iter().find(|c| c.mcid == Some(0)).unwrap();
        let m1 = ordered.iter().find(|c| c.mcid == Some(1)).unwrap();
        let m2 = ordered.iter().find(|c| c.mcid == Some(2)).unwrap();
        assert!(matches!(m0.list_role, Some(ListRole::LI)));
        assert!(matches!(m1.list_role, Some(ListRole::Lbl)));
        assert!(matches!(m2.list_role, Some(ListRole::LBody)));
        // None of the list MCRs are headings.
        assert!(!m0.is_heading && !m1.is_heading && !m2.is_heading);
    }

    /// D5 coverage at the traversal layer — block_id must increment
    /// across sibling block elements but stay constant inside one
    /// block, even when the block contains multiple Span children.
    #[test]
    fn test_block_id_groups_within_block_and_changes_across() {
        let mut doc = StructElem::new(StructType::Document);
        let mut p1 = StructElem::new(StructType::P);
        let mut span_a = StructElem::new(StructType::Span);
        span_a.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut span_b = StructElem::new(StructType::Span);
        span_b.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        p1.add_child(StructChild::StructElem(Box::new(span_a)));
        p1.add_child(StructChild::StructElem(Box::new(span_b)));
        let mut p2 = StructElem::new(StructType::P);
        p2.add_child(StructChild::MarkedContentRef {
            mcid: 2,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        doc.add_child(StructChild::StructElem(Box::new(p1)));
        doc.add_child(StructChild::StructElem(Box::new(p2)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(doc);

        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        let m0 = ordered.iter().find(|c| c.mcid == Some(0)).unwrap();
        let m1 = ordered.iter().find(|c| c.mcid == Some(1)).unwrap();
        let m2 = ordered.iter().find(|c| c.mcid == Some(2)).unwrap();
        assert_eq!(m0.block_id, m1.block_id, "two MCRs inside the same /P must share block_id");
        assert_ne!(
            m0.block_id, m2.block_id,
            "MCRs in different /P elements must have different block_id"
        );
        assert!(m0.block_id > 0, "block_id should be positive once any block is entered");
    }

    /// D5 coverage — Span elements at the root (no enclosing block)
    /// keep block_id=0 so the converter's "Some, Some, equal" check
    /// stays well-defined.
    #[test]
    fn test_root_span_has_block_id_zero() {
        let mut span = StructElem::new(StructType::Span);
        span.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);
        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        assert_eq!(ordered[0].block_id, 0);
    }

    #[test]
    fn test_object_ref_skipped() {
        let mut root = StructElem::new(StructType::Document);
        root.add_child(StructChild::ObjectRef(42, 0));
        root.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        let order = extract_reading_order(&struct_tree, 0).unwrap();
        assert_eq!(order, vec![0]);
    }

    #[test]
    fn test_traverse_all_pages() {
        let mut root = StructElem::new(StructType::Document);

        let mut p1 = StructElem::new(StructType::P);
        p1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut p2 = StructElem::new(StructType::P);
        p2.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });

        let mut p3 = StructElem::new(StructType::P);
        p3.add_child(StructChild::MarkedContentRef {
            mcid: 2,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        root.add_child(StructChild::StructElem(Box::new(p1)));
        root.add_child(StructChild::StructElem(Box::new(p2)));
        root.add_child(StructChild::StructElem(Box::new(p3)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        let all_pages = traverse_structure_tree_all_pages(&struct_tree);
        assert_eq!(all_pages.len(), 2); // pages 0 and 1
        assert_eq!(all_pages[&0].len(), 2); // MCIDs 0 and 2
        assert_eq!(all_pages[&1].len(), 1); // MCID 1
    }

    #[test]
    fn test_actual_text_descendants_recorded_for_assembler_suppression() {
        // The per-page traversal continues to record descendant MCIDs
        // when their ancestor carries /ActualText. The replacement
        // itself is resolved separately via `build_actualtext_index`
        // (so multi-page emit-once stays consistent across paths). The
        // assembler then suppresses the descendant MCID and emits the
        // replacement at the anchor's position.
        let mut root = StructElem::new(StructType::Document);
        let mut elem = StructElem::new(StructType::Span);
        elem.actual_text = Some("Replacement text".to_string());
        elem.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        root.add_child(StructChild::StructElem(Box::new(elem)));
        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
        // Descendant MCID still present and uncoated; assembler drops
        // it via covered_mcids from the index.
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0].mcid, Some(0));
        assert_eq!(ordered[0].actual_text, None);

        // The replacement is resolved separately.
        let idx = build_actualtext_index(&struct_tree);
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 0)));
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(0), 0))
                .map(|s| &**s),
            Some("Replacement text")
        );
    }

    #[test]
    fn test_actual_text_wrong_page() {
        let mut root = StructElem::new(StructType::Document);

        let mut elem = StructElem::new(StructType::Span);
        elem.actual_text = Some("Replacement".to_string());
        elem.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });

        root.add_child(StructChild::StructElem(Box::new(elem)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        // Page 0 has no descendant MCID, so per-page traversal returns
        // empty. The index records the (page-1, MCID-0) coverage.
        let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
        assert!(ordered.is_empty());
        let idx = build_actualtext_index(&struct_tree);
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(1), 0)));
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(1), 0))
                .map(|s| &**s),
            Some("Replacement")
        );
    }

    #[test]
    fn test_heading_and_block_flags() {
        let mut root = StructElem::new(StructType::Document);

        let mut h1 = StructElem::new(StructType::H1);
        h1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut span = StructElem::new(StructType::Span);
        span.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        root.add_child(StructChild::StructElem(Box::new(h1)));
        root.add_child(StructChild::StructElem(Box::new(span)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
        assert_eq!(ordered.len(), 2);
        assert!(ordered[0].is_heading);
        assert!(ordered[0].is_block);
        assert!(!ordered[1].is_heading);
        assert!(!ordered[1].is_block);
    }

    #[test]
    fn test_collect_pages() {
        let mut elem = StructElem::new(StructType::Document);
        elem.page = Some(0);

        let mut child = StructElem::new(StructType::P);
        child.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });
        child.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 2,
            scope: crate::structure::McidScope::Page(2),
        });

        elem.add_child(StructChild::StructElem(Box::new(child)));

        let pages = collect_pages(&elem);
        assert_eq!(pages, vec![0, 1, 2]);
    }

    #[test]
    fn test_traverse_all_pages_with_actual_text_does_not_repeat_per_page() {
        // Per the multi-page emit-once rule (PDF spec §14.9.4 positions
        // ActualText as a region replacement, not a per-page
        // repetition), the per-page traversal no longer carries
        // actual_text — instead it surfaces every descendant MCID so
        // the assembler can suppress them. The index records ONE
        // emission with first_page = 0.
        let mut root = StructElem::new(StructType::Document);
        let mut elem = StructElem::new(StructType::Span);
        elem.actual_text = Some("Hello".to_string());
        elem.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        elem.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });
        root.add_child(StructChild::StructElem(Box::new(elem)));
        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        let all_pages = traverse_structure_tree_all_pages(&struct_tree);
        assert!(all_pages.contains_key(&0));
        assert!(all_pages.contains_key(&1));
        // Descendant MCIDs surface on their own page, with no
        // actual_text on the OrderedContent itself.
        #[expect(clippy::iter_over_hash_type, reason = "asserts on every entry")]
        for items in all_pages.values() {
            for item in items {
                assert!(item.actual_text.is_none());
            }
        }
        let idx = build_actualtext_index(&struct_tree);
        // The bearing element covers both pages; first page wins for
        // emission, the second is suppress-only.
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 0)));
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(1), 1)));
        assert!(idx
            .mcid_to_actual_text
            .contains_key(&(crate::structure::McidScope::Page(0), 0)));
        assert!(idx
            .suppress_only
            .contains(&(crate::structure::McidScope::Page(1), 1)));
    }

    #[test]
    fn test_traverse_all_pages_word_break_with_children() {
        let mut root = StructElem::new(StructType::P);

        let mut wb = StructElem::new(StructType::WB);
        let mut child = StructElem::new(StructType::Span);
        child.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        wb.add_child(StructChild::StructElem(Box::new(child)));

        root.add_child(StructChild::StructElem(Box::new(wb)));

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        let all_pages = traverse_structure_tree_all_pages(&struct_tree);
        let page0 = &all_pages[&0];
        // Should have word break marker and the child's MCID
        assert!(page0.iter().any(|c| c.is_word_break));
        assert!(page0.iter().any(|c| c.mcid == Some(0)));
    }

    #[test]
    fn test_traverse_all_pages_object_ref() {
        let mut root = StructElem::new(StructType::Document);
        root.add_child(StructChild::ObjectRef(99, 0));
        root.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut struct_tree = StructTreeRoot::new();
        struct_tree.add_root_element(root);

        let all_pages = traverse_structure_tree_all_pages(&struct_tree);
        assert_eq!(all_pages[&0].len(), 1);
        assert_eq!(all_pages[&0][0].mcid, Some(0));
    }

    #[test]
    fn test_has_content_on_page_deep() {
        let mut root = StructElem::new(StructType::Document);
        let mut sect = StructElem::new(StructType::Sect);
        let mut p = StructElem::new(StructType::P);
        p.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 3,
            scope: crate::structure::McidScope::Page(3),
        });
        sect.add_child(StructChild::StructElem(Box::new(p)));
        root.add_child(StructChild::StructElem(Box::new(sect)));

        assert!(has_content_on_page(&root, 3));
        assert!(!has_content_on_page(&root, 0));
    }

    // === ActualTextIndex builder tests ===
    //
    // The builder satisfies these invariants per ISO 32000-1:2008 §14.9.4:
    //   - Every (page, MCID) under an ActualText-bearing element is recorded
    //     in `covered_mcids`.
    //   - The bearing element's first page (min pre-order page of any
    //     descendant MCR) is the emission page; that page's (page, mcid)
    //     pairs land in `mcid_to_actual_text` with the innermost active
    //     replacement.
    //   - Pairs on non-first pages land in `suppress_only` to suppress
    //     raw glyphs without re-emitting (emit-once across pages).
    //   - When ActualText scopes nest, the inner replacement wins for
    //     `(page, mcid)` keys the inner scope covers (recorded under
    //     the inner scope's text in `mcid_to_actual_text`).

    #[test]
    fn test_actualtext_index_simple_single_mcid() {
        // Span /ActualText "fi" /K 0 on page 0.
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some("fi".to_string());
        span.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);

        let idx = build_actualtext_index(&tree);
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 0)));
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(0), 0))
                .map(|s| &**s),
            Some("fi")
        );
        assert!(idx.suppress_only.is_empty());
    }

    #[test]
    fn test_actualtext_index_nested_inner_wins() {
        // Outer Span /ActualText "outer" wrapping inner Span /ActualText
        // "inner" wrapping MCID 5. Inner replacement must win for MCID 5.
        let mut inner = StructElem::new(StructType::Span);
        inner.actual_text = Some("inner".to_string());
        inner.add_child(StructChild::MarkedContentRef {
            mcid: 5,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut outer = StructElem::new(StructType::Span);
        outer.actual_text = Some("outer".to_string());
        outer.add_child(StructChild::StructElem(Box::new(inner)));

        let mut tree = StructTreeRoot::new();
        tree.add_root_element(outer);

        let idx = build_actualtext_index(&tree);
        // The leaf MCID is covered by the INNER text (inner-wins).
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(0), 5))
                .map(|s| &**s),
            Some("inner")
        );
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 5)));
    }

    #[test]
    fn test_actualtext_index_nested_outer_sibling_with_inner_subtree() {
        // CRITICAL-1 shape:
        //   Outer Span /ActualText "O" /K [Inner /K 0, MCID 1]
        //   Inner Span /ActualText "I" /K 0
        // Expected: (page 0, MCID 0) → "I"; (page 0, MCID 1) → "O".
        // Both are covered; both must emit (the outer is NOT shadowed
        // even though the inner exists, because MCID 1 belongs to the
        // outer scope only).
        let mut inner = StructElem::new(StructType::Span);
        inner.actual_text = Some("I".to_string());
        inner.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut outer = StructElem::new(StructType::Span);
        outer.actual_text = Some("O".to_string());
        outer.add_child(StructChild::StructElem(Box::new(inner)));
        outer.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });

        let mut tree = StructTreeRoot::new();
        tree.add_root_element(outer);
        let idx = build_actualtext_index(&tree);

        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(0), 0))
                .map(|s| &**s),
            Some("I")
        );
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(0), 1))
                .map(|s| &**s),
            Some("O")
        );
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 0)));
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 1)));
    }

    #[test]
    fn test_actualtext_index_multi_page_first_page_emits_others_suppress() {
        // /H1 /ActualText "Heading X" covering MCIDs on pages 0 AND 1.
        // The bearing element's first descendant in pre-order sits on
        // page 1 first, then page 0 — the first descendant wins (page 1).
        let mut h1 = StructElem::new(StructType::H1);
        h1.actual_text = Some("Heading X".to_string());
        h1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });
        h1.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(h1);
        let idx = build_actualtext_index(&tree);
        // Both descendant pairs are covered.
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(1), 0)));
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 1)));
        // The first MCR in pre-order is (page 1, MCID 0): that page
        // wins for emission.
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(1), 0))
                .map(|s| &**s),
            Some("Heading X")
        );
        // The other-page MCR is suppress-only.
        assert!(idx
            .suppress_only
            .contains(&(crate::structure::McidScope::Page(0), 1)));
        assert!(!idx
            .mcid_to_actual_text
            .contains_key(&(crate::structure::McidScope::Page(0), 1)));
    }

    #[test]
    fn test_actualtext_index_multi_mcid_subtree() {
        // Span /ActualText "expanded" /K [7 8 9]. All three MCIDs
        // suppressed; all three share the same replacement on page 0.
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some("expanded".to_string());
        for m in [7, 8, 9] {
            span.add_child(StructChild::MarkedContentRef {
                mcid: m,
                page: 0,
                scope: crate::structure::McidScope::Page(0),
            });
        }
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);
        let idx = build_actualtext_index(&tree);
        for m in [7, 8, 9] {
            assert!(idx
                .covered_mcids
                .contains(&(crate::structure::McidScope::Page(0), m)));
            assert_eq!(
                idx.mcid_to_actual_text
                    .get(&(crate::structure::McidScope::Page(0), m))
                    .map(|s| &**s),
                Some("expanded")
            );
        }
    }

    #[test]
    fn test_actualtext_index_no_actualtext_yields_empty() {
        // A plain tree with no /ActualText anywhere builds an empty index.
        let mut p = StructElem::new(StructType::P);
        p.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(p);
        let idx = build_actualtext_index(&tree);
        assert!(idx.is_empty());
        assert!(idx.mcid_to_actual_text.is_empty());
        assert!(idx.covered_mcids.is_empty());
    }

    #[test]
    fn test_actualtext_index_empty_actualtext_is_ignored() {
        // An empty /ActualText string MUST be ignored: a producer that
        // wrote it likely means "no replacement".
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some(String::new());
        span.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);
        let idx = build_actualtext_index(&tree);
        assert!(idx.is_empty());
    }

    #[test]
    fn test_actualtext_index_no_descendant_mcid_drops_scope() {
        // /ActualText with no descendant MCID has nothing to attach
        // to and contributes no entries.
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some("ghost".to_string());
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);
        let idx = build_actualtext_index(&tree);
        assert!(idx.is_empty());
    }

    #[test]
    fn test_actualtext_index_figure_with_actualtext() {
        // Figure /ActualText "logo text". Same shape as a Span.
        let mut fig = StructElem::new(StructType::Figure);
        fig.actual_text = Some("logo text".to_string());
        fig.add_child(StructChild::MarkedContentRef {
            mcid: 4,
            page: 2,
            scope: crate::structure::McidScope::Page(2),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(fig);
        let idx = build_actualtext_index(&tree);
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(2), 4))
                .map(|s| &**s),
            Some("logo text")
        );
    }

    #[test]
    fn test_actualtext_index_cross_page_mcid_collision() {
        // CRITICAL-2 shape: page 0 has /H1 /ActualText "Heading" /K MCID 0
        // (covered); page 1 has a plain /P /K MCID 0 (NOT covered).
        // The (page, mcid) keying must keep them independent.
        let mut h1 = StructElem::new(StructType::H1);
        h1.actual_text = Some("Heading".to_string());
        h1.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut p = StructElem::new(StructType::P);
        p.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });

        let mut doc = StructElem::new(StructType::Document);
        doc.add_child(StructChild::StructElem(Box::new(h1)));
        doc.add_child(StructChild::StructElem(Box::new(p)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(doc);

        let idx = build_actualtext_index(&tree);
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 0)));
        // Page-1 MCID 0 is NOT covered: it belongs to a plain /P with
        // no /ActualText.
        assert!(!idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(1), 0)));
        assert!(!idx
            .suppress_only
            .contains(&(crate::structure::McidScope::Page(1), 0)));
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(0), 0))
                .map(|s| &**s),
            Some("Heading")
        );
    }

    // ============================================================================
    // McidScope (ISO 32000-1:2008 §14.7.4.3) — per-content-stream MCID namespaces.
    //
    // The earlier `(page, mcid)` keying silently merged MCIDs that
    // came from distinct content streams on the same page. Per spec,
    // page content / Form XObject content / Tiling Pattern content
    // each define their own MCID namespace. These tests lock in that
    // the builder keeps them apart.
    // ============================================================================

    /// The canonical bug shape: two Form XObjects on the same page,
    /// both emitting MCID 0, each wrapped by an ActualText-bearing
    /// StructElem. The pre-fix `(page, mcid)` keying would have
    /// collapsed them onto `(0, 0) → "Y"` (last-writer-wins). The
    /// fix keys by `(McidScope::Form(form_ref), mcid)` and keeps
    /// both replacements distinct.
    #[test]
    fn two_forms_with_same_mcid_on_same_page_do_not_collide() {
        let form_a = crate::object::ObjectRef::new(100, 0);
        let form_b = crate::object::ObjectRef::new(101, 0);

        let mut span_a = StructElem::new(StructType::Span);
        span_a.actual_text = Some("X".to_string());
        span_a.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Form(form_a),
        });

        let mut span_b = StructElem::new(StructType::Span);
        span_b.actual_text = Some("Y".to_string());
        span_b.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Form(form_b),
        });

        let mut doc = StructElem::new(StructType::Document);
        doc.add_child(StructChild::StructElem(Box::new(span_a)));
        doc.add_child(StructChild::StructElem(Box::new(span_b)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(doc);

        let idx = build_actualtext_index(&tree);

        // Both keys present.
        let key_a = (crate::structure::McidScope::Form(form_a), 0);
        let key_b = (crate::structure::McidScope::Form(form_b), 0);
        assert!(idx.covered_mcids.contains(&key_a));
        assert!(idx.covered_mcids.contains(&key_b));

        // Each form's replacement preserved — pre-fix, the second
        // overwrote the first.
        assert_eq!(idx.mcid_to_actual_text.get(&key_a).map(|s| &**s), Some("X"));
        assert_eq!(idx.mcid_to_actual_text.get(&key_b).map(|s| &**s), Some("Y"));
    }

    /// Form-scoped MCID lookup uses `McidScope::Form` regardless of
    /// the page number recorded on the MCR (`/Pg`) — the form's
    /// content stream is the namespace.
    #[test]
    fn actualtext_with_stm_form_resolves_to_form_scope() {
        let form_ref = crate::object::ObjectRef::new(42, 0);
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some("alt".to_string());
        span.add_child(StructChild::MarkedContentRef {
            mcid: 3,
            page: 0,
            scope: crate::structure::McidScope::Form(form_ref),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);

        let idx = build_actualtext_index(&tree);
        let key = (crate::structure::McidScope::Form(form_ref), 3);
        assert!(idx.covered_mcids.contains(&key));
        assert_eq!(idx.mcid_to_actual_text.get(&key).map(|s| &**s), Some("alt"));
        // Page-scoped lookup with the same MCID MUST miss — the keys
        // are different namespaces.
        assert!(!idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), 3)));
    }

    /// Same as above but for Tiling Patterns (§8.7.3.3 + §14.7.4.3).
    #[test]
    fn actualtext_with_stm_pattern_resolves_to_pattern_scope() {
        let pattern_ref = crate::object::ObjectRef::new(7, 0);
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some("dec".to_string());
        span.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Pattern(pattern_ref),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);

        let idx = build_actualtext_index(&tree);
        let key = (crate::structure::McidScope::Pattern(pattern_ref), 1);
        assert!(idx.covered_mcids.contains(&key));
        assert_eq!(idx.mcid_to_actual_text.get(&key).map(|s| &**s), Some("dec"));
    }

    /// Two Tiling Patterns on the same page emit MCID 0 in their
    /// own streams — the index keeps them distinct.
    #[test]
    fn pattern_with_actualtext_keys_under_pattern_scope() {
        let pat_a = crate::object::ObjectRef::new(70, 0);
        let pat_b = crate::object::ObjectRef::new(71, 0);

        let mut span_a = StructElem::new(StructType::Span);
        span_a.actual_text = Some("alpha".to_string());
        span_a.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Pattern(pat_a),
        });

        let mut span_b = StructElem::new(StructType::Span);
        span_b.actual_text = Some("beta".to_string());
        span_b.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Pattern(pat_b),
        });

        let mut doc = StructElem::new(StructType::Document);
        doc.add_child(StructChild::StructElem(Box::new(span_a)));
        doc.add_child(StructChild::StructElem(Box::new(span_b)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(doc);

        let idx = build_actualtext_index(&tree);
        let ka = (crate::structure::McidScope::Pattern(pat_a), 0);
        let kb = (crate::structure::McidScope::Pattern(pat_b), 0);
        assert_eq!(idx.mcid_to_actual_text.get(&ka).map(|s| &**s), Some("alpha"));
        assert_eq!(idx.mcid_to_actual_text.get(&kb).map(|s| &**s), Some("beta"));
    }

    /// When the MCR omits `/Stm` (the parser hands the builder a
    /// `McidScope::Page(p)`), the page namespace is used.
    #[test]
    fn actualtext_without_stm_falls_back_to_page_scope() {
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some("plain".to_string());
        span.add_child(StructChild::MarkedContentRef {
            mcid: 5,
            page: 2,
            scope: crate::structure::McidScope::Page(2),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);

        let idx = build_actualtext_index(&tree);
        let key = (crate::structure::McidScope::Page(2), 5);
        assert!(idx.covered_mcids.contains(&key));
        assert_eq!(idx.mcid_to_actual_text.get(&key).map(|s| &**s), Some("plain"));
    }

    /// Robustness: a malformed parent_tree / cycle should not panic
    /// the builder. Tests the no-MCR case (the rest of the builder
    /// is exercised by other tests).
    #[test]
    fn malformed_mcr_dict_does_not_panic_in_builder() {
        // No descendants at all — drops the scope, returns empty index.
        let mut span = StructElem::new(StructType::Span);
        span.actual_text = Some("ghost".to_string());
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(span);
        let idx = build_actualtext_index(&tree);
        assert!(idx.is_empty());
    }

    /// Mixed scopes under one ActualText: Page-scoped descendants
    /// follow the cross-page first-page rule; Form-scoped descendants
    /// emit at every covered key (each form is its own namespace).
    #[test]
    fn mixed_scopes_under_one_actualtext_use_per_namespace_rules() {
        let form_ref = crate::object::ObjectRef::new(50, 0);
        let mut outer = StructElem::new(StructType::Span);
        outer.actual_text = Some("alt".to_string());
        // Page-scoped, page 0: this is the "first page" → emits.
        outer.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        // Page-scoped, page 1: not the first page → suppress-only.
        outer.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 1,
            scope: crate::structure::McidScope::Page(1),
        });
        // Form-scoped: independent namespace, emits regardless of
        // page-scope first-page logic.
        outer.add_child(StructChild::MarkedContentRef {
            mcid: 0,
            page: 0,
            scope: crate::structure::McidScope::Form(form_ref),
        });
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(outer);

        let idx = build_actualtext_index(&tree);

        let page0 = (crate::structure::McidScope::Page(0), 0);
        let page1 = (crate::structure::McidScope::Page(1), 1);
        let formk = (crate::structure::McidScope::Form(form_ref), 0);

        // Page-scope first-page emits.
        assert_eq!(idx.mcid_to_actual_text.get(&page0).map(|s| &**s), Some("alt"));
        // Page-scope non-first-page is suppress-only.
        assert!(idx.suppress_only.contains(&page1));
        assert!(!idx.mcid_to_actual_text.contains_key(&page1));
        // Form-scope emits independently of the page-first-page rule.
        assert_eq!(idx.mcid_to_actual_text.get(&formk).map(|s| &**s), Some("alt"));
    }
}
