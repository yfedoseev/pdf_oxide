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
        let mut contents = Vec::new();
        contents_of(root, &mut contents);
        walk_actualtext(root, None, &mut contents.iter(), &mut idx);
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
fn walk_actualtext(
    elem: &StructElem,
    inherited: Option<ActiveScope>,
    contents: &mut std::slice::Iter<'_, Contents>,
    idx: &mut ActualTextIndex,
) {
    let contents_here = contents.next().copied().unwrap_or_default();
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
        if contents_here.has_any_mcr {
            Some(ActiveScope {
                text,
                first_page: contents_here.first_page,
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
                walk_actualtext(child_elem, scope.clone(), contents, idx);
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {
                // Unresolved external reference — consistent with the
                // rest of the traversal, we skip.
            },
        }
    }
}

/// What the marked content under an element is.
#[derive(Clone, Copy, Default)]
struct Contents {
    /// Whether there is a `MarkedContentRef` of any scope.
    has_any_mcr: bool,
    /// The page of the first one of a page, in pre-order.
    first_page: Option<u32>,
}

/// Add the contents of `elem` and of each element under it, in pre-order: each element
/// is looked at once, however many elements with an `/ActualText` stand around it.
fn contents_of(elem: &StructElem, all: &mut Vec<Contents>) -> Contents {
    let place = all.len();
    all.push(Contents::default());
    let mut here = Contents::default();
    for child in &elem.children {
        let under = match child {
            StructChild::MarkedContentRef { page, scope, .. } => Contents {
                has_any_mcr: true,
                first_page: matches!(scope, crate::structure::McidScope::Page(_)).then_some(*page),
            },
            StructChild::StructElem(child) => contents_of(child, all),
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => continue,
        };
        here.has_any_mcr |= under.has_any_mcr;
        here.first_page = here.first_page.or(under.first_page);
    }
    all[place] = here;
    here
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
#[path = "_tests/traversal__tests.rs"]
mod tests;
