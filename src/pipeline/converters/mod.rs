//! Output converters for the text extraction pipeline.
//!
//! This module provides the OutputConverter trait and implementations for
//! converting ordered text spans to various output formats.
//!
//! # Available Converters
//!
//! - [`MarkdownOutputConverter`]: Convert to Markdown format
//! - [`HtmlOutputConverter`]: Convert to HTML format
//! - [`PlainTextConverter`]: Convert to plain text
//!
//! # Example
//!
//! ```ignore
//! use pdf_oxide::pipeline::converters::{OutputConverter, MarkdownOutputConverter};
//! use pdf_oxide::pipeline::TextPipelineConfig;
//!
//! let converter = MarkdownOutputConverter::new();
//! let config = TextPipelineConfig::default();
//! let output = converter.convert(&ordered_spans, &config)?;
//! ```

mod html;
mod line_buffer;
mod markdown;
// For the host-only tests of `document.rs`.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use html::HEADINGS_JUDGED;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use markdown::heading_shape_probe;
mod plain_text;
pub mod toc_detector;

pub use html::HtmlOutputConverter;
pub use markdown::MarkdownOutputConverter;
pub use plain_text::PlainTextConverter;
pub use toc_detector::{TocDetector, TocEntry};

use crate::error::Result;
use crate::geometry::Rect;
use crate::layout::TextSpan;
use crate::pipeline::{OrderedTextSpan, StructRole, TextPipelineConfig};
use crate::structure::table_extractor::Table;
use crate::structure::StructContainer;

/// Bullet glyphs commonly used as list markers in PDFs, whatever the font.
///
/// U+F0B7 is the Symbol font's bullet: a symbol font with a Microsoft symbol
/// cmap (3,0) maps byte `xx` to U+F0xx, and Symbol's `0xB7` is its bullet.
const BULLET_CHARS: &[char] = &[
    '►', '•', '▪', '▸', '‣', '◦', '●', '■', '◆', '○', '□', '❍', '❖', '✓', '✔', '➢', '➤', '\x7f',
    '\u{F0B7}',
];

/// Bullets of the Wingdings family, as the private-use code points its
/// symbol cmap gives them (`l` ●, `n` ■, `o` □, `q` ❑, `u` ◆, `v` ❖, `0xA7` ▪,
/// and the arrow and check bullets `0xD8`, `0xFA`, `0xFC`). The same codes
/// in the Symbol font are Greek letters (`l` λ, `n` ν, `u` υ, `q` θ, `o` ο,
/// `v` ϖ), so they are bullets only in a dingbat font.
const DINGBAT_BULLETS: &[char] = &[
    '\u{F06C}', '\u{F06E}', '\u{F06F}', '\u{F071}', '\u{F075}', '\u{F076}', '\u{F0A7}', '\u{F0D8}',
    '\u{F0FA}', '\u{F0FC}',
];

/// The deepest nesting a list is read to: a deeper reading is not evidence of
/// a hierarchy, and an unbounded depth is an unbounded indent.
const MAX_LIST_DEPTH: usize = 4;

/// One list marker, as the depth of its item is read from it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ListMarker {
    /// Left edge of the marker.
    pub x: f32,
    /// Baseline of the marker's line.
    pub y: f32,
    /// Font size of the marker.
    pub size: f32,
    /// Baseline of the last line of the item's own text: the marker's `y`
    /// for a one-line item, lower for an item whose body wraps.
    pub bottom: f32,
    /// Columns the marker and its space take in the markdown it is written as
    /// (`- ` is two, `12. ` four): a child item is indented past them.
    pub width: usize,
}

/// The nesting depth of each list marker, and the markdown column its item
/// starts at, from the markers' left edge, baseline and font size in reading
/// order.
///
/// An item is nested when it closely follows an item whose marker stands
/// further left, the way a sub-list follows its parent: the markers form a run
/// while each is within four lines below the end of the item before it (so a
/// body that wraps over many lines does not end the run), and within a run
/// depth is the number of open items to its left (a stack of marker positions,
/// 3 pt apart or more). A list that merely stands further right than another
/// on the page, one in the next column (the reading order goes back up), or
/// one a paragraph below is not nested in it. A run whose markers stand at
/// more positions than there are levels, or at positions that step unevenly or
/// by less than an indent (centred lines), is not read for depth at all. The column of an item is
/// the sum of the widths of the open items it is nested in (CommonMark 0.31
/// §5.2: a child belongs to the content column of its parent's marker).
pub(crate) fn list_marker_depths(markers: &[ListMarker]) -> Vec<(usize, usize)> {
    let mut depth = vec![0usize; markers.len()];
    let mut column = vec![0usize; markers.len()];
    let finish = |run: &mut Vec<usize>, depth: &mut Vec<usize>, column: &mut Vec<usize>| {
        let mut xs: Vec<f32> = run.iter().map(|&i| markers[i].x).collect();
        xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        let mut distinct: Vec<f32> = Vec::new();
        for x in xs {
            if distinct.last().is_none_or(|&last| x - last > 3.0) {
                distinct.push(x);
            }
        }
        // Levels step by one indent: centred lines do not.
        let steps: Vec<f32> = distinct.windows(2).map(|w| w[1] - w[0]).collect();
        let median = {
            let mut sorted = steps.clone();
            sorted.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
        };
        // An indent is a good part of an em; positions a few points apart
        // are centred lines, not levels.
        let em = run.first().map_or(10.0, |&i| markers[i].size);
        let uneven = distinct.len() > 3
            && steps
                .iter()
                .any(|&d| d < 0.6 * em || d < 0.5 * median || d > 2.0 * median);
        if distinct.len() > MAX_LIST_DEPTH || uneven {
            for &i in run.iter() {
                depth[i] = 0;
                column[i] = 0;
            }
        }
        run.clear();
    };
    // Open items, innermost last: the left edge of each marker and the
    // column its content starts at.
    let mut stack: Vec<(f32, usize)> = Vec::new();
    let mut run: Vec<usize> = Vec::new();
    let mut previous: Option<(f32, f32)> = None;
    for (i, m) in markers.iter().enumerate() {
        // A position that is not a number is evidence of nothing: the marker
        // is top level and the run ends there.
        if !m.x.is_finite() || !m.y.is_finite() || !m.size.is_finite() || !m.bottom.is_finite() {
            finish(&mut run, &mut depth, &mut column);
            stack.clear();
            previous = None;
            continue;
        }
        let follows = previous.is_some_and(|(pbottom, psize)| {
            let drop = pbottom - m.y;
            drop > 0.0 && drop <= 4.0 * m.size.max(psize)
        });
        if !follows {
            finish(&mut run, &mut depth, &mut column);
            stack.clear();
        }
        while stack.last().is_some_and(|&(top, _)| top > m.x + 3.0) {
            stack.pop();
        }
        // The column of the item this marker is nested in, if it is.
        let parent_column = match stack.last() {
            Some(&(top, _)) if (m.x - top).abs() <= 3.0 => {
                // A sibling: the open item before it is its predecessor.
                stack.pop();
                stack.last().map_or(0, |&(_, c)| c)
            },
            Some(&(_, c)) => c,
            None => 0,
        };
        depth[i] = stack.len().min(MAX_LIST_DEPTH);
        column[i] = parent_column;
        stack.push((m.x, parent_column + m.width));
        run.push(i);
        previous = Some((m.bottom, m.size));
    }
    finish(&mut run, &mut depth, &mut column);
    depth.into_iter().zip(column).collect()
}

/// The byte length of a dash marker and the white space after it at the start
/// of `text` (`- Item`, `– Item`), when it starts with one and has text after.
pub(crate) fn leading_dash_marker_len(text: &str) -> Option<usize> {
    let trimmed = text.trim_start();
    let first = trimmed.chars().next()?;
    if !is_dash_marker(first.encode_utf8(&mut [0; 4])) {
        return None;
    }
    let rest = &trimmed[first.len_utf8()..];
    let body = rest.trim_start();
    (rest.len() > body.len() && !body.is_empty()).then_some(text.len() - body.len())
}

/// Whether `text` is a dash used as a list marker: a lone hyphen, en or em
/// dash, minus sign or hyphen variant, the label of a dash-marked item.
pub(crate) fn is_dash_marker(text: &str) -> bool {
    matches!(
        text.trim(),
        "-" | "\u{2010}"
            | "\u{2011}"
            | "\u{2012}"
            | "\u{2013}"
            | "\u{2014}"
            | "\u{2015}"
            | "\u{2212}"
    )
}

/// Whether `spans[idx]` opens the body of a tagged list item that has no
/// `Lbl`: its block starts here and the span before it is no label. With an
/// `Lbl` the label is the item's marker and the body is content
/// (ISO 32000-1:2008 Table 336).
pub(crate) fn opens_a_label_free_item_body(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    let span = spans[idx];
    matches!(span.struct_role, Some(StructRole::ListItem) | Some(StructRole::ListItemBody))
        && idx.checked_sub(1).map(|p| spans[p]).is_none_or(|p| {
            p.block_id != span.block_id
                && !matches!(p.struct_role, Some(StructRole::ListItemLabel))
                && !in_one_item(p, span)
        })
}

/// Whether both spans are body text held by one list item of the structure
/// tree: a second paragraph of the item's body is no new item. A label and
/// its body, and the cells of a table row, are not that.
pub(crate) fn in_one_item(a: &OrderedTextSpan, b: &OrderedTextSpan) -> bool {
    let body = |s: &OrderedTextSpan| {
        matches!(s.struct_role, Some(StructRole::ListItem | StructRole::ListItemBody))
    };
    a.row_id.is_some() && a.row_id == b.row_id && body(a) && body(b)
}

/// Whether `spans[idx]` is a dash drawn as the marker of a tagged list item
/// that has no `Lbl`: the first run of the item's body, a dash (not a minus
/// sign, which is arithmetic) with the item's text following in the same
/// block. A dash with nothing after it is a placeholder, not a marker.
pub(crate) fn body_opens_with_a_dash_marker(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    let span = spans[idx];
    span.span.text.trim() != "\u{2212}"
        && is_dash_marker(&span.span.text)
        && opens_a_label_free_item_body(spans, idx)
        && spans[idx + 1..]
            .iter()
            .take_while(|n| n.block_id == span.block_id)
            .any(|n| !n.span.text.trim().is_empty())
}

/// A style a page sets its paragraphs in: the size, weight, slant, face and
/// colour of a run that opens a line whose sentence runs on into the next.
#[derive(Debug, Clone)]
pub(crate) struct ParagraphStyle {
    size: f32,
    weight: crate::layout::FontWeight,
    italic: bool,
    font: String,
    color: (f32, f32, f32),
}

impl ParagraphStyle {
    fn of(s: &TextSpan) -> Self {
        Self {
            size: s.font_size,
            weight: s.font_weight,
            italic: s.is_italic,
            font: face_of(&s.font_name).to_string(),
            color: (s.color.r, s.color.g, s.color.b),
        }
    }

    /// Whether `s` is set in this style. A run that opens its line must
    /// match it in face, slant and colour too (a subhead in another face
    /// than a lead paragraph of its size keeps its level); a run in mid-line
    /// (a link, an emphasised phrase in the prose) in its size and weight.
    fn sets(&self, s: &TextSpan, opens_line: bool) -> bool {
        let close = |a: f32, b: f32| (a - b).abs() <= 0.02;
        (self.size - s.font_size).abs() <= 0.1
            && self.weight == s.font_weight
            && (!opens_line
                || self.italic == s.is_italic
                    && self.font == face_of(&s.font_name)
                    && close(self.color.0, s.color.r)
                    && close(self.color.1, s.color.g)
                    && close(self.color.2, s.color.b))
    }
}

/// A font's face without its subset tag (ISO 32000-1:2008 §9.6.4: six upper
/// case letters and a plus sign before the name), so two subsets of one face
/// are one face.
fn face_of(name: &str) -> &str {
    match name.split_once('+') {
        Some((tag, face)) if tag.len() == 6 && tag.bytes().all(|b| b.is_ascii_uppercase()) => face,
        _ => name,
    }
}

/// Whether the run at `at` opens its line in `sorted` (the run before it is
/// on another baseline).
pub(crate) fn opens_its_line(sorted: &[&OrderedTextSpan], at: usize) -> bool {
    let Some(s) = sorted.get(at).map(|o| &o.span) else {
        return false;
    };
    at == 0 || {
        let p = &sorted[at - 1].span;
        (p.bbox.y - s.bbox.y).abs() > 0.5 * s.font_size.max(1.0)
    }
}

/// The styles a page sets its paragraphs in ([`ParagraphStyle`]): every run
/// that opens its line and whose sentence runs on into the next line, at its
/// left edge in its size and weight
/// ([`markdown::MarkdownOutputConverter::sentence_runs_on`]). A regular-weight
/// run in one of them is body text on the page wherever it stands — in
/// mid-line, on a paragraph's last line, as a one-line paragraph — though a
/// page that counts more runs of a smaller size sets it a fifth over its base.
/// A subhead in another face or colour than a lead paragraph of its size is
/// not in the lead's style.
pub(crate) fn paragraph_styles(sorted: &[&OrderedTextSpan]) -> Vec<ParagraphStyle> {
    let mut styles: Vec<ParagraphStyle> = Vec::new();
    for at in 0..sorted.len() {
        let s = &sorted[at].span;
        if !opens_its_line(sorted, at)
            || is_heading_weight(s.font_weight)
            || styles.iter().any(|st| st.sets(s, true))
        {
            continue;
        }
        if markdown::MarkdownOutputConverter::sentence_runs_on(sorted, at) {
            styles.push(ParagraphStyle::of(s));
        }
    }
    styles
}

/// Whether `span` is set in one of the page's paragraph styles
/// ([`paragraph_styles`]).
pub(crate) fn in_paragraph_style(
    styles: &[ParagraphStyle],
    sorted: &[&OrderedTextSpan],
    at: usize,
) -> bool {
    let Some(span) = sorted.get(at).map(|o| &o.span) else {
        return false;
    };
    let opens_line = opens_its_line(sorted, at);
    !is_heading_weight(span.font_weight) && styles.iter().any(|st| st.sets(span, opens_line))
}

/// Whether a run's weight marks it as bold enough to be a heading by weight:
/// bold, extra-bold or black, not a semibold cut. A heading set only a few
/// percent over the body stands out by weight, and a semibold part title a
/// point over a small body is a bold paragraph.
pub(crate) fn is_heading_weight(weight: crate::layout::FontWeight) -> bool {
    use crate::layout::FontWeight;
    matches!(weight, FontWeight::Bold | FontWeight::Black | FontWeight::ExtraBold)
}

/// The heading level a run's size over the body's gives it, shared by the
/// markdown and HTML converters so they agree: H1 from 1.8 times the body,
/// H2 from 1.4, H3 from 1.2, and H4 for bold text from 1.05 (the weaker
/// signal, a lower level).
pub(crate) fn heading_level_for_ratio(size_ratio: f32, is_bold: bool) -> Option<u8> {
    if size_ratio >= 1.8 {
        Some(1)
    } else if size_ratio >= 1.4 {
        Some(2)
    } else if size_ratio >= 1.2 {
        Some(3)
    } else if is_bold && size_ratio >= 1.05 {
        Some(4)
    } else {
        None
    }
}

/// The size carrying most characters among `spans`: the page's body size.
fn dominant_font_size(spans: &[OrderedTextSpan]) -> Option<f32> {
    let mut by_size: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
    for s in spans {
        let n = s.span.text.chars().filter(|c| !c.is_whitespace()).count();
        if n > 0 && s.span.font_size.is_finite() && s.span.font_size > 0.0 {
            *by_size
                .entry((s.span.font_size * 2.0).round() as i32)
                .or_default() += n;
        }
    }
    by_size
        .into_iter()
        .max_by_key(|&(k, n)| (n, k))
        .map(|(k, _)| k as f32 / 2.0)
}

/// Whether `table` is a heading a producer laid out as a table: one row of
/// cells, none a header cell, a section number in the first and its title
/// after it, every run in them bold or clearly larger than the page's body
/// text. One row of heading-sized cells arranges nothing a table arranges
/// (ISO 32000-1:2008 §14.8.4.3.3: a table is a two-dimensional arrangement
/// of data or text); one row of body-size cells is data and is not this, and
/// neither is a row of bold values — a totals row names no section.
fn is_heading_layout_table(table: &Table, body_size: f32) -> bool {
    let [row] = table.rows.as_slice() else {
        return false;
    };
    if row.is_header || row.cells.is_empty() || row.cells.iter().any(|c| c.is_header) {
        return false;
    }
    // A section number — digits in groups joined by full stops — and a
    // title that is words.
    let filled: Vec<&str> = row
        .cells
        .iter()
        .map(|c| c.text.trim())
        .filter(|t| !t.is_empty())
        .collect();
    let [number, title @ ..] = filled.as_slice() else {
        return false;
    };
    // Groups of digits, a single letter or roman numerals, joined or ended
    // by a full stop or closed by a parenthesis: `6.1`, `4.`, `A.1`, `IV.`,
    // `1)`, or a bare group of digits (`1`, `12`): the cell's heading
    // typography, checked below, is what makes it a section number.
    let is_section_number = |t: &str| {
        let (body, marked) = match t.strip_suffix(['.', ')']) {
            Some(b) => (b, true),
            None => (t, false),
        };
        let groups: Vec<&str> = body.split('.').collect();
        let group_ok = |g: &str| {
            !g.is_empty()
                && (g.chars().all(crate::text::numerals::is_digit)
                    || (g.chars().count() == 1 && g.chars().all(char::is_alphabetic))
                    || g.chars().all(|c| "IVXLCDM".contains(c)))
        };
        let bare_digits = groups.len() == 1 && body.chars().all(crate::text::numerals::is_digit);
        (marked || groups.len() > 1 || bare_digits) && groups.iter().all(|g| group_ok(g))
    };
    if !is_section_number(number) || !title.iter().any(|t| t.chars().any(char::is_alphabetic)) {
        return false;
    }
    let mut runs = row.cells.iter().flat_map(|c| c.spans.iter()).peekable();
    if runs.peek().is_none() || row.cells.iter().any(|c| c.spans.is_empty()) {
        return false;
    }
    runs.all(|s| {
        s.text.trim().is_empty()
            || s.font_size >= body_size * 1.15
            || matches!(
                s.font_weight,
                crate::layout::FontWeight::Bold
                    | crate::layout::FontWeight::Black
                    | crate::layout::FontWeight::ExtraBold
                    | crate::layout::FontWeight::SemiBold
            ) && s.font_size > body_size
    })
}

/// The tables of a page without its heading-layout tables (see
/// [`is_heading_layout_table`]): their cells read as the heading line they are.
pub(crate) fn tables_without_heading_layouts(
    spans: &[OrderedTextSpan],
    tables: &[Table],
) -> Vec<Table> {
    let Some(body) = dominant_font_size(spans) else {
        return tables.to_vec();
    };
    tables
        .iter()
        .filter(|t| !is_heading_layout_table(t, body))
        .cloned()
        .collect()
}

/// The spans the structure tree types as headings but the page sets as body
/// text, as flags parallel to `spans`.
///
/// A producer that tags every paragraph of a section with the heading type
/// (a word-processor export is one) would otherwise have each such line
/// written as a heading of its own. The tag is evidence, not proof: ISO
/// 32000-1:2008 §14.8.4.3 types an element, and the page's typography says
/// whether the element is a heading as the reader sees it. Within a run of
/// consecutive tagged lines of one level, size and weight, the run is body
/// text when its lines are no larger and no heavier than the page's body text
/// **and** the run wraps over two or more lines or its one line reaches most
/// of the page's text measure. A short single line at body size stays a
/// heading: tagged PDFs that set headings in the body size keep their
/// hierarchy, and so does one heading element that wraps. A flagged span is
/// body text: the heading tag is not used and the font-size heuristic does not
/// promote it either.
pub(crate) fn headings_set_as_body_text(spans: &[&OrderedTextSpan]) -> Vec<bool> {
    use std::collections::HashMap;
    let mut body_text = vec![false; spans.len()];
    let heading = |s: &OrderedTextSpan| matches!(s.struct_role, Some(StructRole::Heading(_)));
    if !spans.iter().any(|s| heading(s)) {
        return body_text;
    }
    // The page's body style: the size and weight carrying most characters
    // among the lines that are not tagged headings.
    let mut by_size: HashMap<i32, usize> = HashMap::new();
    let mut by_weight: HashMap<u16, usize> = HashMap::new();
    let (mut left, mut right) = (f32::INFINITY, f32::NEG_INFINITY);
    for s in spans.iter().filter(|s| !heading(s)) {
        let n = s.span.text.chars().filter(|c| !c.is_whitespace()).count();
        if n == 0 {
            continue;
        }
        *by_size
            .entry((s.span.font_size * 2.0).round() as i32)
            .or_default() += n;
        *by_weight.entry(s.span.font_weight as u16).or_default() += n;
        left = left.min(s.span.bbox.x);
        right = right.max(s.span.bbox.x + s.span.bbox.width);
    }
    let (Some((&size2, _)), Some((&weight, _))) = (
        by_size.iter().max_by_key(|(k, n)| (**n, **k)),
        by_weight.iter().max_by_key(|(k, n)| (**n, **k)),
    ) else {
        return body_text;
    };
    let body_size = size2 as f32 / 2.0;
    let measure = right - left;
    if !measure.is_finite() || measure <= 0.0 {
        return body_text;
    }
    let body_style = |s: &OrderedTextSpan| {
        s.span.font_size.is_finite()
            && s.span.font_size > 0.0
            && s.span.font_size <= body_size * 1.05
            && (s.span.font_weight as u16) <= weight
    };
    let mut i = 0;
    while i < spans.len() {
        let Some(StructRole::Heading(level)) = spans[i].struct_role else {
            i += 1;
            continue;
        };
        // The run: consecutive spans of this level, size and weight, each
        // within a line and a half of the previous one's baseline.
        let mut j = i + 1;
        while j < spans.len() {
            let (a, b) = (&spans[j - 1].span, &spans[j].span);
            let same = matches!(spans[j].struct_role, Some(StructRole::Heading(l)) if l == level)
                && (a.font_size - b.font_size).abs() < 0.5
                && a.font_weight == b.font_weight;
            let near = (a.bbox.y - b.bbox.y).abs() <= a.font_size.max(b.font_size) * 2.2;
            if same && near {
                j += 1;
            } else {
                break;
            }
        }
        let run = &spans[i..j];
        if run.iter().all(|s| body_style(s)) {
            let mut ys: Vec<f32> = run.iter().map(|s| s.span.bbox.y).collect();
            ys.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
            let size = run[0].span.font_size;
            let lines = 1 + ys.windows(2).filter(|w| w[0] - w[1] > size * 0.5).count();
            let lo = run
                .iter()
                .map(|s| s.span.bbox.x)
                .fold(f32::INFINITY, f32::min);
            let hi = run
                .iter()
                .map(|s| s.span.bbox.x + s.span.bbox.width)
                .fold(f32::NEG_INFINITY, f32::max);
            // One heading element that wraps is one heading: the tag is the
            // document's (§14.8.4.3). Several consecutive elements of body
            // text are what shows a tag is not meant.
            let mut elements: Vec<_> = run.iter().filter_map(|s| s.block_id).collect();
            elements.sort_unstable();
            elements.dedup();
            let wraps_as_one_element = elements.len() == 1;
            if (hi - lo).is_finite()
                && ((lines >= 2 && !wraps_as_one_element) || hi - lo >= measure * 0.8)
            {
                body_text[i..j].fill(true);
            }
        }
        i = j;
    }
    body_text
}

/// The text rise, as a fraction of the run's own size, from which a run is
/// raised or lowered by its own declaration (`Ts`).
pub(crate) const DECLARED_RISE_RATIO: f32 = 0.10;

/// The most images a page sets among its text; the rest follow the text.
const MAX_PLACED_IMAGES: usize = 64;

/// A heading's text as the layout rules that decide headings (and the line
/// gates that would take them back) compare it: no emphasis marks or escapes,
/// no spaces, lower case.
pub(crate) fn heading_key(text: &str) -> String {
    let plain: String = text.chars().filter(|c| !matches!(c, '*' | '\\')).collect();
    crate::outline::normalize_outline_title(&plain)
}

/// Where each of the page's images is set among its text: for every image,
/// the reading order of the span it is written before, or `None` when it
/// follows the text.
///
/// An image goes between paragraphs only: before the first run of text, in
/// reading order, that lies entirely below the image's bottom edge and shares
/// some of its width (the next line of the image's own column), and only when
/// that run starts a line and a paragraph. An image text is laid over (a
/// watermark, a letterhead, a labelled diagram), one that covers most of the
/// page's text area (a background), or one with no such run beside or below
/// it, stays where it was: after the text. Boxes that are not finite are
/// left out.
pub(crate) fn image_plan(
    spans: &[OrderedTextSpan],
    images: Option<&[crate::pipeline::PageImage]>,
) -> Vec<Option<usize>> {
    let Some(images) = images else {
        return Vec::new();
    };
    let mut plan: Vec<Option<usize>> = vec![None; images.len()];
    let mut sorted: Vec<&OrderedTextSpan> = spans
        .iter()
        .filter(|s| !s.span.text.trim().is_empty())
        .collect();
    if sorted.is_empty() {
        return plan;
    }
    sorted.sort_by_key(|s| s.reading_order);
    let (mut l, mut b, mut r, mut t) =
        (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for s in &sorted {
        let bb = &s.span.bbox;
        l = l.min(bb.x);
        b = b.min(bb.y);
        r = r.max(bb.x + bb.width);
        t = t.max(bb.y + bb.height);
    }
    let extent_area = (r - l).max(0.0) * (t - b).max(0.0);
    for (k, image) in images.iter().enumerate().take(MAX_PLACED_IMAGES) {
        let (left, bottom, right, top) = image.bbox;
        if ![left, bottom, right, top].iter().all(|v| v.is_finite()) {
            continue;
        }
        let area = (right - left).max(0.0) * (top - bottom).max(0.0);
        if extent_area.is_finite() && extent_area > 0.0 && area >= 0.6 * extent_area {
            continue;
        }
        let over_text = sorted.iter().any(|s| {
            let bb = &s.span.bbox;
            let (cx, cy) = (bb.x + bb.width / 2.0, bb.y + bb.height / 2.0);
            cx >= left && cx <= right && cy >= bottom && cy <= top
        });
        if over_text {
            continue;
        }
        let below = |s: &&&OrderedTextSpan| {
            let rr = &s.span;
            rr.rotation_degrees.abs() < 0.5
                && rr.bbox.x < right
                && rr.bbox.x + rr.bbox.width > left
                && rr.bbox.y + rr.bbox.height <= bottom + 0.2 * rr.font_size.max(1.0)
        };
        let Some(i) = sorted.iter().position(|s| below(&s)) else {
            continue;
        };
        let this = &sorted[i].span;
        let em = this.font_size.max(1.0);
        let (starts_line, begins_paragraph) = match i.checked_sub(1).map(|p| &sorted[p].span) {
            None => (true, true),
            Some(prev) => {
                let same_baseline = (prev.bbox.y - this.bbox.y).abs() <= 0.5 * em;
                let drop = prev.bbox.y - this.bbox.y;
                (
                    !(same_baseline && prev.bbox.x <= this.bbox.x + 0.5 * em),
                    !(drop > 0.0 && drop <= 1.5 * em),
                )
            },
        };
        if starts_line && begins_paragraph {
            plan[k] = Some(sorted[i].reading_order);
        }
    }
    plan
}

/// `config` with its images planned for `spans`: each image carries the
/// reading order of the run it is written before (see [`image_plan`]). `None`
/// when the page has no images. The planning is this conversion's own; the
/// configuration it was made from is not changed.
pub(crate) fn plan_images(
    spans: &[OrderedTextSpan],
    config: &crate::pipeline::TextPipelineConfig,
) -> Option<crate::pipeline::TextPipelineConfig> {
    let images = config
        .output
        .page_images
        .as_deref()
        .filter(|i| !i.is_empty())?;
    let plan = image_plan(spans, Some(images));
    let planned: Vec<crate::pipeline::PageImage> = images
        .iter()
        .zip(plan)
        .map(|(image, anchor)| crate::pipeline::PageImage {
            anchor,
            ..image.clone()
        })
        .collect();
    let mut planned_config = config.clone();
    planned_config.output.page_images = Some(std::sync::Arc::new(planned));
    Some(planned_config)
}

/// The images of a planned configuration that no run was found to precede:
/// they follow the text.
pub(crate) fn unplaced_images(
    config: &crate::pipeline::TextPipelineConfig,
) -> Vec<&crate::pipeline::PageImage> {
    config
        .output
        .page_images
        .as_deref()
        .map(|all| all.iter().filter(|i| i.anchor.is_none()).collect())
        .unwrap_or_default()
}

/// Whether the run `at`, tagged as code, stands among prose on its line: a run
/// of the same baseline, within a line's reach, that is neither tagged code nor
/// set in a fixed-pitch face. Such a run is inline code; a line of nothing but
/// code is a block.
pub(crate) fn code_stands_in_prose(spans: &[&OrderedTextSpan], at: usize) -> bool {
    let Some(this) = spans.get(at).map(|s| &s.span) else {
        return false;
    };
    let em = this.font_size.max(1.0);
    let window = 32;
    let prose = |o: &&OrderedTextSpan| {
        !o.span.text.trim().is_empty()
            && !o.preformatted
            && !o.span.is_monospace
            && (o.span.bbox.y - this.bbox.y).abs() <= 0.5 * em.max(o.span.font_size)
    };
    spans[..at].iter().rev().take(window).any(&prose)
        || spans[at + 1..].iter().take(window).any(&prose)
}

/// Page chrome and the page's content do not share a paragraph: a header,
/// a footer or a folio (§14.8.2.2.2) does not run on into the body under or
/// over it, however close the body is set. The lines of one running element
/// (a note set over two lines) read together as the gaps between them say.
/// Within one line — runs whose boxes share any height — nothing is
/// parted: a folio beside the document's code, a running date beside its
/// label, a repeated cell beside the row's values, are read as the line
/// they are on.
pub(crate) fn chrome_meets_content(cur: &TextSpan, prev: &TextSpan) -> bool {
    // A run of white space is neither: it parts nothing.
    if cur.text.trim().is_empty() || prev.text.trim().is_empty() {
        return false;
    }
    // The file's own word that a run is a header, a footer or a folio: a
    // running line the library infers from repetition can be a line of the
    // body set the same on every page (a voucher's terms), and a sentence
    // is not cut on a guess.
    let declared = |s: &TextSpan| {
        use crate::model::{ArtifactType, PaginationSubtype};
        matches!(
            s.artifact_type,
            Some(ArtifactType::Pagination(
                PaginationSubtype::Header
                    | PaginationSubtype::Footer
                    | PaginationSubtype::PageNumber
            ))
        )
    };
    if declared(cur) == declared(prev) {
        return false;
    }
    // Two runs whose boxes share any height are on one line (the cells of
    // one row of a table sit a little off each other's baselines).
    let (a, b) = (prev.page_bbox(), cur.page_bbox());
    let (a0, a1) = (a.y.min(a.y + a.height), a.y.max(a.y + a.height));
    let (b0, b1) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
    a1 <= b0 || b1 <= a0
}

/// What a tagged document's structure says about a paragraph boundary between
/// `prev` and `cur`, when it says anything (§14.8.5.4.2, Table 343):
///
/// * `Some(true)`: they are in different blocks on either side of the edge of
///   an inline-level element placed as a block (`Placement` not `Inline`),
///   which starts a block of its own even on the same baseline;
/// * `Some(false)`: they are in the same paragraph block and one of them is
///   inline content of it (a `Span`, `Quote`, `Link` …), so a geometric gap
///   between their lines does not split the paragraph — for plain paragraph
///   content only (no heading or list role, not preformatted);
/// * `None`: the structure says nothing; the geometry decides.
pub(crate) fn tagged_paragraph_break(
    cur: &OrderedTextSpan,
    prev: &OrderedTextSpan,
) -> Option<bool> {
    let (Some(a), Some(b)) = (cur.block_id, prev.block_id) else {
        return None;
    };
    // One marked-content sequence on one baseline in a paragraph declared
    // justified (§14.8.5.4.3 TextAlign Justify) is one line: its wide gaps are
    // that paragraph's word spacing, never a column or paragraph break. Other
    // content keeps the geometry: a producer may mark a whole page as one
    // sequence, columns and all.
    if a == b
        && cur.layout.text_align == Some(crate::structure::layout_attributes::TextAlign::Justify)
        && cur.span.mcid.is_some()
        && cur.span.mcid == prev.span.mcid
        && cur.span.mcid_scope == prev.span.mcid_scope
        && (cur.span.bbox.y - prev.span.bbox.y).abs()
            <= 0.5 * cur.span.font_size.max(prev.span.font_size).max(1.0)
    {
        return Some(false);
    }
    if a != b {
        return (cur.layout.placed_block != prev.layout.placed_block).then_some(true);
    }
    let plain = |s: &OrderedTextSpan| s.struct_role.is_none() && !s.preformatted;
    // The paragraph's own text running into an inline element, or out of one,
    // is one paragraph, whatever line the element starts on; so is one marked
    // sequence of an inline element wrapping. Two different inline elements
    // that each start a line say nothing of the break between them (a
    // producer may set a whole contents page as links in one paragraph): the
    // geometry decides.
    let one_sequence = cur.span.mcid.is_some()
        && cur.span.mcid == prev.span.mcid
        && cur.span.mcid_scope == prev.span.mcid_scope;
    let continues = cur.layout.inline_element != prev.layout.inline_element
        || (cur.layout.inline_element && one_sequence);
    (continues && plain(cur) && plain(prev)).then_some(false)
}

/// The runs of `spans` (in reading order) that attach to the run before them
/// with no space: a sub- or superscript right after its host, or a host right
/// after its leading script, found by the rules the text assembly merges them
/// by, so every output reads a host and its script alike.
pub(crate) fn attached_scripts(spans: &[&OrderedTextSpan]) -> std::collections::HashSet<usize> {
    let texts: Vec<&TextSpan> = spans.iter().map(|s| &s.span).collect();
    let (after, before) = crate::document::PdfDocument::sub_superscript_pairs(&texts);
    let mut attached = std::collections::HashSet::new();
    for (host, script) in after {
        if script == host + 1 {
            attached.insert(script);
        }
    }
    for (host, script) in before {
        if host == script + 1 {
            attached.insert(host);
        }
    }
    attached
}

/// Whether `text` is written wholly in superscript or subscript characters
/// (`²`, `₂`, U+2070..U+209C): such a run is raised or lowered by its
/// characters, and a declared `BaselineShift` needs no markup on top.
pub(crate) fn written_in_script_characters(text: &str) -> bool {
    let t = text.trim();
    !t.is_empty()
        && t.chars()
            .all(|c| matches!(c, '\u{00B2}' | '\u{00B3}' | '\u{00B9}' | '\u{2070}'..='\u{209C}'))
}

/// Whether `cur` continues the `Ruby` element (ISO 32000-1:2008 Table 338)
/// that `prev` is part of: an annotation (`RT`) or its punctuation (`RP`)
/// after any part, or more of the base (`RB`) after the base. A base after an
/// annotation starts the next ruby.
pub(crate) fn continues_ruby(prev: &OrderedTextSpan, cur: &OrderedTextSpan) -> bool {
    use crate::structure::RubyPart;
    match (prev.layout.ruby, cur.layout.ruby) {
        (Some(_), Some(RubyPart::Text | RubyPart::Punct)) => true,
        (Some(RubyPart::Base), Some(RubyPart::Base)) => true,
        _ => false,
    }
}

/// A ruby part's text (`body`, already marked up) as HTML: the base as is,
/// the annotation in `<rt>`, the punctuation in `<rp>`, the first part opening
/// the `<ruby>` and the last one closing it. `None` for a run outside a ruby.
/// The whitespace at the body's edges stays outside the markup.
pub(crate) fn ruby_markup(spans: &[&OrderedTextSpan], idx: usize, body: &str) -> Option<String> {
    use crate::structure::RubyPart;
    let span = spans.get(idx)?;
    let part = span.layout.ruby?;
    let inner = body.trim();
    let opens = idx == 0 || !continues_ruby(spans[idx - 1], span);
    let closes = spans
        .get(idx + 1)
        .is_none_or(|next| !continues_ruby(span, next));
    if inner.is_empty() {
        // A blank part still opens or closes the ruby it starts or ends.
        return match (opens, closes) {
            (true, false) => Some(format!("{body}<ruby>")),
            (false, true) => Some(format!("</ruby>{body}")),
            _ => None,
        };
    }
    let lead = &body[..body.len() - body.trim_start().len()];
    let trail = &body[body.trim_end().len()..];
    let mut out = String::from(lead);
    if opens {
        out.push_str("<ruby>");
    }
    match part {
        RubyPart::Base => out.push_str(inner),
        RubyPart::Text => out.push_str(&format!("<rt>{inner}</rt>")),
        RubyPart::Punct => out.push_str(&format!("<rp>{inner}</rp>")),
    }
    if closes {
        out.push_str("</ruby>");
    }
    out.push_str(trail);
    Some(out)
}

/// Whether a run is a ruby annotation or its punctuation, set off the line
/// of its base: the run after it continues the base's line, so the base, not
/// it, is the previous run for spacing and line breaks.
pub(crate) fn is_ruby_annotation(span: &OrderedTextSpan) -> bool {
    matches!(
        span.layout.ruby,
        Some(crate::structure::RubyPart::Text | crate::structure::RubyPart::Punct)
    )
}

/// Which runs are raised or lowered against the text they sit in: `1` for a
/// superscript, `-1` for a subscript, `0` for neither, parallel to `spans`.
///
/// A run is a script only BESIDE the run it rides on: it starts at or after
/// that run's right edge (a tenth of an em of overlap allowed) and within an
/// em of it; it is set at four fifths of the base's size or less; it is no
/// wider than a word-mark beside its base (one and a half times the wider of
/// the base and its own size), so a whole line of text beside or under larger
/// text is never one; and its baseline is off the base's by a tenth of the
/// base's size or more, up to six tenths. A run on its own baseline in a
/// smaller size (a unit, a small cap) is neither. A run that declares its own
/// rise (`Ts`, ISO 32000-1 §9.3.7) is a script by that declaration, whatever
/// baseline the extraction gave it: a superscript set against its base is
/// put on the base's baseline before the converters see it. Rotated and
/// vertical runs are left alone: their boxes' lines are not page lines.
pub(crate) fn script_levels(spans: &[&OrderedTextSpan]) -> Vec<i8> {
    let mut levels = vec![0i8; spans.len()];
    for i in 0..spans.len() {
        // §14.8.5.4.3, Table 344: a tagged run's BaselineShift says it is raised
        // or lowered, whatever the geometry shows.
        let declared = spans[i].layout.baseline_shift;
        if declared != 0.0
            && !written_in_script_characters(&spans[i].span.text)
            && spans[i].span.text.trim().chars().next().is_some()
        {
            levels[i] = if declared > 0.0 { 1 } else { -1 };
        }
    }
    for i in 1..spans.len() {
        if levels[i] != 0 {
            continue;
        }
        let s = &spans[i].span;
        let b = &spans[i - 1].span;
        if s.text.trim().is_empty()
            || s.rotation_degrees.abs() > 0.5
            || b.rotation_degrees.abs() > 0.5
            || s.wmode != 0
            || !s.font_size.is_finite()
            || s.font_size <= 0.0
            || !b.text.chars().any(|c| c.is_alphanumeric())
            || !b.font_size.is_finite()
            || s.font_size > b.font_size * 0.8
        {
            continue;
        }
        let em = b.font_size.max(1.0);
        let gap = s.bbox.x - (b.bbox.x + b.bbox.width);
        if gap < -0.1 * em || gap > em {
            continue;
        }
        if s.bbox.width > 1.5 * b.bbox.width.max(s.font_size) {
            continue;
        }
        let rise = (s.bbox.y - b.bbox.y) / em;
        let declared = if s.text_rise.is_finite() {
            s.text_rise
        } else {
            0.0
        };
        if (0.1..=0.6).contains(&rise) || declared >= DECLARED_RISE_RATIO {
            levels[i] = 1;
        } else if (-0.6..=-0.1).contains(&rise) || declared <= -DECLARED_RISE_RATIO {
            levels[i] = -1;
        }
    }
    levels
}

/// The longest outline title, in characters, a run of page text is matched
/// against, and the most runs one title may be spread over.
const OUTLINE_TITLE_MAX_CHARS: usize = 512;
const OUTLINE_TITLE_MAX_RUNS: usize = 32;

/// The heading level the document's own outline gives each of `spans`, as
/// flags parallel to it.
///
/// An outline entry (ISO 32000-1:2008 §12.3.3) names a title and a place on a
/// page; the title is the text of ONE heading there, and the entry's depth is
/// its level. A run of consecutive spans (in reading order) whose text, read
/// without spaces and without case, is exactly an entry's title is a
/// candidate when it is a whole line (text before or after it on its own
/// baseline, within three ems, is the rest of a sentence or a contents entry),
/// is set apart from the body (larger than the page's median run, in a
/// heading weight or small capitals, or opening with a section number),
/// is no artifact, lies in no table (`skip`) and not in the page's top or
/// bottom margin, where running heads and feet stand. Of an entry's
/// candidates the one nearest the top of the view its destination shows is
/// the heading, or the highest where it shows none. A page whose runs carry
/// structure roles is tagged: its tags are authoritative and the outline is
/// not used. Repeated titles name one candidate each, the first entry's.
///
/// The match is bounded: a title longer than [`OUTLINE_TITLE_MAX_CHARS`]
/// characters is not matched, and a title is looked for over at most
/// [`OUTLINE_TITLE_MAX_RUNS`] spans from each start, which also ends as soon as
/// the text is no prefix of any title, so a hostile page cannot make the match
/// quadratic.
pub(crate) fn outline_heading_levels(
    spans: &[&OrderedTextSpan],
    titles: Option<&[(String, u8, f32)]>,
    page_extent: Option<(f32, f32)>,
    skip: &[bool],
) -> Vec<Option<u8>> {
    use std::collections::{HashMap, HashSet};
    let mut levels = vec![None; spans.len()];
    let Some(titles) = titles.filter(|t| !t.is_empty()) else {
        return levels;
    };
    // A page with structure (roles, or paragraphs of the structure tree) is
    // tagged: its tags are authoritative.
    if spans
        .iter()
        .any(|s| s.struct_role.is_some() || s.block_id.is_some())
    {
        return levels;
    }
    let mut exact: HashMap<&str, usize> = HashMap::new();
    let mut prefixes: HashSet<&str> = HashSet::new();
    prefixes.insert("");
    for (n, (title, _, _)) in titles.iter().enumerate() {
        if title.is_empty() || title.chars().count() > OUTLINE_TITLE_MAX_CHARS {
            continue;
        }
        if exact.contains_key(title.as_str()) {
            continue;
        }
        exact.insert(title.as_str(), n);
        for (at, c) in title.char_indices() {
            prefixes.insert(&title[..at + c.len_utf8()]);
        }
    }
    if exact.is_empty() {
        return levels;
    }
    let normalized: Vec<String> = spans
        .iter()
        .map(|s| crate::outline::normalize_outline_title(&s.span.text))
        .collect();
    // Whether the run `a` and the run `b` follow one another on one baseline.
    let abuts = |a: &OrderedTextSpan, b: &OrderedTextSpan| {
        let (a, b) = (&a.span, &b.span);
        let em = a.font_size.max(b.font_size).max(1.0);
        let (a_right, b_right) = (a.bbox.x + a.bbox.width, b.bbox.x + b.bbox.width);
        let gap = (b.bbox.x - a_right).max(a.bbox.x - b_right);
        (a.bbox.y - b.bbox.y).abs() <= 0.5 * em && gap <= 3.0 * em
    };
    // The page's body size: the size most of its characters are set in (the
    // median over characters).
    let body_size = {
        let mut sized: Vec<(f32, usize)> = spans
            .iter()
            .map(|s| (s.span.font_size, s.span.text.trim().chars().count()))
            .filter(|&(_, n)| n > 0)
            .collect();
        sized.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = sized.iter().map(|&(_, n)| n).sum::<usize>() / 2;
        let mut seen = 0;
        sized
            .iter()
            .find(|&&(_, n)| {
                seen += n;
                seen > half
            })
            .map_or(0.0, |&(size, _)| size)
    };
    let margin = page_extent
        .filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && hi > lo)
        .map(|(lo, hi)| (lo + 0.06 * (hi - lo), hi - 0.06 * (hi - lo)));
    // Candidates by title: (first span, last span, baseline).
    let mut found: std::collections::BTreeMap<usize, Vec<(usize, usize, f32)>> =
        std::collections::BTreeMap::new();
    let mut i = 0;
    while i < spans.len() {
        if normalized[i].is_empty() {
            i += 1;
            continue;
        }
        let mut acc = String::new();
        let mut best: Option<(usize, usize)> = None;
        for j in i..spans.len().min(i + OUTLINE_TITLE_MAX_RUNS) {
            acc.push_str(&normalized[j]);
            if !prefixes.contains(acc.as_str()) {
                break;
            }
            if let Some(&n) = exact.get(acc.as_str()) {
                best = Some((j, n));
            }
        }
        if let Some((j, n)) = best {
            // Blank runs at the edges do not make a neighbour.
            let before = (0..i)
                .rev()
                .take(OUTLINE_TITLE_MAX_RUNS * 2)
                .find(|&k| !normalized[k].is_empty());
            let after = (j + 1..spans.len())
                .take(OUTLINE_TITLE_MAX_RUNS * 2)
                .find(|&k| !normalized[k].is_empty());
            let alone = before.is_none_or(|k| !abuts(spans[k], spans[i]))
                && after.is_none_or(|k| !abuts(spans[j], spans[k]));
            let y = spans[i].span.bbox.y;
            let in_margin = margin.is_some_and(|(low, high)| y <= low || y >= high);
            let usable = (i..=j).all(|k| {
                !skip.get(k).copied().unwrap_or(false) && spans[k].span.artifact_type.is_none()
            });
            // Set apart from the body: larger than the page's median run, in a
            // heading weight, or opening with a section number. Some writers
            // put every paragraph in the outline; a paragraph set as body
            // text is no heading for being named there.
            let title: String = (i..=j).map(|k| spans[k].span.text.as_str()).collect();
            let set_apart = (i..=j).any(|k| {
                let s = &spans[k].span;
                s.font_size >= 1.05 * body_size
                    || is_heading_weight(s.font_weight)
                    || s.caps == crate::layout::FontCaps::SmallCap
            }) || markdown::MarkdownOutputConverter::numbered_heading_level(&title)
                .is_some()
                || opens_with_a_section_number(&title);
            if alone && usable && !in_margin && set_apart {
                found.entry(n).or_default().push((i, j, y));
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    for (n, candidates) in found {
        let top = titles[n].2;
        let chosen = if top.is_finite() {
            candidates
                .iter()
                .min_by(|a, b| (a.2 - top).abs().total_cmp(&(b.2 - top).abs()))
        } else {
            candidates.iter().max_by(|a, b| a.2.total_cmp(&b.2))
        };
        if let Some(&(first, last, _)) = chosen {
            levels[first..=last].fill(Some(titles[n].1));
        }
    }
    levels
}

/// Whether `title` opens with a section number of numerals (`1.`, `2.4`,
/// `3.1.2`) followed by its words.
fn opens_with_a_section_number(title: &str) -> bool {
    let t = title.trim_start();
    let Some((number, rest)) = t.split_once(char::is_whitespace) else {
        return false;
    };
    number.chars().any(|c| c.is_ascii_digit())
        && number.chars().all(|c| c.is_ascii_digit() || c == '.')
        && !number.starts_with('.')
        && rest.trim_start().starts_with(char::is_alphabetic)
}

/// Whether a heading line of the output reads as one of the page's outline
/// titles: the document names it a heading, so a check that the line reads as
/// body text does not demote it.
pub(crate) fn is_outline_title(text: &str, titles: Option<&[(String, u8, f32)]>) -> bool {
    let Some(titles) = titles.filter(|t| !t.is_empty()) else {
        return false;
    };
    let key = heading_key(text);
    !key.is_empty() && titles.iter().any(|(t, _, _)| *t == key)
}

/// Whether `t` is a bracketed key, `[AB09]` or `[ABC+09a]`: a bracketed token
/// with no space inside and a letter or figure in it, in any script. Its width
/// is the caller's to bound, by the line it stands on.
pub(crate) fn is_bracketed_key(t: &str) -> bool {
    t.strip_prefix('[')
        .and_then(|k| k.strip_suffix(']'))
        .is_some_and(|k| {
            k.chars().any(char::is_alphanumeric) && !k.chars().any(char::is_whitespace)
        })
}

/// Does `span` open an entry of a labelled list: it is a bracketed label alone
/// (`[AB09]`, no space inside) and the next run in reading order stands on its
/// baseline a gap off, as the entry beside a label column does? A citation
/// that opens a wrapped line is set in the text's own run, with no gap after
/// it. A layout heuristic: the specification has no reference lists.
pub(crate) fn opens_a_labelled_entry(
    span: &crate::layout::TextSpan,
    next: Option<&crate::layout::TextSpan>,
) -> bool {
    let label = span.text.trim();
    let bracketed = label
        .strip_prefix('[')
        .and_then(|l| l.strip_suffix(']'))
        .is_some_and(|inner| !inner.is_empty() && !inner.chars().any(char::is_whitespace));
    bracketed
        && next.is_some_and(|n| {
            (n.bbox.y - span.bbox.y).abs() < span.font_size * 0.5
                && n.bbox.x - (span.bbox.x + span.bbox.width) >= span.font_size * 0.5
        })
}

/// The leftmost and rightmost edges the runs of each reading-order group
/// reach: the margins of the group's lines.
pub(crate) fn group_extents(
    spans: &[&OrderedTextSpan],
) -> std::collections::HashMap<usize, (f32, f32)> {
    let mut edges = std::collections::HashMap::new();
    for s in spans {
        if crate::utils::is_blank(&s.span.text) {
            continue;
        }
        if let Some(g) = s.group_id {
            let (left, right) = (s.span.bbox.x, s.span.bbox.x + s.span.bbox.width);
            let e = edges.entry(g).or_insert((f32::MAX, f32::MIN));
            e.0 = e.0.min(left);
            e.1 = e.1.max(right);
        }
    }
    edges
}

/// How many lines above a line, at most, an earlier line of its measure is
/// looked for, and how many runs back in reading order.
const MEASURE_LOOKBACK_LINES: f32 = 10.0;
const MEASURE_LOOKBACK_RUNS: usize = 400;

/// Whether a line of `earlier` (runs in reading order, most recent last),
/// within `MEASURE_LOOKBACK_LINES` above the baseline `y`, starts and ends
/// within an em (`fs`) of the measure `(start, end)`. A line's start is
/// taken after a bracketed key that opens it.
fn an_earlier_line_spans(
    earlier: &[&OrderedTextSpan],
    y: f32,
    measure: (f32, f32),
    fs: f32,
) -> bool {
    let (start, end) = measure;
    // The runs on each baseline: their left and right ends.
    let mut lines: Vec<(f32, f32, f32)> = Vec::new();
    for s in earlier.iter().rev().take(MEASURE_LOOKBACK_RUNS) {
        let b = &s.span.bbox;
        let above = b.y - y;
        if crate::utils::is_blank(&s.span.text)
            || is_bracketed_key(s.span.text.trim())
            || !(0.5 * fs..=MEASURE_LOOKBACK_LINES * fs).contains(&above)
        {
            continue;
        }
        match lines.iter_mut().find(|l| (l.0 - b.y).abs() < 0.5 * fs) {
            Some(l) => {
                l.1 = l.1.min(b.x);
                l.2 = l.2.max(b.x + b.width);
            },
            None => lines.push((b.y, b.x, b.x + b.width)),
        }
    }
    lines
        .iter()
        .any(|&(_, l, r)| (l - start).abs() <= fs && (r - end).abs() <= fs)
}

/// The shortest line, in its own ems, that carries the next line across a
/// group change: a column's measure of running text, longer than a label
/// stacked in a cell of a diagram or a table.
const WRAP_MIN_LINE_EMS: f32 = 15.0;

/// How much of its group's measure a line spans to be a full line of it.
const FULL_LINE_OF_MEASURE: f32 = 0.75;

/// The most a wrapped line stands below the line it wraps, in that line's
/// font size: a leading of 1.6 is looser than body text is set, and a blank
/// line between two lines is twice their leading.
const WRAP_MAX_LEADING: f32 = 1.6;

/// Does `next` begin a line that wraps the line before it: that line, the
/// runs at the end of `before` on one baseline, reaches within an em of its
/// group's right margin (`extents`) and ends where an earlier line ends, is a
/// line of text (`WRAP_MIN_LINE_EMS`) across most of the group's measure with
/// no column gap in it,
/// `next` stands a line's leading below it, and starts within half an em
/// of where that line's text starts, after its label when it opens a labelled
/// entry? A full line and a line under its text's start are one paragraph's
/// lines; a paragraph's last line stops short, and the next paragraph's first
/// line is indented or set apart.
pub(crate) fn wraps_a_full_line(
    before: &[&OrderedTextSpan],
    next: &OrderedTextSpan,
    extents: &std::collections::HashMap<usize, (f32, f32)>,
) -> bool {
    let Some(last) = before.last() else {
        return false;
    };
    let fs = last.span.font_size.max(1.0);
    let line_len = before
        .iter()
        .rev()
        .take_while(|s| (s.span.bbox.y - last.span.bbox.y).abs() < 0.5 * fs)
        .count();
    let mut runs: Vec<&TextSpan> = before[before.len() - line_len..]
        .iter()
        .map(|s| &s.span)
        .filter(|s| !crate::utils::is_blank(&s.text))
        .collect();
    runs.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
    let start = match runs.as_slice() {
        [label, text, ..] if opens_a_labelled_entry(label, Some(text)) => text.bbox.x,
        [first, ..] => first.bbox.x,
        [] => return false,
    };
    let end = runs
        .iter()
        .map(|s| s.bbox.x + s.bbox.width)
        .fold(f32::NEG_INFINITY, f32::max);
    // Right-to-left lines fill to the left margin; this measure is for
    // lines set left to right, and leaves the others as they were.
    if runs.iter().any(|s| crate::text::bidi::looks_rtl(&s.text)) {
        return false;
    }
    let Some((left_margin, margin)) = last.group_id.and_then(|g| extents.get(&g).copied()) else {
        return false;
    };
    // The margin is a margin when an earlier line of the same measure, a
    // few lines above, starts and ends where this one does: a group of one
    // line reaches its own end, a running head ends at the margin from
    // elsewhere, and a full line is as long as the lines of its measure.
    let other_line_reaches = an_earlier_line_spans(
        &before[..before.len() - line_len],
        last.span.bbox.y,
        (start, end),
        fs,
    );
    // And it is a line of text set across the group's measure, its runs one
    // after another a word space apart at most: not a table's row, whose
    // cells stand a column gap apart, nor a short line of a list in a
    // narrow column beside wider text.
    let of_text = end - start >= WRAP_MIN_LINE_EMS * fs
        && end - start >= FULL_LINE_OF_MEASURE * (margin - left_margin);
    let text_start = runs
        .iter()
        .position(|s| s.bbox.x >= start - 0.5)
        .unwrap_or(0);
    let unbroken = runs[text_start..]
        .windows(2)
        .all(|w| w[1].bbox.x - (w[0].bbox.x + w[0].bbox.width) <= fs);
    // At one line's leading below it: a blank line between, as between the
    // entries of a list, stands them apart.
    let drop = last.span.bbox.y - next.span.bbox.y;
    let next_line =
        drop > 0.0 && drop <= WRAP_MAX_LEADING * fs && !crate::utils::is_blank(&next.span.text);
    end >= margin - fs
        && of_text
        && unbroken
        && next_line
        && other_line_reaches
        && (next.span.bbox.x - start).abs() <= 0.5 * fs
}

/// How far back from the end of a line its leader and its number are looked for.
const MAX_ENTRY_END_BYTES: usize = 4_096;

/// Does a line of text end in a leader run, with or without the number a
/// contents entry ends in? Such a line is a whole entry: the line after it
/// opens another. A run of three glyphs counts only beside an entry number;
/// bare, three dots are a prose ellipsis. A layout heuristic: the
/// specification has no contents pages.
pub(crate) fn ends_with_a_leader(line: &str) -> bool {
    let whole = line.trim_end();
    // A paragraph is asked at each of its lines: no more of it is read than an entry's end
    // takes, so that a long one costs as much at each as a short one.
    let mut from = whole.len().saturating_sub(MAX_ENTRY_END_BYTES);
    while !whole.is_char_boundary(from) {
        from += 1;
    }
    let t = &whole[from..];
    // A page number set directly against the leader (`Chapter 1 ......1`): the
    // digits are the entry's number, and the run before them must be a leader
    // run of five or more, since a short one beside a number is an ellipsis.
    let attached = t.trim_end_matches(|c: char| c.is_ascii_digit());
    if attached.len() != t.len()
        && attached
            .chars()
            .rev()
            .take_while(|c| toc_detector::is_leader_glyph(*c) || c.is_whitespace())
            .filter(|c| toc_detector::is_leader_glyph(*c))
            .take(toc_detector::LEADER_GLYPHS)
            .count()
            == toc_detector::LEADER_GLYPHS
    {
        return true;
    }
    // The entry's own number, set off by a space: digits or a roman numeral.
    let without_number = match t.rsplit_once(char::is_whitespace) {
        Some((head, tail))
            if !tail.is_empty()
                && (tail.chars().all(|c| c.is_numeric()) || is_roman_numeral(tail)) =>
        {
            head.trim_end()
        },
        _ => t,
    };
    let leaders = without_number
        .chars()
        .rev()
        .take_while(|c| toc_detector::is_leader_glyph(*c) || c.is_whitespace())
        .filter(|c| toc_detector::is_leader_glyph(*c))
        .take(toc_detector::LEADER_GLYPHS)
        .count();
    // A short run is an ellipsis unless an entry number follows it.
    leaders >= toc_detector::LEADER_GLYPHS || (leaders >= 3 && without_number.len() != t.len())
}

/// Whether `word` is a well-formed roman numeral, all lower or all upper
/// case: a word that merely uses roman letters (`mild`) is not a number.
fn is_roman_numeral(word: &str) -> bool {
    let upper = word.to_ascii_uppercase();
    if word != upper && word != word.to_ascii_lowercase() {
        return false;
    }
    let digits: Vec<u32> = upper
        .chars()
        .map(|c| match c {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            'C' => 100,
            'D' => 500,
            'M' => 1000,
            _ => 0,
        })
        .collect();
    if digits.is_empty() || digits.contains(&0) {
        return false;
    }
    // Value by the subtractive rule, then written back: only a well-formed
    // numeral reproduces itself.
    let mut value = 0i64;
    for (i, d) in digits.iter().enumerate() {
        let d = i64::from(*d);
        if digits.get(i + 1).is_some_and(|n| i64::from(*n) > d) {
            value -= d;
        } else {
            value += d;
        }
    }
    let mut left = u32::try_from(value).unwrap_or(0);
    let mut written = String::new();
    for (n, glyph) in [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ] {
        while left >= n {
            written.push_str(glyph);
            left -= n;
        }
    }
    written == upper
}

/// Whether `text` is a lone bullet glyph (the whole span is the marker).
/// A run of spans that the structure tree sets apart as one block-level
/// container (a block quotation, a caption, a table of contents), converted on
/// its own so that the container's boundaries are the structure's, not the
/// flow heuristics'.
pub(crate) struct ContainerSegment {
    /// The container the run sits in; None for running text between them.
    pub container: Option<StructContainer>,
    /// The run's spans, with the container cleared so a converter does not
    /// split them again.
    pub spans: Vec<OrderedTextSpan>,
    /// The tables whose first span is in this run.
    pub tables: Vec<Table>,
}

/// The container each of `sorted` belongs to, after bringing a leader run into
/// the container it fills, and the order each joined leader takes.
///
/// Leader dots between an entry and its page number are usually untagged (an
/// artifact of the producer), so the structure puts the tagged title and number
/// in the contents container and the dots outside it, read after all of them.
/// A leader run that stands on one line between two spans of one container
/// belongs to that container, and is moved to follow its left neighbour (and
/// the leaders already placed there, left to right) so the entry reads title,
/// leader, number.
fn join_leaders_to_their_container(
    sorted: &mut Vec<&OrderedTextSpan>,
) -> (
    Vec<Option<(StructContainer, u32)>>,
    std::collections::HashMap<*const OrderedTextSpan, usize>,
) {
    use crate::pipeline::converters::toc_detector::is_leader_run;
    let same_line = |a: &crate::layout::TextSpan, b: &crate::layout::TextSpan| {
        (a.bbox.y - b.bbox.y).abs() <= 0.5 * a.font_size.max(b.font_size)
    };
    let mut keys: Vec<Option<(StructContainer, u32)>> =
        sorted.iter().map(|s| s.container).collect();
    let leaders: Vec<usize> = (0..sorted.len())
        .filter(|&i| keys[i].is_none() && is_leader_run(&sorted[i].span.text))
        .collect();
    // (leader index, index of its left neighbour, its container)
    let mut moves: Vec<(usize, usize, Option<(StructContainer, u32)>)> = Vec::new();
    for &i in &leaders {
        let leader = &sorted[i].span;
        let neighbour = |left: bool| {
            sorted
                .iter()
                .enumerate()
                .filter(|(k, s)| keys[*k].is_some() && same_line(&s.span, leader))
                .filter(|(_, s)| {
                    if left {
                        s.span.bbox.x + s.span.bbox.width <= leader.bbox.x + 1.0
                    } else {
                        s.span.bbox.x + 1.0 >= leader.bbox.x + leader.bbox.width
                    }
                })
                .max_by(|a, b| {
                    let (xa, xb) = (a.1.span.bbox.x, b.1.span.bbox.x);
                    if left {
                        xa.total_cmp(&xb)
                    } else {
                        xb.total_cmp(&xa)
                    }
                })
                .map(|(k, _)| k)
        };
        if let (Some(l), Some(r)) = (neighbour(true), neighbour(false)) {
            if keys[l] == keys[r] {
                moves.push((i, l, keys[l]));
            }
        }
    }
    // Leaders sharing a left neighbour go in left to right.
    moves.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then(sorted[a.0].span.bbox.x.total_cmp(&sorted[b.0].span.bbox.x))
    });
    let mut overrides = std::collections::HashMap::new();
    for (i, l, key) in &moves {
        keys[*i] = *key;
        overrides.insert(sorted[*i] as *const OrderedTextSpan, sorted[*l].reading_order);
    }
    let mut order: Vec<usize> = (0..sorted.len()).collect();
    // The last leader placed after each left neighbour.
    let mut last_after: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for (i, l, _) in moves {
        order.retain(|&k| k != i);
        let anchor = last_after.get(&l).copied().unwrap_or(l);
        let at = order
            .iter()
            .position(|&k| k == anchor)
            .map_or(order.len(), |p| p + 1);
        order.insert(at, i);
        last_after.insert(l, i);
    }
    let reordered: Vec<&OrderedTextSpan> = order.iter().map(|&k| sorted[k]).collect();
    let keys: Vec<_> = order.iter().map(|&k| keys[k]).collect();
    *sorted = reordered;
    (keys, overrides)
}

/// Split `spans` into runs at the boundaries of the containers the structure
/// tree declares (ISO 32000-1:2008 §14.8.4.2, Table 333: `BlockQuote`,
/// `Caption`, `TOC`). Returns None, leaving the converters' own path
/// untouched, when no span sits in a container.
///
/// A table is rendered by the run holding its first span; its other spans are
/// dropped from the runs after that one, since the table already carries them.
pub(crate) fn split_container_segments(
    spans: &[OrderedTextSpan],
    tables: &[Table],
) -> Option<Vec<ContainerSegment>> {
    if !spans.iter().any(|s| s.container.is_some()) {
        return None;
    }
    let mut sorted: Vec<&OrderedTextSpan> = spans.iter().collect();
    sorted.sort_by_key(|s| s.reading_order);
    let (keys, joined_orders) = join_leaders_to_their_container(&mut sorted);

    // Group consecutive spans by container identity.
    let mut runs: Vec<(Option<(StructContainer, u32)>, Vec<&OrderedTextSpan>)> = Vec::new();
    for (span, key) in sorted.into_iter().zip(keys) {
        match runs.last_mut() {
            Some((k, members)) if *k == key => members.push(span),
            _ => runs.push((key, vec![span])),
        }
    }

    // The run that owns each table: the first one with a span in it.
    let ownership = TableOwnership::new(tables);
    let mut owner: Vec<Option<usize>> = vec![None; tables.len()];
    for (i, (_, members)) in runs.iter().enumerate() {
        for span in members {
            if let Some(t) = ownership.owner(span) {
                owner[t].get_or_insert(i);
            }
        }
    }

    // A table no span claims is still a table of the page: the converters
    // render such a table after the text, so it goes to the last run.
    let last = runs.len() - 1;
    for o in owner.iter_mut() {
        o.get_or_insert(last);
    }

    Some(
        runs.into_iter()
            .enumerate()
            .map(|(i, (key, members))| {
                let spans = members
                    .into_iter()
                    .filter(|span| ownership.owner(span).is_none_or(|t| owner[t] == Some(i)))
                    .map(|span| {
                        let mut joined = span.clone();
                        joined.container = None;
                        // A leader joined to its container takes the order of the
                        // span it follows; every other order stays the page's, which
                        // images and the other anchors are counted in.
                        if let Some(order) = joined_orders.get(&(span as *const OrderedTextSpan)) {
                            joined.reading_order = *order;
                        }
                        joined
                    })
                    .collect();
                let tables = tables
                    .iter()
                    .enumerate()
                    .filter(|(t, _)| owner[*t] == Some(i))
                    .map(|(_, table)| table.clone())
                    .collect();
                ContainerSegment {
                    container: key.map(|(c, _)| c),
                    spans,
                    tables,
                }
            })
            .collect(),
    )
}

pub(crate) fn is_bullet_span(text: &str) -> bool {
    let t = text.trim();
    let mut chars = t.chars();
    matches!((chars.next(), chars.next()), (Some(c), None) if BULLET_CHARS.contains(&c))
}

/// Whether `text` begins with a bullet glyph (inline bullet + body).
pub(crate) fn starts_with_bullet(text: &str) -> bool {
    text.trim_start()
        .chars()
        .next()
        .is_some_and(|c| BULLET_CHARS.contains(&c))
}

/// Whether `text` begins with any glyph that is a bullet in some font: a
/// universal bullet or a dingbat one. Used only once the span's font has
/// established the glyph as a bullet (see [`span_starts_with_bullet`]).
pub(crate) fn starts_with_bullet_glyph(text: &str) -> bool {
    let t = text.trim_start();
    !opens_with_a_glyph_run(t)
        && t.chars()
            .next()
            .is_some_and(|c| BULLET_CHARS.contains(&c) || DINGBAT_BULLETS.contains(&c))
}

/// Whether `text` opens with three or more bullet-shaped glyphs in a row: a
/// rating, a divider or a decoration, not a list marker.
fn opens_with_a_glyph_run(text: &str) -> bool {
    text.chars()
        .take_while(|c| BULLET_CHARS.contains(c) || DINGBAT_BULLETS.contains(c))
        .count()
        >= 3
}

/// Whether `font_name` names a dingbat font (Wingdings, Webdings,
/// ZapfDingbats), whose private-use codes are pictographs, not letters.
pub(crate) fn is_dingbat_font(font_name: &str) -> bool {
    let name = font_name.to_ascii_lowercase();
    name.contains("wingding") || name.contains("webding") || name.contains("dingbat")
}

/// The first character of `span` if it is a bullet in that span's font.
fn leading_bullet(span: &TextSpan) -> Option<char> {
    let text = span.text.trim_start();
    let c = text.chars().next()?;
    if opens_with_a_glyph_run(text) {
        return None;
    }
    (BULLET_CHARS.contains(&c)
        || (DINGBAT_BULLETS.contains(&c) && is_dingbat_font(&span.font_name)))
    .then_some(c)
}

/// Whether `span` is a lone bullet glyph, judged in its own font.
pub(crate) fn span_is_bullet(span: &TextSpan) -> bool {
    leading_bullet(span).is_some() && span.text.trim().chars().count() == 1
}

/// Whether `span` begins with a bullet glyph, judged in its own font.
pub(crate) fn span_starts_with_bullet(span: &TextSpan) -> bool {
    leading_bullet(span).is_some()
}

/// An ordered-list marker written in another script, or in another form:
///
/// * up to three digits of any script (`١.`, `۱۰)`, `๒.`, `２．`), or a CJK
///   numeral up to ninety-nine (`二、`, `十二、`), or one lowercase letter of a
///   cased script or a Hebrew letter, as a Latin letter is used (`б)`, `β.`,
///   `א.`) — a capital is a variable or an initial as often (`Ω.`);
/// * in brackets (`（二）`, `(б)`), or followed by `.`, `)`, or the CJK
///   enumeration comma `、` and the full-width `．` `）`;
/// * then a space, or nothing after a CJK mark, as those scripts set it;
/// * or a circled or bracketed number on its own (`①`, `⑴`, `⒈`).
fn non_ascii_ordered_marker(t: &str) -> Option<u32> {
    use crate::text::numerals::{cjk_numeral_value, digit_value};
    let chars: Vec<char> = t.chars().collect();
    let first = *chars.first()?;
    // Enclosed numbers: circled ①–⑳, parenthesized ⑴–⒇, with a full stop ⒈–⒛.
    let enclosed = match first as u32 {
        cp @ 0x2460..=0x2473 => Some(cp - 0x2460 + 1),
        cp @ 0x2474..=0x2487 => Some(cp - 0x2474 + 1),
        cp @ 0x2488..=0x249B => Some(cp - 0x2488 + 1),
        _ => None,
    };
    if let Some(n) = enclosed {
        return chars
            .get(1)
            .is_some_and(|c| c.is_whitespace() || c.is_alphabetic())
            .then_some(n);
    }
    let bracketed = matches!(first, '(' | '\u{FF08}');
    let start = usize::from(bracketed);
    // The label: digits, CJK numerals, or one letter.
    let mut end = start;
    while end < chars.len() && end - start < 3 && digit_value(chars[end]).is_some() {
        end += 1;
    }
    let (n, cjk) = if end > start {
        let n = chars[start..end]
            .iter()
            .fold(0, |v, &c| v * 10 + digit_value(c).unwrap_or(0));
        (n, (0xFF10..=0xFF19).contains(&(chars[start] as u32)))
    } else {
        while end < chars.len() && end - start < 3 && "〇一二三四五六七八九十".contains(chars[end])
        {
            end += 1;
        }
        if end > start {
            (cjk_numeral_value(&chars[start..end].iter().collect::<String>())?, true)
        } else {
            let c = *chars.get(start)?;
            let letter = c.is_lowercase() || ('\u{05D0}'..='\u{05EA}').contains(&c);
            if !letter {
                return None;
            }
            end = start + 1;
            (1, false)
        }
    };
    let closer = *chars.get(end)?;
    let closes = if bracketed {
        matches!(closer, ')' | '\u{FF09}')
    } else {
        matches!(closer, '.' | ')' | '\u{3001}' | '\u{FF0E}' | '\u{FF09}')
    };
    if !closes {
        return None;
    }
    let east_asian = cjk || closer as u32 >= 0x3000;
    match chars.get(end + 1) {
        Some(c) if c.is_whitespace() => Some(n),
        Some(c) if east_asian && c.is_alphabetic() => Some(n),
        _ => None,
    }
}

/// The length in bytes of the numeric ordered-list marker that opens `text`
/// (`1. `, `二、`, `（二）`, `๒. `, `②`), with the space after it; `None` for a
/// letter or roman marker (`a)`, `б)`, `iv.`), which an `<ol>` would redraw
/// as a number, or for no marker.
pub(crate) fn numeric_marker_len(text: &str) -> Option<usize> {
    let lead = text.len() - text.trim_start().len();
    let t = text.trim_start();
    is_ordered_list_marker(t)?;
    // An Arabic number drawn right to left reads `.١٠` as drawn: the full stop,
    // then the digits (see `is_ordered_list_marker`).
    if t.starts_with(['.', ')']) {
        let digits = t[1..]
            .chars()
            .take_while(|&c| matches!(c, '\u{0660}'..='\u{0669}' | '\u{06F0}'..='\u{06F9}'))
            .map(char::len_utf8)
            .sum::<usize>();
        let end = 1 + digits;
        return Some(lead + end + (t.len() - end - t[end..].trim_start().len()));
    }
    let mut chars = t.char_indices().peekable();
    let (_, first) = *chars.peek()?;
    if (0x2460..=0x249B).contains(&(first as u32)) {
        let end = first.len_utf8();
        return Some(lead + end + (t.len() - end - t[end..].trim_start().len()));
    }
    if matches!(first, '(' | '\u{FF08}') {
        chars.next();
    }
    let (_, label) = *chars.peek()?;
    if !crate::text::numerals::is_digit(label) {
        return None;
    }
    let (at, closer) =
        chars.find(|(_, c)| matches!(c, '.' | ')' | '\u{3001}' | '\u{FF0E}' | '\u{FF09}'))?;
    let end = at + closer.len_utf8();
    Some(lead + end + (t.len() - end - t[end..].trim_start().len()))
}

/// The `n`th (from 1) item number of a list numbered `numbering`
/// (§14.8.5.5, Table 347): `3`, `III`, `iii`, `C` or `c`.
pub(crate) fn list_ordinal(numbering: crate::structure::ListNumbering, n: u32) -> String {
    use crate::structure::ListNumbering;
    fn roman(mut n: u32) -> String {
        const TABLE: [(u32, &str); 13] = [
            (1000, "M"),
            (900, "CM"),
            (500, "D"),
            (400, "CD"),
            (100, "C"),
            (90, "XC"),
            (50, "L"),
            (40, "XL"),
            (10, "X"),
            (9, "IX"),
            (5, "V"),
            (4, "IV"),
            (1, "I"),
        ];
        let mut out = String::new();
        for (value, digits) in TABLE {
            while n >= value {
                out.push_str(digits);
                n -= value;
            }
        }
        out
    }
    // A, B, …, Z, AA, AB, … as list numbering counts letters.
    fn alpha(mut n: u32) -> String {
        let mut out = Vec::new();
        while n > 0 {
            n -= 1;
            out.push(char::from(b'A' + (n % 26) as u8));
            n /= 26;
        }
        out.iter().rev().collect()
    }
    match numbering {
        ListNumbering::UpperRoman => roman(n),
        ListNumbering::LowerRoman => roman(n).to_lowercase(),
        ListNumbering::UpperAlpha => alpha(n),
        ListNumbering::LowerAlpha => alpha(n).to_lowercase(),
        _ => n.to_string(),
    }
}

/// Parse an ordered-list marker (`1.`, `a)`, `iv.`) at the start of `text`,
/// returning the numeric position when it is numeric. `Some(_)` means "this
/// text starts a numbered/lettered list item".
pub(crate) fn is_ordered_list_marker(text: &str) -> Option<u32> {
    let t = text.trim_start();
    let bytes = t.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    // A number in Arabic-script digits as an Arabic list sets it on the right,
    // drawn left to right as `.١` (the full stop to the left of its digit):
    // the run reads in the order it is drawn. Digits of that script only: an
    // ASCII `.5` is a decimal.
    // The same marker as a run of its own, in the order it is read: the
    // digits, then the full stop.
    {
        let arabic_digit = |c: char| matches!(c, '\u{0660}'..='\u{0669}' | '\u{06F0}'..='\u{06F9}');
        let digits: Vec<char> = t.chars().take_while(|&c| arabic_digit(c)).collect();
        let tail: String = t.chars().skip(digits.len()).collect();
        if (1..=3).contains(&digits.len()) && matches!(tail.as_str(), "." | ")") {
            return digits
                .iter()
                .try_fold(0u32, |n, &c| crate::text::numerals::digit_value(c).map(|d| n * 10 + d));
        }
    }
    if let Some(rest) = t.strip_prefix(['.', ')']) {
        let arabic_digit = |c: char| matches!(c, '\u{0660}'..='\u{0669}' | '\u{06F0}'..='\u{06F9}');
        let digits: Vec<char> = rest.chars().take_while(|&c| arabic_digit(c)).collect();
        let after = rest.chars().nth(digits.len());
        // What follows is the item's text (in one run with its number) or the
        // end of a run that is the number alone.
        if (1..=3).contains(&digits.len()) && after.is_none_or(|c| !arabic_digit(c)) {
            // Drawn right to left, the run's characters stand in reverse: the
            // digits are read from the end.
            return digits
                .iter()
                .rev()
                .try_fold(0u32, |n, &c| crate::text::numerals::digit_value(c).map(|d| n * 10 + d));
        }
    }
    if !bytes[0].is_ascii() || (bytes[0] == b'(' && bytes.get(1).is_some_and(|b| !b.is_ascii())) {
        return non_ascii_ordered_marker(t);
    }
    let mut idx = 0;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() && idx < 3 {
        idx += 1;
    }
    let numeric_n = if idx > 0 {
        std::str::from_utf8(&bytes[..idx])
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
    } else {
        None
    };
    // Single ASCII letter / roman-numeral form (a) / b. / iv.).
    if idx == 0 && bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() {
        let mut roman_end = 0;
        while roman_end < bytes.len().min(4)
            && matches!(bytes[roman_end], b'i' | b'v' | b'x' | b'I' | b'V' | b'X')
        {
            roman_end += 1;
        }
        if roman_end >= 1 && bytes.len() > roman_end {
            let punct = bytes[roman_end];
            if matches!(punct, b'.' | b')') && bytes.get(roman_end + 1).copied() == Some(b' ') {
                return Some(1);
            }
        }
        if bytes.len() >= 3 && matches!(bytes[1], b'.' | b')') && bytes[2] == b' ' {
            return Some(1);
        }
        return None;
    }
    if idx > 0 && bytes.len() > idx {
        let punct = bytes[idx];
        if matches!(punct, b'.' | b')') && bytes.get(idx + 1).copied() == Some(b' ') {
            return numeric_n;
        }
    }
    None
}

/// Whether `text` opens with a range enumerator, as a contents page numbers
/// the chapters one entry covers (`11-14. Two friends meet`): two numbers of
/// up to three digits, the second larger by at most ten, then `.` or `)` and a
/// space. A bibliography's page range (`643-669.`) has the same shape, so a
/// caller takes it for an entry's number only inside an enumerated list.
pub(crate) fn is_range_enumerator(text: &str) -> bool {
    let b = text.trim_start().as_bytes();
    let digits = |from: usize| {
        let mut end = from;
        while end < b.len() && b[end].is_ascii_digit() && end - from < 3 {
            end += 1;
        }
        end
    };
    let first_end = digits(0);
    if first_end == 0 || b.get(first_end).copied() != Some(b'-') {
        return false;
    }
    let second_end = digits(first_end + 1);
    if second_end == first_end + 1 {
        return false;
    }
    let num = |r: std::ops::Range<usize>| {
        std::str::from_utf8(&b[r])
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
    };
    let (Some(lo), Some(hi)) = (num(0..first_end), num(first_end + 1..second_end)) else {
        return false;
    };
    hi > lo
        && hi - lo <= 10
        && matches!(b.get(second_end).copied(), Some(b'.' | b')'))
        && b.get(second_end + 1).copied() == Some(b' ')
}

/// Whether `token`, the last word of a line, is a URL the next line goes on
/// with: a scheme with nothing after it (`https://`), or an address ending
/// at a separator (`www.example.`, `doi.org/10.3390/`). A finished address
/// ends with a character that can end one, and the next line starts anew.
pub(crate) fn ends_unfinished_url(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    let is_url = lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("www.")
        || lower.starts_with("doi.org/");
    is_url && (lower.ends_with("://") || lower.ends_with(['/', '.', '-', '_', '?', '=', '&']))
}

/// The horizontal extent of `span`'s glyphs, without the advances of white
/// space before and after them. The whole box where the run has no
/// per-character widths to measure with, or nothing but white space.
pub(crate) fn inked_extent(span: &crate::layout::TextSpan) -> (f32, f32) {
    let (x0, x1) = (span.bbox.x, span.bbox.x + span.bbox.width);
    let chars: Vec<char> = span.text.chars().collect();
    if span.char_widths.len() != chars.len() || chars.iter().all(|c| c.is_whitespace()) {
        return (x0, x1);
    }
    let lead: f32 = chars
        .iter()
        .zip(&span.char_widths)
        .take_while(|(c, _)| c.is_whitespace())
        .map(|(_, w)| w)
        .sum();
    let trail: f32 = chars
        .iter()
        .zip(&span.char_widths)
        .rev()
        .take_while(|(c, _)| c.is_whitespace())
        .map(|(_, w)| w)
        .sum();
    let (lo, hi) = (x0 + lead, x1 - trail);
    if hi > lo {
        (lo, hi)
    } else {
        (x0, x1)
    }
}

/// The horizontal extent of each of a run's visible glyphs, left to right;
/// whitespace glyphs advance the pen and draw nothing (§9.4.4). A run of
/// blanks alone yields its whole box, as [`inked_extent`] does.
pub(crate) fn inked_glyphs(span: &crate::layout::TextSpan) -> Vec<(f32, f32)> {
    let glyphs: Vec<(f32, f32)> = span
        .to_chars()
        .iter()
        .filter(|c| !c.char.is_whitespace())
        .map(|c| (c.bbox.x, c.bbox.x + c.bbox.width))
        .filter(|(a, b)| b > a)
        .collect();
    if glyphs.is_empty() {
        vec![inked_extent(span)]
    } else {
        glyphs
    }
}

/// Text below this size is not counted when a page measures its own body:
/// footnotes, labels and captions, which would otherwise outvote a sparse
/// page's prose.
const SMALL_PRINT_PT: f32 = 9.0;

/// The base (body) font size used to derive heading levels from font ratios.
///
/// Uses the mode of spans ≥9pt (excluding bullet glyphs / subscripts / footnote
/// markers that would skew it down), capped at 12pt. Shared by the markdown and
/// HTML converters so both agree on heading levels for untagged documents.
/// The size a page's headings are measured against, and whether a heading
/// must also be bold to count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HeadingBase {
    /// The body size headings stand out from.
    pub size: f32,
    /// The page's own measure. Where the document's small-print body is the
    /// base, it only adds headings: a line this measure makes a heading
    /// keeps that decision and its level.
    pub page_size: f32,
    /// Set when the base is the document's small-print body: there, text a
    /// little larger than the body is as often a quotation, a lead-in or a
    /// folio as a heading, and the headings that small print sets apart are
    /// set in bold.
    pub bold_only: bool,
    /// Set on a small-print page whose one standout line is set half again
    /// the body's size: a heading there need not be bold.
    pub sparse_large: bool,
    /// Set when every line of the small-print page's larger text is bold, as
    /// a proceedings page sets its section heads. Only then is a bold phrase
    /// a little over the body a heading; where the base was taken for the
    /// one large line alone, the bold lines between are a part title's wraps
    /// or a running head, set a size or two up from the body.
    pub bold_heads: bool,
    /// The baseline of the small-print page's running head, when its top
    /// line is one: see [`running_head_baseline`]. No run on it is a heading
    /// against the small-print base.
    pub running_head_y: Option<f32>,
    /// The small-print page's stacks of three or more bold lines of one size
    /// at its line pitch, as `(size, top baseline, bottom baseline)`: see
    /// [`title_stacks`]. No line of one is a heading against the small-print
    /// base.
    pub title_stacks: [Option<(f32, f32, f32)>; MAX_TITLE_STACKS],
}

/// The most title stacks a page's heading base records; a page with more is
/// a page of bold text, and its later stacks go unrecorded.
pub(crate) const MAX_TITLE_STACKS: usize = 4;

impl HeadingBase {
    /// Whether `span` may be a heading against this base. On the small-print
    /// base a heading is also a phrase of at least two words of three or more
    /// letters: a lone bold token there is a folio (`iii`), a form's stacked
    /// label (`TYPE` / `OR` / `PRINT`) or a fragment, and a running folio
    /// (`Page 3 of 11`, `Pt. 2`) has one such word at most.
    pub fn admits(&self, span: &OrderedTextSpan) -> bool {
        // Words by Unicode segmentation, a heading of ideographs holding no
        // space and several words; a word counts at three display columns of
        // letters (an ideograph is two), so a folio's `of`, `Pt.` and digits
        // do not.
        let words = {
            use unicode_segmentation::UnicodeSegmentation;
            span.span
                .text
                .split_word_bounds()
                .filter(|w| {
                    let letters: String = w.chars().filter(|c| c.is_alphabetic()).collect();
                    crate::text::script_class::display_columns(&letters) >= 3
                        || letters.chars().any(crate::text::script_class::is_wide)
                })
                .count()
        };
        // Bold, not a semibold cut: a regulations volume sets its running
        // heads in a semibold face a point over its small-print body, and a
        // page head is no heading.
        //
        // On a page whose only standout line is set half again the body's
        // size, that line is its heading whatever its weight: such a volume
        // heads an explanatory page with one 12 pt word in a book weight over
        // an 8 pt body.
        //
        // And not a line led by a number: in small print that is a
        // listing's time (`3.15 Classic Coronation Street`) or a contents
        // entry, not a section the page opens.
        let led_by_number = span
            .span
            .text
            .trim_start()
            .starts_with(|c: char| c.is_ascii_digit());
        let on_running_head = self
            .running_head_y
            .is_some_and(|y| (span.span.bbox.y - y).abs() < 2.0);
        let in_title_stack = self
            .title_stacks
            .iter()
            .flatten()
            .any(|&(size, top, bottom)| {
                (span.span.font_size - size).abs() <= 0.1
                    && span.span.bbox.y <= top + 1.0
                    && span.span.bbox.y >= bottom - 1.0
            });
        !self.bold_only
            || !led_by_number
                && !on_running_head
                && !in_title_stack
                && (self.bold_heads
                    // A lone bold word set a quarter over the body is a title
                    // (`Transformation`); a folio or a stacked form label is
                    // no larger than the type around it. A layout heuristic.
                    && (words >= 2 || words >= 1 && span.span.font_size >= self.size * 1.25)
                    && matches!(
                        span.span.font_weight,
                        crate::layout::FontWeight::Bold
                            | crate::layout::FontWeight::Black
                            | crate::layout::FontWeight::ExtraBold
                    )
                    || self.sparse_large && words >= 1 && span.span.font_size >= self.size * 1.4)
    }
}

/// The most lines a page with no body text of its own may hold and still
/// be measured against the document's body: a title page, a cover, a part
/// opener sets a title, a subtitle, an edition, an author, a publisher.
const TITLE_PAGE_MAX_LINES: usize = 8;

/// The heading base for a page: the document's body size when the document
/// is set in small print and so is this page, the page's own measure
/// otherwise.
pub(crate) fn heading_base(
    spans: &[&OrderedTextSpan],
    detect_headings: bool,
    document_body: Option<f32>,
) -> HeadingBase {
    // A document whose body is set below the 9 pt the page measure ignores
    // is its own base: the page's text at 9 pt and above is then its
    // headings, and measuring them against each other finds none. Only the
    // document can say this; a page of figure labels in a 10 pt document
    // looks the same as a page of 8 pt proceedings text. And only where the
    // page is small print too: its text at 9 pt and above is a small part of
    // it, as headings are. A document's references or tables can outnumber
    // its 9.5 pt prose; on a page of that prose the larger text is the body.
    if detect_headings {
        if let Some(body) = document_body.filter(|&b| b > 0.0 && b < SMALL_PRINT_PT) {
            let chars =
                |s: &OrderedTextSpan| s.span.text.chars().filter(|c| !c.is_whitespace()).count();
            let total: usize = spans.iter().map(|s| chars(s)).sum();
            let large: usize = spans
                .iter()
                .filter(|s| s.span.font_size >= SMALL_PRINT_PT)
                .map(|s| chars(s))
                .sum();
            // And only where every line that stands out is bold, as a
            // proceedings page sets its section heads: bold, not a semibold
            // cut. A regulations volume sets its running heads and part
            // titles in a semibold face a point or two over its body,
            // and its pages keep their own measure. A page that sets large
            // text in regular weight — a newspaper's headlines, a catalogue's
            // entries — has its own measure, and keeps it.
            //
            // A run that holds no letter is no line of text: a folio, a
            // page's number set at the foot in the book weight at the size of
            // the heads, says nothing of the weight the page sets them in.
            let large_all_bold = spans
                .iter()
                .filter(|s| {
                    s.span.font_size >= SMALL_PRINT_PT
                        && s.span.text.chars().any(char::is_alphabetic)
                })
                .all(|s| {
                    matches!(
                        s.span.font_weight,
                        crate::layout::FontWeight::Bold
                            | crate::layout::FontWeight::Black
                            | crate::layout::FontWeight::ExtraBold
                    )
                });
            // Or where one line alone is set half again the body's size: a
            // page's title, not a newspaper's run of headlines or a notice's
            // two-line sentence.
            let mut big_lines: Vec<f32> = spans
                .iter()
                .filter(|s| s.span.font_size >= body * 1.4 && chars(s) > 0)
                .map(|s| s.span.bbox.y)
                .collect();
            big_lines.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            big_lines.dedup_by(|a, b| (*a - *b).abs() < 2.0);
            let sparse_large = big_lines.len() == 1;
            if total > 0 && large > 0 && large * 5 <= total && (large_all_bold || sparse_large) {
                return HeadingBase {
                    size: body,
                    page_size: base_heading_font_size(spans, detect_headings),
                    bold_only: true,
                    sparse_large,
                    bold_heads: large_all_bold,
                    running_head_y: running_head_baseline(spans),
                    title_stacks: title_stacks(spans),
                };
            }
        }
    }
    let size = base_heading_font_size(spans, detect_headings);
    // A page whose most common size IS the document's body, but whose own
    // measure the 12 pt ceiling (or a smaller line on the page) moved: headings
    // measured against a figure that moves from page to page change level from
    // page to page. The document says what its body is. A page whose most
    // common size is not the body (a table, a page of labels, a slide in a
    // document of text) keeps its own measure.
    if detect_headings {
        if let Some(body) = document_body.filter(|&b| b >= SMALL_PRINT_PT) {
            if let Some(mode) = page_mode_font_size(spans) {
                let near_body = (mode - body).abs() <= body * 0.05;
                if near_body && (size - body).abs() > body * 0.05 {
                    return HeadingBase {
                        size: body,
                        page_size: body,
                        bold_only: false,
                        sparse_large: false,
                        bold_heads: false,
                        running_head_y: None,
                        title_stacks: [None; MAX_TITLE_STACKS],
                    };
                }
            }
        }
    }
    // A page with no text at the document's body size — a title page, a
    // cover, a part opener — has no body of its own to measure its headings
    // against: its largest run of display text would be its "body", and its
    // title and subtitle nothing over it. It measures them against the
    // document's body, as a reader does.
    if detect_headings {
        if let Some(body) = document_body.filter(|&b| b > 0.0 && size >= b * 1.4) {
            let at_body_size = spans.iter().any(|s| {
                (s.span.font_size - body).abs() <= body * 0.15 && !s.span.text.trim().is_empty()
            });
            // And only a page of a few lines, as a title page or a cover
            // sets them: a page of slides, a poster or a large-print notice
            // sets body text of its own in its large size, and keeps its
            // own measure.
            let mut lines: Vec<f32> = spans
                .iter()
                .filter(|s| !s.span.text.trim().is_empty())
                .map(|s| s.span.bbox.y)
                .collect();
            lines.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            lines.dedup_by(|a, b| (*a - *b).abs() < 2.0);
            if !at_body_size && lines.len() <= TITLE_PAGE_MAX_LINES {
                return HeadingBase {
                    size: body,
                    page_size: body,
                    bold_only: false,
                    sparse_large: false,
                    bold_heads: false,
                    running_head_y: None,
                    title_stacks: [None; MAX_TITLE_STACKS],
                };
            }
        }
    }
    HeadingBase {
        size,
        page_size: size,
        bold_only: false,
        sparse_large: false,
        bold_heads: false,
        running_head_y: None,
        title_stacks: [None; MAX_TITLE_STACKS],
    }
}

/// The page's stacks of three or more lines in one bold size, set one under
/// another at one line pitch (at most 1.6 of the size, every drop within a
/// tenth of an em of the first) and overlapping across the page: a part
/// title a regulations volume wraps over three to six centred lines in bold
/// a point or two over its body. Its lines are one title, which the
/// line-by-line heading test would cut into fragments, keeping those that
/// end on a whole word; a section head is set on one line or two, and a
/// head set further down, or in another column, starts no stack with the
/// lines above it. A layout heuristic, for untagged runs.
fn title_stacks(spans: &[&OrderedTextSpan]) -> [Option<(f32, f32, f32)>; MAX_TITLE_STACKS] {
    // (size, baseline, left, right) of each bold line.
    let mut lines: Vec<(f32, f32, f32, f32)> = spans
        .iter()
        .filter(|s| s.struct_role.is_none())
        .map(|s| &s.span)
        .filter(|s| {
            s.font_size >= SMALL_PRINT_PT
                && is_heading_weight(s.font_weight)
                && s.text.chars().any(char::is_alphabetic)
        })
        .map(|s| (s.font_size, s.bbox.y, s.bbox.x, s.bbox.x + s.bbox.width))
        .collect();
    // By size, then from the top of the page down, then left to right.
    lines.sort_by(|a, b| {
        crate::utils::safe_float_cmp(a.0, b.0)
            .then(crate::utils::safe_float_cmp(b.1, a.1))
            .then(crate::utils::safe_float_cmp(a.2, b.2))
    });
    // The runs of one line are one extent.
    let mut merged: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(lines.len());
    for line in lines {
        match merged.last_mut() {
            Some(last) if (last.0 - line.0).abs() <= 0.1 && (last.1 - line.1).abs() < 2.0 => {
                last.2 = last.2.min(line.2);
                last.3 = last.3.max(line.3);
            },
            _ => merged.push(line),
        }
    }
    let mut stacks = [None; MAX_TITLE_STACKS];
    let mut found = 0;
    let mut start = 0;
    for end in 1..=merged.len() {
        let continues = end < merged.len() && {
            let (above, below) = (merged[end - 1], merged[end]);
            let size = above.0;
            let drop = above.1 - below.1;
            let first_drop = if end - start >= 2 {
                merged[start].1 - merged[start + 1].1
            } else {
                drop
            };
            (above.0 - below.0).abs() <= 0.1
                && drop > 0.5 * size
                && drop <= 1.6 * size
                && (drop - first_drop).abs() <= 0.1 * size
                && below.2 < above.3
                && above.2 < below.3
        };
        if continues {
            continue;
        }
        if end - start >= 3 && found < MAX_TITLE_STACKS {
            stacks[found] = Some((merged[start].0, merged[start].1, merged[end - 1].1));
            found += 1;
        }
        start = end;
    }
    stacks
}

/// The baseline of the page's top line when that line is a running head: two
/// or more runs on one baseline, the widest space between them over a
/// quarter of the width the page's text spans. A regulations volume heads
/// each page with its part or agency name at one edge of the text block and
/// the section it holds at the other, in bold a point over the body; a
/// section title is one run, centred or set at the left, and the first lines
/// of two columns stand a gutter apart. The pieces share one size and
/// weight. A layout heuristic, for untagged runs: an untagged page declares
/// no running head (ISO 32000-1:2008 §14.8.2.2 marks one only as a
/// pagination artifact).
fn running_head_baseline(spans: &[&OrderedTextSpan]) -> Option<f32> {
    let inked: Vec<&TextSpan> = spans
        .iter()
        .filter(|s| s.struct_role.is_none())
        .map(|s| &s.span)
        .filter(|s| !s.text.trim().is_empty() && s.bbox.width > 0.0)
        .collect();
    let top = inked
        .iter()
        .map(|s| s.bbox.y)
        .fold(f32::NEG_INFINITY, f32::max);
    let left = inked.iter().map(|s| s.bbox.x).fold(f32::INFINITY, f32::min);
    let right = inked
        .iter()
        .map(|s| s.bbox.x + s.bbox.width)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut line: Vec<&TextSpan> = inked
        .iter()
        .copied()
        .filter(|s| (s.bbox.y - top).abs() < 2.0)
        .collect();
    line.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
    let widest = line
        .windows(2)
        .map(|w| w[1].bbox.x - (w[0].bbox.x + w[0].bbox.width))
        .fold(0.0f32, f32::max);
    // One head in two pieces is set in one size and weight: a column's first
    // head beside the other column's body line, or a heading beside a folio,
    // is not.
    let one_face = line.windows(2).all(|w| {
        (w[0].font_size - w[1].font_size).abs() <= 0.1 && w[0].font_weight == w[1].font_weight
    });
    (line.len() >= 2 && one_face && widest > 0.25 * (right - left)).then_some(top)
}

/// The page's most common font size by run count, in half-point steps, over
/// the runs at `SMALL_PRINT_PT` and above, with the count of runs at it and
/// whether it is the smallest size counted. `None` when no run qualifies.
fn page_size_mode(spans: &[&OrderedTextSpan]) -> Option<(f32, usize, bool)> {
    let mut size_counts: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for s in spans {
        let sz = s.span.font_size;
        // A check-box mark is a field's state, not the page's type.
        // A run cut at a link is one run.
        if sz < SMALL_PRINT_PT || s.check_box.is_some() || s.link_cut_piece {
            continue;
        }
        *size_counts.entry((sz * 2.0).round() as u32).or_insert(0) += 1;
    }
    // The smallest size on the page, before the map is consumed.
    let smallest = size_counts.keys().copied().min();
    let (bucket, count) = size_counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))?;
    Some((bucket as f32 / 2.0, count, Some(bucket) == smallest))
}

/// The page's most common font size (see [`page_size_mode`]), uncapped.
fn page_mode_font_size(spans: &[&OrderedTextSpan]) -> Option<f32> {
    page_size_mode(spans).map(|(mode, _, _)| mode)
}

pub(crate) fn base_heading_font_size(spans: &[&OrderedTextSpan], detect_headings: bool) -> f32 {
    if !detect_headings {
        return 12.0;
    }
    let Some((mode, count, mode_is_smallest)) = page_size_mode(spans) else {
        return 12.0;
    };

    // The 12pt ceiling is for a page that has no body text to measure against.
    //
    // A title page sets three lines at 28, 20 and 14pt, each once. The mode of
    // that is 28 — the largest line on the page — and dividing by it makes
    // every ratio 1.0 or less, so a page that is nothing but headings yields
    // no headings. Falling back to 12pt gives 2.3x, 1.7x and 1.2x, which is
    // the structure the page actually has.
    //
    // But the ceiling is wrong the moment a *body* size exists and is simply
    // large. A large-print or poster-set document whose every line is 24pt has
    // a mode of 24, and capping that to 12 makes every ratio 2.0 — so every
    // line of ordinary prose is promoted to H1. A 20-word multiscript sample
    // page showed it: once distinct blocks stopped being fused into one
    // markdown line, the twenty separate lines each came out as a heading.
    //
    // What separates the two is whether there is any *smaller* text on the
    // page. A heading is large relative to something, and that something is
    // set in smaller type — so when a smaller size exists, the mode may well
    // be the headings themselves and the ceiling is the safer guess. When the
    // mode is the smallest size present, there is nothing on the page for it
    // to be a heading *relative to*: it is the body, whatever its point size.
    //
    // "Is it a majority?" was tried first and is wrong, which the suite caught
    // rather than real documents. `consecutive_short_headings_stay_separate` sets
    // three 20pt headings above one 12pt line: the mode of that page is 20 and
    // it is a three-to-one majority, so the majority rule made the base 20 and
    // all three headings became body text. Span counts on a four-span fixture
    // say nothing about which size is prose, and a rule that reads them as if
    // they did is measuring the wrong thing.
    //
    // All three callers want the same thing from this and are served the same
    // way: `heading_level_ratio` and `html::heading_level` want the size
    // headings stand out *from*, and `detect_footnotes` wants the size a
    // footnote marker is smaller *than*.
    // And one line, alone on the page, is a title rather than a body.
    //
    // `test_heading_detection_h1` is a single 24pt bold span and nothing else,
    // and it is right to expect an H1. Its size is trivially the smallest on
    // the page, so the rule above would call it the body and demote it. The
    // multiscript page differs in the one way that decides this: nineteen other
    // spans are set at the same size, so they are each other's body. A lone
    // span has nothing on the page to be a heading *relative to*, which is the
    // same absence the ceiling exists for.
    if mode_is_smallest && count > 1 {
        mode
    } else {
        mode.min(12.0)
    }
}

/// Whether a `/Link` annotation URI is safe to emit as a hyperlink.
///
/// Only well-known navigable schemes are allowed; `javascript:`, `data:`,
/// `vbscript:`, `file:` and any other/unknown scheme are rejected so a
/// malicious PDF cannot inject an active-content link into the HTML/markdown
/// output (XSS). Anchor text is still emitted for rejected URIs — only the
/// link target is dropped.
/// Resolve the URI reference `reference` against the absolute URI `base`
/// (RFC 3986 section 5.2, which ISO 32000-1 Table 207 defers to for the catalog's
/// `/URI /Base`). An absolute reference, or any reference when `base` is not
/// absolute, is returned as it is.
pub(crate) fn resolve_uri_reference(base: &str, reference: &str) -> String {
    let has_scheme = |s: &str| {
        s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            && s.find(':').is_some_and(|colon| {
                s[..colon]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
            })
    };
    if has_scheme(reference) || !has_scheme(base) {
        return reference.to_string();
    }
    let colon = base.find(':').unwrap_or(0);
    let scheme = &base[..colon];
    let rest = &base[colon + 1..];
    // The base's authority, then its path and query (its fragment is never
    // inherited).
    let (authority, after) = match rest.strip_prefix("//") {
        Some(r) => {
            let end = r.find(['/', '?', '#']).unwrap_or(r.len());
            (Some(&r[..end]), &r[end..])
        },
        None => (None, rest),
    };
    let after = &after[..after.find('#').unwrap_or(after.len())];
    let path_end = after.find('?').unwrap_or(after.len());
    let (base_path, base_query) = (&after[..path_end], &after[path_end..]);
    let prefix = match authority {
        Some(a) => format!("{scheme}://{a}"),
        None => format!("{scheme}:"),
    };
    if let Some(r) = reference.strip_prefix("//") {
        return format!("{scheme}://{r}");
    }
    if reference.is_empty() {
        return format!("{prefix}{base_path}{base_query}");
    }
    if reference.starts_with('#') {
        return format!("{prefix}{base_path}{base_query}{reference}");
    }
    if reference.starts_with('?') {
        return format!("{prefix}{base_path}{reference}");
    }
    let ref_end = reference.find(['?', '#']).unwrap_or(reference.len());
    let (ref_path, ref_tail) = (&reference[..ref_end], &reference[ref_end..]);
    let merged = if ref_path.starts_with('/') {
        ref_path.to_string()
    } else if authority.is_some() && base_path.is_empty() {
        format!("/{ref_path}")
    } else {
        let dir = &base_path[..base_path.rfind('/').map_or(0, |i| i + 1)];
        format!("{dir}{ref_path}")
    };
    format!("{prefix}{}{ref_tail}", remove_dot_segments(&merged))
}

/// RFC 3986 §5.2.4: remove `.` and `..` segments from a path.
fn remove_dot_segments(path: &str) -> String {
    let absolute = path.starts_with('/');
    let segments: Vec<&str> = path.split('/').collect();
    let mut out: Vec<&str> = Vec::new();
    for (i, seg) in segments.iter().enumerate() {
        let last = i + 1 == segments.len();
        match *seg {
            "." => {
                if last {
                    out.push("");
                }
            },
            ".." => {
                if out.len() > usize::from(absolute) {
                    out.pop();
                }
                if last {
                    out.push("");
                }
            },
            s => out.push(s),
        }
    }
    let joined = out.join("/");
    if absolute && !joined.starts_with('/') {
        format!("/{joined}")
    } else {
        joined
    }
}

/// The link target of page `page` (0-based) of the same document: the
/// fragment naming the anchor `to_html_all` writes on that page's block.
pub(crate) fn page_anchor(page: usize) -> String {
    format!("#page-{}", page + 1)
}

/// Whether `uri` is a [`page_anchor`].
pub(crate) fn is_page_anchor(uri: &str) -> bool {
    uri.strip_prefix("#page-")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// `uri` as the destination of a Markdown link `[text](…)`: `None` unless its
/// scheme is a safe one ([`is_safe_link_uri`]) and it holds no control
/// character; whitespace and the characters that would end or break out of
/// the destination (`(`, `)`, `<`, `>`, `[`, `]`, `"`, `` ` ``, `\`) are
/// percent-encoded.
pub(crate) fn markdown_link_destination(uri: &str) -> Option<String> {
    if !is_safe_link_uri(uri) || uri.chars().any(char::is_control) {
        return None;
    }
    let mut out = String::with_capacity(uri.len());
    for c in uri.chars() {
        match c {
            ' ' | '(' | ')' | '<' | '>' | '[' | ']' | '"' | '`' | '\\' => {
                out.push_str(&format!("%{:02X}", c as u32))
            },
            c if c.is_whitespace() => {
                let mut buf = [0u8; 4];
                for b in c.encode_utf8(&mut buf).bytes() {
                    out.push_str(&format!("%{b:02X}"));
                }
            },
            c => out.push(c),
        }
    }
    Some(out)
}

/// The page's linked text, for the runs a table's cells hold. A table is
/// read from the page's runs; the link targets (ISO 32000-1:2008
/// §12.5.6.5) are set on the ordered runs, which the pipeline may have
/// merged and the link step cuts at each link's region, so a cell's run is
/// matched to them by where it stands, not by its extraction order: it is
/// linked when linked pieces of one target cover nearly all of its width
/// on its line, each stretch counted once, and no piece of another target
/// lies on it beyond a sliver at its edge. A run linked in part stays
/// plain, and so does a run of several lines — a tagged table's cell —
/// with a piece of one line on it.
#[derive(Default)]
pub(crate) struct RunLinks {
    /// Each linked piece's box and target.
    pieces: Vec<(crate::geometry::Rect, std::sync::Arc<str>)>,
}

impl RunLinks {
    /// Linked pieces given directly.
    #[cfg(test)]
    pub(crate) fn from_pieces(pieces: Vec<(crate::geometry::Rect, std::sync::Arc<str>)>) -> Self {
        Self { pieces }
    }

    /// The target `span` is linked to, if any.
    pub(crate) fn of(&self, span: &crate::layout::TextSpan) -> Option<&std::sync::Arc<str>> {
        if self.pieces.is_empty() {
            return None;
        }
        let b = span.bbox;
        let (x0, x1) = (b.x.min(b.x + b.width), b.x.max(b.x + b.width));
        let (y0, y1) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
        if x1 - x0 <= 0.0 {
            return None;
        }
        // A run taller than half again its size holds several lines, as a
        // tagged table's cell does when its block wraps.
        let several_lines = span.font_size > 0.0 && y1 - y0 > 1.5 * span.font_size;
        let mut target: Option<&std::sync::Arc<str>> = None;
        let mut spans_of_target: Vec<(f32, f32)> = Vec::new();
        for (r, uri) in &self.pieces {
            let (px0, px1) = (r.x.min(r.x + r.width), r.x.max(r.x + r.width));
            let cy = r.y + 0.5 * r.height;
            let overlap = px1.min(x1) - px0.max(x0);
            if overlap <= 0.0 || cy < y0 || cy > y1 {
                continue;
            }
            // A piece reaching over by a sliver, as estimated glyph edges at
            // a cut may, lies on a neighbour, not on this run.
            if overlap < 0.1 * (px1 - px0).min(x1 - x0) {
                continue;
            }
            // A piece on a run of several lines: a piece is cut from one
            // line, the run's other lines are not linked by it, and the run
            // stays plain.
            if several_lines {
                return None;
            }
            match target {
                Some(t) if t != uri => return None,
                _ => target = Some(uri),
            }
            spans_of_target.push((px0.max(x0), px1.min(x1)));
        }
        // The width the target's pieces cover together, each stretch once.
        spans_of_target.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
        let mut covered = 0.0f32;
        let mut reach = f32::NEG_INFINITY;
        for (a, b) in spans_of_target {
            let from = a.max(reach);
            if b > from {
                covered += b - from;
            }
            reach = reach.max(b);
        }
        target.filter(|_| covered >= 0.9 * (x1 - x0))
    }
}

/// [`RunLinks`] of the page's ordered runs.
pub(crate) fn run_links<'a>(spans: impl IntoIterator<Item = &'a OrderedTextSpan>) -> RunLinks {
    RunLinks {
        pieces: spans
            .into_iter()
            .filter_map(|s| s.link_uri.as_ref().map(|u| (s.span.bbox, u.clone())))
            .collect(),
    }
}

/// Whether `uri` has a scheme that is made a link. Only its start is looked at, since this
/// is asked for each run of text under the link.
pub(crate) fn is_safe_link_uri(uri: &str) -> bool {
    /// The most white space before the scheme.
    const MAX_BLANKS: usize = 64;
    let start = uri
        .char_indices()
        .take(MAX_BLANKS + 1)
        .find(|(_, c)| !c.is_whitespace());
    let Some((start, _)) = start else {
        return false;
    };
    let uri = &uri.as_bytes()[start..];
    [
        "http://", "https://", "mailto:", "tel:", "ftp://", "ftps://",
    ]
    .iter()
    .any(|scheme| {
        let head = uri.get(..scheme.len());
        head.is_some_and(|head| head.eq_ignore_ascii_case(scheme.as_bytes()))
    })
}

/// Whether a structure-tree role marks the span as part of a list item.
pub(crate) fn is_list_item_role(role: Option<StructRole>) -> bool {
    matches!(
        role,
        Some(StructRole::ListItem | StructRole::ListItemLabel | StructRole::ListItemBody)
    )
}

/// Trait for converting ordered text spans to output formats.
///
/// Implementations transform a sequence of ordered text spans into a specific
/// output format (Markdown, HTML, plain text, etc.).
///
/// This trait provides a clean abstraction layer between the PDF extraction
/// pipeline and the output generation, following the PDF spec compliance goal
/// of separating PDF representation from output formatting.
pub trait OutputConverter: Send + Sync {
    /// Convert ordered spans to the target format.
    ///
    /// # Arguments
    ///
    /// * `spans` - Ordered text spans from the reading order strategy
    /// * `config` - Pipeline configuration affecting output formatting
    ///
    /// # Returns
    ///
    /// The formatted output string.
    fn convert(&self, spans: &[OrderedTextSpan], config: &TextPipelineConfig) -> Result<String>;

    /// Convert ordered spans to the target format, with pre-detected tables.
    ///
    /// Table regions are rendered using the converter's table formatting
    /// (markdown tables, HTML tables, or tab-delimited text). Spans that
    /// fall within table bounding boxes are excluded from normal rendering.
    ///
    /// Default implementation ignores tables and falls back to `convert()`.
    fn convert_with_tables(
        &self,
        spans: &[OrderedTextSpan],
        tables: &[Table],
        config: &TextPipelineConfig,
    ) -> Result<String> {
        let _ = tables;
        self.convert(spans, config)
    }

    /// Return the name of this converter for debugging.
    fn name(&self) -> &'static str;

    /// Return the MIME type for the output format.
    fn mime_type(&self) -> &'static str;
}

/// Returns `true` if `c` is a CJK character (Chinese, Japanese, or Korean).
fn is_cjk_char(c: char) -> bool {
    crate::text::script_class::is_cjk_or_hangul(c)
}

/// Returns `true` if `c` is a fullwidth or mathematical operator that is
/// commonly embedded inside CJK text without surrounding spaces.
///
/// These characters have slightly wider advances than typical ASCII characters,
/// which can trigger the gap heuristic and insert a spurious space when they
/// appear between CJK glyphs (e.g. `25000≤Q＜40000`).
fn is_fullwidth_or_math_op(c: char) -> bool {
    crate::text::script_class::is_fullwidth_or_math_op(c)
}

/// Check whether two horizontally adjacent spans have a visible gap between them.
///
/// Returns `true` when the horizontal distance between the end of `prev` and
/// the start of `current` exceeds a small fraction of the font size but is not
/// unreasonably large (which would indicate a column break rather than a word
/// gap).
///
/// CJK scripts do not use spaces between words.  When one side of the boundary
/// is a CJK character and the other side is CJK or a fullwidth/math operator
/// (e.g. `≤`, `＜`, `μ`), no space is inserted even if the geometric gap
/// exceeds the threshold.  This mirrors the CJK-pair suppression in the text
/// extraction path (`document.rs`).
/// True for a character belonging to a right-to-left script.
///
/// Covers Hebrew, Arabic and its supplements and presentation forms, Syriac,
/// Thaana and NKo — the ranges ISO 32000-1:2008 14.8.2.3.3 has in mind when it
/// describes right-to-left show-text runs. Used to keep left-to-right
/// positional reasoning from being applied to a script that advances the other
/// way.
fn is_rtl_char(c: char) -> bool {
    matches!(c as u32,
        0x0590..=0x05FF   // Hebrew
        | 0x0600..=0x06FF // Arabic
        | 0x0700..=0x074F // Syriac
        | 0x0750..=0x077F // Arabic Supplement
        | 0x0780..=0x07BF // Thaana
        | 0x07C0..=0x07FF // NKo
        | 0x08A0..=0x08FF // Arabic Extended-A
        | 0xFB1D..=0xFDFF // Hebrew/Arabic Presentation Forms-A
        | 0xFE70..=0xFEFC // Arabic Presentation Forms-B (U+FEFF is BN, not RTL)
    )
}

/// A footnote or citation marker set immediately after a prose word.
///
/// ISO 32000-1:2008 §9.4.4 makes the glyph advance the only thing that moves
/// the text position, so a marker typeset at the base word's advance edge is
/// not separated by geometry at all — `has_horizontal_gap` correctly reports no
/// gap, and the two run together as `phosphorylation55`.
///
/// Gap size cannot settle it, and the measurements are inverted from the
/// intuition: the footnote markers sit at 0.10 em from their word while genuine
/// maths subscripts (`W2`, `CP3`, `H1`) sit at 0.14 em and larger. Any
/// threshold that splits the first fuses on the second.
///
/// What does separate them is the same distinction `merge_sub_superscript_spans`
/// already draws for the text path: a sub/superscript *host* is a symbol, not a
/// prose word. `H`, `x`, `ADP` and `SO` are hosts; `phosphorylation` is not. So
/// this fires only where the base is a word, the marker is a bare numeral, and
/// the run is set smaller in a different font — the shape a reference callout
/// has and a subscript does not.
///
/// Deliberately kept out of `has_horizontal_gap`: that function also serves
/// `render_cell_html` and `cell_plain_text`, and table rendering must not move.
pub(crate) fn is_reference_marker_boundary(prev: &TextSpan, current: &TextSpan) -> bool {
    // Only in the band the gap rule already declines; never override a real gap.
    if (prev.rotation_degrees - current.rotation_degrees).abs() > 0.5
        || has_horizontal_gap(prev, current)
    {
        return false;
    }
    // An italic base is a mathematical expression, not prose.
    if prev.is_italic || current.is_italic {
        return false;
    }
    // The marker is a distinctly smaller run in a different font resource.
    if same_font_of(prev, current)
        || current.font_size >= prev.font_size * 0.85
        || current.font_size <= 0.0
    {
        return false;
    }
    let em = prev.font_size.max(current.font_size).max(1.0);
    let gap = current.bbox.x - (prev.bbox.x + prev.bbox.width);
    if gap <= 0.5 || gap >= em * 3.0 {
        return false;
    }
    // The base ends in a prose word: three or more letters, not ending in a
    // capital.
    // That excludes every sub/superscript host — a lone symbol, an element pair
    // or a trailing acronym.
    let base = prev.text.trim_end();
    let tail: String = base
        .chars()
        .rev()
        .take_while(|c| c.is_alphabetic())
        .collect();
    if tail.chars().count() < 3 || !base.ends_with(breaks_a_word) {
        return false;
    }
    // The marker is a bare numeral, optionally a list or range of them.
    let head: String = current
        .text
        .trim_start()
        .chars()
        .take_while(|c| {
            c.is_ascii_digit() || matches!(c, ',' | '-' | '\u{2013}' | '\u{2014}' | '\u{2212}')
        })
        .collect();
    !head.is_empty()
        && head.chars().next().is_some_and(|c| c.is_ascii_digit())
        && head.chars().any(|c| c.is_ascii_digit())
}

/// True when a run reads as a piece of a sentence rather than a title.
///
/// The heading predicates are built from typography — font size, weight, word
/// count, capitalisation. On a page whose text layer is garbled those signals
/// survive intact while the words themselves stop forming titles, and a body
/// fragment carrying a large font gets promoted. A 1919 broadsheet produced
/// `## Furthermore, one reads in the` and `### palaces league.` that way: both
/// clear every existing test, because the first leads with a capital and is
/// only five words, and the second is two words, below the five-word floor the
/// lowercase-initial rule uses.
///
/// A run that opens lowercase and closes on a full stop is a sentence with its
/// head removed. Headings that legitimately begin lowercase — a product name,
/// a stylised mark — do not also terminate in a period. Scripts without case
/// report `is_lowercase() == false`, so the test never fires on them.
///
/// It decides by the shape of the run alone, not by its words: a list of one
/// language's function words decided headings in that language only.
pub(crate) fn reads_as_a_sentence_fragment(text: &str) -> bool {
    let trimmed = text.trim();
    // Opens lowercase, closes on a full stop.
    trimmed.ends_with('.')
        && trimmed
            .chars()
            .find(|c| c.is_alphabetic())
            .is_some_and(char::is_lowercase)
}

/// True for a character that establishes left-to-right reading on its own.
///
/// Unicode Standard Annex #9 sorts characters into strong, weak and neutral
/// types, and only the strong ones carry a direction. A Latin, Greek, Cyrillic
/// or Han letter is strong; digits and `/`, `%`, `-`, `#` are weak or neutral
/// and take their direction from whatever surrounds them. ISO 32000-1:2008
/// Table 344 defers to that annex by name — a writing mode's
/// inline-progression direction "is subject to local override within the text
/// being laid out, as described in Unicode Standard Annex #9, The
/// Bidirectional Algorithm".
///
/// So a run of digits is evidence of nothing. It reads left-to-right in a Latin
/// paragraph and right-to-left in an Arabic one, and its geometry alone cannot
/// say which.
fn is_strong_ltr_char(c: char) -> bool {
    c.is_alphabetic() && !is_rtl_char(c)
}

pub(crate) fn has_horizontal_gap(prev: &TextSpan, current: &TextSpan) -> bool {
    has_horizontal_gap_in(prev, current, false)
}

/// [`has_horizontal_gap`] between two ordered spans. A piece of a run cut at
/// a link keeps its run's direction: `14` cut from `Theorem 14` holds no
/// strong character of its own, but its run reads left to right.
pub(crate) fn ordered_spans_have_gap(
    before: Option<RunEnd>,
    prev: &crate::pipeline::OrderedTextSpan,
    current: &crate::pipeline::OrderedTextSpan,
) -> bool {
    has_horizontal_gap_in(&prev.span, &current.span, prev.run_reads_ltr || current.run_reads_ltr)
        || font_change_word_gap(&prev.span, &current.span)
        || are_labels_drawn_across(before, &prev.span, &current.span)
}

/// Whether a run on a heading's baseline is set in body type, so that the
/// line is a run-in label before body text (`Fee: 9 pt text…`) rather than a
/// heading: from a tenth under the page's body size to a quarter over it. A
/// page's most common size is not every paragraph's: a form sets its notes
/// in 7 pt and its instructions in 8.5 pt, a page of tables its body in 12 pt
/// over 10 pt cells, and text after a label in such a paragraph is still
/// text. A run as large as a display heading — the rest of a title the
/// stream draws in two runs, a small-caps run of it, two fifths and more
/// over the body — is the heading's own.
pub(crate) fn is_run_in_body_size(run_size: f32, body_size: f32) -> bool {
    let body = body_size.max(1.0);
    (0.9 * body..=1.25 * body).contains(&run_size)
}

/// Whether the run at `at`, on a heading's baseline, is text after a run-in
/// label: at the page's body size (a tenth either way), or set a little over
/// it (to a quarter, [`is_run_in_body_size`]) in a paragraph that goes on
/// into the next line in its size. A heading's own second run a quarter over
/// a body has no line of its size under it: the next line is the body or
/// the next heading.
pub(crate) fn is_text_after_a_run_in_label(
    sorted: &[&OrderedTextSpan],
    at: usize,
    body_size: f32,
) -> bool {
    let Some(this) = sorted.get(at).map(|o| &o.span) else {
        return false;
    };
    // A run of punctuation alone (a comma a link or a mark is drawn on)
    // holds no text: the heading's line goes on past it.
    if !this.text.chars().any(char::is_alphanumeric) {
        return false;
    }
    let body = body_size.max(1.0);
    if (0.9 * body..=1.1 * body).contains(&this.font_size) {
        return true;
    }
    if !is_run_in_body_size(this.font_size, body_size) {
        return false;
    }
    // The line under it: the nearest run below, within a line pitch, that
    // overlaps it along the line (a paragraph's next line runs under it; the
    // other column's line on a two-column page does not), in its size to two
    // percent.
    let em = this.font_size.max(1.0);
    let (left, right) = (this.bbox.x, this.bbox.x + this.bbox.width);
    sorted
        .iter()
        .map(|o| &o.span)
        .filter(|n| {
            let drop = this.bbox.y - n.bbox.y;
            drop > 0.5 * em
                && drop <= 1.6 * em
                && n.bbox.x < right
                && n.bbox.x + n.bbox.width > left
                && !n.text.trim().is_empty()
        })
        .min_by(|a, b| crate::utils::safe_float_cmp(this.bbox.y - a.bbox.y, this.bbox.y - b.bbox.y))
        .is_some_and(|n| (n.font_size - this.font_size).abs() <= 0.02 * this.font_size)
}

/// Whether the run at `at`, after a bold run starting at `from_x`, stands in
/// rows of a term list: a regular line of its size (to two percent) a line
/// pitch above it (half an em to 1.6 em), overlapping its line from `from_x`
/// to the run's end — the description before it running on. A heading
/// stands apart from the smaller body above it. (A line of its size going
/// on under it is [`is_text_after_a_run_in_label`]'s question.)
/// Only runs near `at` in reading order are asked
/// ([`PARAGRAPH_NEIGHBOURS`] each way), so a page costs no square.
pub(crate) fn stands_in_a_paragraph_of_its_size(
    sorted: &[&OrderedTextSpan],
    at: usize,
    from_x: f32,
) -> bool {
    let Some(this) = sorted.get(at).map(|o| &o.span) else {
        return false;
    };
    if !this.text.chars().any(char::is_alphanumeric) {
        return false;
    }
    let em = this.font_size.max(1.0);
    let (left, right) = (from_x.min(this.bbox.x), this.bbox.x + this.bbox.width);
    let lo = at.saturating_sub(PARAGRAPH_NEIGHBOURS);
    let hi = (at + PARAGRAPH_NEIGHBOURS + 1).min(sorted.len());
    sorted[lo..hi].iter().map(|o| &o.span).any(|n| {
        let d = n.bbox.y - this.bbox.y;
        d > 0.5 * em
            && d <= 1.6 * em
            && n.bbox.x < right
            && n.bbox.x + n.bbox.width > left
            && (n.font_size - this.font_size).abs() <= 0.02 * this.font_size
            && n.text.chars().any(char::is_alphanumeric)
            && !is_heading_weight(n.font_weight)
    })
}

/// How many runs either way in reading order
/// [`stands_in_a_paragraph_of_its_size`] asks.
const PARAGRAPH_NEIGHBOURS: usize = 256;

/// Is a change of font between two runs of one size, a tenth of an em or
/// more apart on one line, a word boundary the generic threshold misses?
///
/// `extract_text` judges the seam so: a text font meeting a mathematical one
/// (`where` then `𝑟`) is set a word space apart, often under 0.15 em, while
/// an italic variable and the roman bracket drawn against it sit a few
/// hundredths of an em apart. One size: a script or a footnote marker is set
/// smaller and sits as far from its base (see
/// `is_reference_marker_boundary`). Punctuation and brackets across the change
/// are no word space (see [`font_change_seam_is_punctuation`]).
///
/// A converter's word test only: whether one run continues another for
/// reading order is [`has_horizontal_gap`]'s question.
pub(crate) fn font_change_word_gap(prev: &TextSpan, current: &TextSpan) -> bool {
    let font_size = prev.font_size.max(current.font_size).max(1.0);
    let gap = current.bbox.x - (prev.bbox.x + prev.bbox.width);
    font_change_is_visible(prev, current)
        && !same_face_of(prev, current)
        && prev.rotation_degrees == current.rotation_degrees
        && (prev.font_size - current.font_size).abs() <= font_size * 0.1
        && gap > 0.1 * seam_em(prev, current).max(1.0)
        && gap < font_size.max(6.0) * 3.0
        && !font_change_seam_is_punctuation(&prev.text, &current.text)
        && !cjk_seam_takes_no_space(&prev.text, &current.text)
}

/// Whether a change of font between two runs is one the reader sees. Only
/// one family drawn from two font resources (`AV` from one, an accented `Ś`
/// from a second of the same family under another vendor's name) changes
/// nothing on the page: one family name, upright in both, of one weight, the
/// seam's letters of one script. Any other change (a text font's `where`
/// meeting a mathematical `𝑟`, two italic faces of two families) is seen.
pub(crate) fn font_change_is_visible(prev: &TextSpan, current: &TextSpan) -> bool {
    let seam_one_script = prev
        .text
        .trim_end()
        .chars()
        .last()
        .zip(current.text.trim_start().chars().next())
        .is_some_and(|(a, b)| one_script(a, b));
    let unseen = !prev.is_italic
        && !current.is_italic
        && prev.font_weight.is_bold() == current.font_weight.is_bold()
        && seam_one_script
        && one_family_name(&prev.font_name, &current.font_name);
    !unseen
}

/// Whether two font names, past any subset tag and style suffix, share the
/// family's name: a common start of six letters or more, at least half the
/// shorter name (`TimesNewRomanMTStd` and `TimesNewRomanPSMT`; not `CMMI10`
/// and `CMR10`).
pub(crate) fn one_family_name(a: &str, b: &str) -> bool {
    let family = |n: &str| {
        let n = crate::fonts::unicode_decode::strip_subset_tag(n);
        n.split(['-', ',']).next().unwrap_or(n).to_string()
    };
    // A font without a name is reported under a placeholder; the placeholder
    // names no family, and two such fonts are not shown to be one face.
    if [a, b]
        .iter()
        .any(|n| n.is_empty() || *n == crate::fonts::font_dict::UNNAMED_FONT)
    {
        return false;
    }
    let (a, b) = (family(a), family(b));
    let common = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    let shorter = a.chars().count().min(b.chars().count());
    common >= 6 && 2 * common >= shorter
}

/// The size a seam between two runs is measured in: the smaller run's, since a
/// word space is set in one of the two fonts and the smaller makes the lower bar,
/// except at a sign after a smaller run. A script ends before the sign that
/// follows it at the larger size, and the gap there is the script's own spacing,
/// set in that larger size (`x^n)`, `f^(w-1)-i`).
pub(crate) fn seam_em(prev: &TextSpan, current: &TextSpan) -> f32 {
    seam_em_of(prev.font_size, current.font_size, current.text.chars().next())
}

/// [`seam_em`] from the two runs' sizes and the first character after the
/// seam.
pub(crate) fn seam_em_of(prev_size: f32, current_size: f32, current_head: Option<char>) -> f32 {
    let sign_after_smaller = prev_size < current_size
        && current_head.is_some_and(|c| !c.is_alphanumeric() && !c.is_whitespace());
    if sign_after_smaller {
        current_size
    } else {
        prev_size.min(current_size)
    }
}

/// The share of the seam's em ([`seam_em_of`]) a gap must exceed to set two
/// runs on one line a word apart. A word space is about a quarter of an em,
/// so this catches gaps of more than about 60 % of one.
const WORD_SPACE_EM: f32 = 0.15;

/// The least gap, in points, that sets two runs on one line a word apart.
///
/// Nothing in a content stream marks a space between two runs: each run's
/// position is set by the text matrix (ISO 32000-1 §9.4.4), and the gap the
/// page leaves is the only evidence. The gap is measured against 0.15 of an em,
/// and which run's em depends on the surface ([`SeamEm`]): plain text measures
/// it in the seam's em ([`seam_em_of`], the smaller run's), the converters and
/// the word list in the larger run's. Every surface reads its bar here.
///
/// The two conventions differ on purpose, and real documents say why. Measured in
/// the smaller em, a converter split what it renders as one word: small
/// capitals (`R` then `ELATED`), a script stepping back up to its line's size
/// (`Zⱼ` then `T₀`), mixed-size mathematics. Measured in the larger em, plain
/// text fused two words of an OCR layer whose sizes are estimated one by one
/// (a 13 pt word beside a 9 pt one on one baseline), and an affiliation mark to
/// the name before it. Where either size is missing, the larger is used, so a
/// run with no size cannot drive the bar to the floor and split everything.
pub(crate) fn word_space_bar(
    prev_size: f32,
    current_size: f32,
    current_head: Option<char>,
    em: SeamEm,
) -> f32 {
    let em = if prev_size > 0.0 && current_size > 0.0 && em == SeamEm::Seam {
        seam_em_of(prev_size, current_size, current_head)
    } else {
        prev_size.max(current_size)
    };
    em.max(1.0) * WORD_SPACE_EM
}

/// Which run's em a surface measures a seam's gap in ([`word_space_bar`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeamEm {
    /// Plain text: the seam's em, the smaller run's ([`seam_em_of`]).
    Seam,
    /// The converters and the word list: the larger run's.
    Larger,
}

/// [`word_space_bar`] for the seam between two runs.
pub(crate) fn word_space_bar_between(prev: &TextSpan, current: &TextSpan, em: SeamEm) -> f32 {
    word_space_bar(prev.font_size, sign_size_after(prev, current), current.text.chars().next(), em)
}

/// The size a sign after `prev` is measured in: its own, except for a glyph
/// drawn across several lines — over two and a half times `prev`'s size, its
/// baseline more than `prev`'s size off `prev`'s (a brace beside a stack of
/// lines). Such a glyph is no base `prev` is a script of, and the gap before
/// it is measured in `prev`. A large delimiter of a display formula sits on
/// its line and keeps its own size. Layout heuristic.
pub(crate) fn sign_size_after(prev: &TextSpan, current: &TextSpan) -> f32 {
    // On the baselines the runs were drawn on: a span's box stands on its
    // baseline (`bbox.y`), less the move a script snap made
    // (`drawn_part_of_self`), whatever the glyph's own depth below it.
    let baseline = |s: &TextSpan| s.bbox.y + s.snap_shift;
    let spans_lines = current.font_size > 2.5 * prev.font_size
        && (baseline(current) - baseline(prev)).abs() > prev.font_size;
    if spans_lines {
        prev.font_size
    } else {
        current.font_size
    }
}

/// Is the seam between `prev` and `next` inside CJK writing, which sets no
/// word spaces: two CJK characters, or CJK punctuation (`。`, `、`) or a
/// full-width form (`！`, `（`) on either side, whose own advance carries
/// its spacing. A change of font says nothing about a space there. A CJK
/// character beside a Latin word is not such a seam.
pub(crate) fn cjk_seam_takes_no_space(prev: &str, next: &str) -> bool {
    let punct = |c: char| matches!(c, '\u{3000}'..='\u{303F}' | '\u{FF00}'..='\u{FFEF}');
    let (tail, head) = (prev.chars().next_back(), next.chars().next());
    tail.is_some_and(punct)
        || head.is_some_and(punct)
        || (tail.is_some_and(is_cjk_char) && head.is_some_and(is_cjk_char))
}

/// Is the seam between `prev` and `next` one a font change does not make a
/// word space: before closing punctuation (`M` then `,`), inside a bracket
/// (`(` then `f`, `f` then `)`), at a hyphen (`X` then `-module`), at a
/// solidus (`T` then `/c`), at a script or modifier letter (`N` then `₊₁`,
/// `ˆ`), or a bracket opening on a letter (`f` then `(X)`, a function's
/// argument). Mathematics changes font at each of these, a tenth of an em or
/// so apart, and none is a word boundary.
pub(crate) fn font_change_seam_is_punctuation(prev: &str, next: &str) -> bool {
    let tail = prev.chars().next_back();
    let head = next.chars().next();
    let hyphen = |c: char| matches!(c, '-' | '\u{2010}' | '\u{2011}');
    // A hyphen joining letters; one before a digit is a minus sign opening a
    // number (`0.95` then `-0.02`), a word apart.
    let mut after_head = next.chars().skip(1);
    let mut before_tail = prev.chars().rev().skip(1);
    // Superscript and subscript forms, primes, and spacing modifier letters.
    let attached = |c: char| {
        matches!(c, '/' | '\u{00B2}' | '\u{00B3}' | '\u{00B9}' | '\u{02B0}'..='\u{02FF}'
            | '\u{2032}'..='\u{2037}' | '\u{2070}'..='\u{209F}')
    };
    head.is_some_and(|c| matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '}'))
        || tail.is_some_and(|c| matches!(c, '(' | '[' | '{'))
        || head.is_some_and(attached)
        || tail.is_some_and(attached)
        || (head.is_some_and(hyphen) && after_head.next().is_some_and(char::is_alphabetic))
        || (tail.is_some_and(hyphen) && before_tail.next().is_some_and(char::is_alphabetic))
        || (tail.is_some_and(char::is_alphanumeric) && head.is_some_and(|c| matches!(c, '(' | '[')))
}

/// Does `text` establish left-to-right reading: a strong left-to-right
/// character and no right-to-left one?
pub(crate) fn reads_ltr(text: &str) -> bool {
    text.chars().any(is_strong_ltr_char) && !text.chars().any(is_rtl_char)
}

/// Whether two names are of one face: a subset's six-letter tag (ISO 32000-1:2008
/// §9.6.4) only says which subset, and a producer may split a face into several.
pub(crate) fn same_face(a: &str, b: &str) -> bool {
    a == b
        || crate::fonts::unicode_decode::strip_subset_tag(a)
            == crate::fonts::unicode_decode::strip_subset_tag(b)
}

/// Whether two runs are of one face: by their names ([`same_face`]), and for
/// runs under the placeholder a font that names itself nowhere is reported
/// under (a Type 3 font with neither a descriptor nor a `/Name`, Table 112),
/// which tells no such font from another, by the font each run was drawn
/// with ([`TextSpan::font_key`]).
pub(crate) fn same_face_of(a: &TextSpan, b: &TextSpan) -> bool {
    let unnamed = crate::fonts::font_dict::UNNAMED_FONT;
    if a.font_name == unnamed && b.font_name == unnamed {
        return a.font_key == b.font_key;
    }
    same_face(&a.font_name, &b.font_name)
}

/// Whether two runs are of one font resource: by their exact names (two
/// subsets of one face are two), and under the unnamed-font placeholder by
/// the font each run was drawn with ([`TextSpan::font_key`]).
pub(crate) fn same_font_of(a: &TextSpan, b: &TextSpan) -> bool {
    a.font_name == b.font_name
        && (a.font_name != crate::fonts::font_dict::UNNAMED_FONT || a.font_key == b.font_key)
}

/// A run's start along its own line, its place across it and its length, in the
/// frame it reads upright in. Its stored box may be turned: `page_bbox` is the box
/// as displayed, and the rotation left in it says which way the run advances there.
/// A half turn applied to a page leaves its runs upright as displayed with nothing
/// of their rotation left to undo (`map_span_into_rotated_frame`); a quarter turn
/// leaves each run's own rotation less the page's.
fn along_and_across(s: &TextSpan) -> (f32, f32, f32) {
    let b = s.page_bbox();
    let applied = if s.page_rotation_applied.rem_euclid(360) == 180 {
        0.0
    } else {
        s.page_rotation_applied as f32
    };
    let residual = (s.rotation_degrees - applied).rem_euclid(360.0);
    if (residual - 90.0).abs() < 0.5 {
        (b.y, -b.x, b.height)
    } else if (residual - 270.0).abs() < 0.5 {
        (-(b.y + b.height), b.x, b.height)
    } else if (residual - 180.0).abs() < 0.5 {
        (-(b.x + b.width), -b.y, b.width)
    } else {
        (b.x, b.y, b.width)
    }
}

/// Where a run ends along its line, and its size: what [`are_labels_drawn_across`]
/// asks of the run before the pair it judges.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RunEnd {
    size: f32,
    end: f32,
    rotation: f32,
}

impl RunEnd {
    pub(crate) fn of(s: &TextSpan) -> Self {
        let (along, _, len) = along_and_across(s);
        Self {
            size: s.font_size.abs(),
            end: along + len,
            rotation: s.rotation_degrees,
        }
    }
}

/// Whether `s` is set smaller than the run drawn before it and begins within that
/// run's em of its end: a script of it, a script's own script, or a piece of a
/// fraction set in it (ISO 32000-1:2008 §9.4.4 places each by its own matrix).
/// The `1.15` is the size step the script pass takes for a base.
fn follows_a_larger_run(before: Option<RunEnd>, s: &TextSpan) -> bool {
    let Some(b) = before else {
        return false;
    };
    let (along, _, _) = along_and_across(s);
    b.rotation == s.rotation_degrees
        && b.size > 1.15 * s.font_size.abs()
        && along - b.end >= -0.25 * b.size
        && along - b.end <= b.size
}

/// [`are_runs_of_two_lines`], unless the first of the pair is set smaller than the
/// run before it, as a script or a fraction's piece is: a subscript and the
/// superscript stacked over it, or a numerator and its denominator, stand across
/// each other as two labels do, and are one word.
pub(crate) fn are_labels_drawn_across(
    before: Option<RunEnd>,
    prev: &TextSpan,
    current: &TextSpan,
) -> bool {
    !follows_a_larger_run(before, prev) && are_runs_of_two_lines(prev, current)
}

/// Whether two runs of one face and size are two labels drawn across each other:
/// the second begins inside the first's advance, past a seam's kern, on baselines
/// further apart than a script is ever raised (`SCRIPT_SHIFT_EM`) and closer than a
/// line of that type, whose body would not reach the other's. No word's glyphs stand
/// so (ISO 32000-1:2008 §9.4.4 places each run by its own matrix), so they are two
/// words whatever a gap test makes of them. Overlapping by half the shorter one or
/// more they are stacked, as a tightly led wrapped line stands under the last, and
/// the line tests have them.
///
/// Within the seam's kern nothing tells a label from a piece of a word set off its
/// baseline, and they stay as the gap test leaves them. A letter or a digit stands
/// on one side at least: two signs overlapping so are pieces of one tall sign, and a
/// mark over its base is its own cluster, not a label.
pub(crate) fn are_runs_of_two_lines(prev: &TextSpan, current: &TextSpan) -> bool {
    let size = prev.font_size.abs().max(current.font_size.abs()).max(1.0);
    if prev.wmode != 0
        || current.wmode != 0
        || prev.rotation_degrees != current.rotation_degrees
        || !same_face_of(prev, current)
        || (prev.font_size - current.font_size).abs() > 0.1 * size
    {
        return false;
    }
    let (prev_along, prev_across, prev_len) = along_and_across(prev);
    let (along, across, len) = along_and_across(current);
    let gap = along - (prev_along + prev_len);
    if along <= prev_along
        || -gap >= 0.5 * prev_len.min(len)
        || gap >= -crate::document::PdfDocument::MIDWORD_SEAM_MAX_EM * size
        || (prev_across - across).abs() <= crate::utils::SCRIPT_SHIFT_EM.1 * size
        || (prev_across - across).abs() >= size
    {
        return false;
    }
    let (Some(p), Some(c)) = (prev.text.chars().next_back(), current.text.chars().next()) else {
        return false;
    };
    let base = crate::text::script_class::base_before_last(&prev.text);
    !crate::text::script_class::continues_cluster(base, p, c, gap / size)
        && (p.is_alphanumeric() || c.is_alphanumeric())
}

/// [`has_horizontal_gap`], with `run_ltr` set when a run the spans were cut
/// from read left to right.
fn has_horizontal_gap_in(prev: &TextSpan, current: &TextSpan, run_ltr: bool) -> bool {
    // Runs on different writing axes are not comparable along page-x at all.
    // ISO 32000-1:2008 9.4.4: a glyph's displacement is interpreted in text
    // space, so a 90-degree run's `bbox.width` is its advance along a
    // physically vertical axis. Subtracting it from a horizontal run's x gave
    // `72 - (32 + 343.30) = -303.30` for a rotated marginal stamp beside a body
    // line, which read as "no gap" and glued the two together.
    if (prev.rotation_degrees - current.rotation_degrees).abs() > 0.5 {
        return true;
    }
    // A field's value and the text beside it are two words, however close
    // (see `is_widget_span`).
    if crate::document::is_widget_span(prev) != crate::document::is_widget_span(current) {
        return true;
    }
    // Past that guard both runs share one writing frame, so the displayed
    // boxes are comparable and are the only ones that mean anything. For a
    // rotated run the stored `bbox` is transposed — the advance sits in
    // `height` and `width` is just the font size — so a month label and the
    // year beneath it on a chart's rotated axis overlapped along x and read as
    // one word (`Nov07`). `page_bbox` is the identity at rotation 0, so
    // upright text cannot move.
    let prev_box = prev.page_bbox();
    let curr_box = current.page_bbox();
    let font_size = prev.font_size.max(current.font_size).max(1.0);
    let prev_end_x = prev_box.x + prev_box.width;
    let gap = curr_box.x - prev_end_x;
    let threshold = word_space_bar_between(prev, current, SeamEm::Larger);
    // Sub-em gaps are inter-glyph kerning — no space needed.  ANY gap
    // larger than that, including gaps >5 em (column boundaries on
    // wide tables), must result in a
    // space.  The previous `gap < 5 em` upper bound made the caller
    // concatenate without separator for huge gaps, gluing tokens like
    // `3.80%` + `4.41%` into `3.80%4.41%` when the rate-table cells
    // sit ~265 pt apart and the table detector wasn't able to capture
    // them as a real grid.
    // A span that ends before the previous one begins cannot be a
    // continuation of it: the two are separated by a reading discontinuity —
    // a new line, a new column, or a re-ordered run on an OCR text layer
    // whose baselines jitter enough to scramble the row grouping. Treating
    // that as "no gap" concatenated tokens that were never adjacent, so
    // `It is the` came out as `theisIt`. Only a *complete* backward step
    // counts: a small negative gap is glyph overlap (accent composition, an
    // over-wide advance estimate) and must stay unseparated.
    //
    // The premise holds only for a left-to-right run. In Arabic, Hebrew and
    // the other right-to-left scripts a continuation steps *leftward* by
    // definition, so every glyph pair in a right-to-left word satisfies the
    // test and the word is split into single letters. Word-final forms often
    // carry a zero advance here as well, which makes the apparent step even
    // larger. So the rule is scoped to runs with no right-to-left character on
    // either side; a right-to-left run falls back to the plain gap test, which
    // is what separated its words correctly before.
    // A *large* backward jump is a discontinuity even when the two boxes still
    // overlap. Requiring a complete step missed the case where a second
    // overlaid layer, or a run re-ordered on an OCR text layer, starts well to
    // the left of where the previous run ended but stretches past its start:
    // "…Labeling Technologies" ending at 396.07 followed by a run beginning at
    // 205.31 is a gap of −190.76 pt, and the two were concatenated as
    // "TechnologiesA Guide". The bound mirrors the one `extract_text` uses for
    // the same judgement (twenty ems), which is far outside the range of the
    // glyph overlap this rule exists to tolerate.
    let backward_em = prev.font_size.max(current.font_size).max(6.0) * 20.0;
    //
    // Carrying no right-to-left character does not establish that a run is
    // left-to-right, because digits and their separators establish no direction
    // at all. A Persian form's `1403/09/19` is drawn right-to-left like the
    // words around it, but `19`, `/` and `09` hold no strong character of
    // either script, so a guard keyed on right-to-left characters never sees
    // them and the rule split every date, percentage and section number it met:
    // `19 / 09 /1403`, `50 %`, `5 2`.
    //
    // The test needs positive evidence rather than the absence of contrary
    // evidence, so it applies only where some strong left-to-right character is
    // present and no right-to-left one is.
    // Where the previous run's glyph widths are known (§9.4.4 puts its end
    // exactly), a run that starts further back than that run's last glyph,
    // by more than half an em, and begins with a letter or a digit is drawn
    // over it — a chart's labels colliding — not the next letters of its
    // word. An accent or a script set back over its base begins with no
    // letter, and the composition pass has taken spacing accents already.
    // Upright runs only: a turned run's page box spans its height across
    // the page's x, so page x says nothing of where along its line it is.
    // On one baseline only: a run starting back on a later line is the
    // next line (a hyphenated word's tail, a date under a line), not one
    // drawn over this run.
    let overdrawn = prev.rotation_degrees == 0.0
        && current.rotation_degrees == 0.0
        && (prev_box.y - curr_box.y).abs() <= 0.25 * font_size
        && prev.char_widths.len() == prev.text.chars().count()
        && prev
            .char_widths
            .last()
            .is_some_and(|&last| gap < -(last.abs() + 0.5 * font_size))
        && current
            .text
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric);
    // A run set wholly back of the previous one on its baseline, more than
    // a word space clear of it, is apart from it whatever the direction its
    // characters set: figures and signs set none, and a chart's figures a
    // column apart, drawn right to left, are two words. No glyph of one
    // word lies a word space from the next, so a run within a word does not
    // part, and the pieces of a right-to-left date or number stand closer
    // than a space. Runs of a right-to-left script keep the plain gap test
    // (their glyphs may carry no advance, and a word steps leftward), as
    // do runs of no width, whose ends are not known.
    let parted_backward = curr_box.x + curr_box.width <= prev_box.x
        && prev_box.x - (curr_box.x + curr_box.width) > threshold
        && prev_box.width > 0.0
        && curr_box.width > 0.0
        && (prev_box.y - curr_box.y).abs() <= 0.25 * font_size
        && !prev.text.chars().any(is_rtl_char)
        && !current.text.chars().any(is_rtl_char);
    let steps_backward = parted_backward
        || (curr_box.x + curr_box.width <= prev_box.x || gap < -backward_em || overdrawn)
            && !prev.text.chars().any(is_rtl_char)
            && !current.text.chars().any(is_rtl_char)
            && (run_ltr
                || prev.text.chars().any(is_strong_ltr_char)
                || current.text.chars().any(is_strong_ltr_char));
    if gap <= threshold && !steps_backward {
        return false;
    }

    // The same two rules `extract_text` applies (`should_insert_space`):
    // inside a grapheme cluster or syllable there is no word break, and
    // between characters of text written without spaces between words — or a
    // full-width or mathematical operator set among them — a gap is spacing
    // unless it is most of a full-width cell (`UNSPACED_SEPARATION_EM`).
    let prev_last = prev.text.chars().next_back();
    let curr_first = current.text.chars().next();
    if let (Some(p), Some(c)) = (prev_last, curr_first) {
        let base = crate::text::script_class::base_before_last(&prev.text);
        if crate::text::script_class::continues_cluster(base, p, c, gap / font_size) {
            return false;
        }
        // Such text runs along one baseline: two runs of it whose baselines
        // stand most of a line apart — a table cell centred beside the
        // first line of its neighbour — are two pieces however close.
        let spaceless = crate::text::script_class::is_spaceless_script_char;
        let one_baseline = (prev_box.y - curr_box.y).abs() <= font_size * 0.5;
        if (spaceless(p) || is_fullwidth_or_math_op(p))
            && (spaceless(c) || is_fullwidth_or_math_op(c))
            && (spaceless(p) || spaceless(c))
            && one_baseline
            && gap <= font_size * crate::text::script_class::UNSPACED_SEPARATION_EM
        {
            return false;
        }
    }

    true
}

/// Does `current` continue the vertical-writing column `prev` ends?
///
/// In writing mode 1 (ISO 32000-1 §9.7.4.3) a line runs down the page, so
/// the next glyph of a word sits directly below the last, in the same column.
/// Every converter treats a change of baseline as a new line and separates
/// it; for vertical text that put a space between every glyph a producer
/// shows on its own (`日 本 語`).
pub(crate) fn continues_vertical_column(prev: &TextSpan, current: &TextSpan) -> bool {
    if prev.wmode != 1 || current.wmode != 1 {
        return false;
    }
    let size = prev.font_size.max(current.font_size).max(1.0);
    let centre = |s: &TextSpan| s.bbox.x + s.bbox.width / 2.0;
    let same_column = (centre(prev) - centre(current)).abs() < size * 0.5;
    let gap = prev.bbox.y - (current.bbox.y + current.bbox.height);
    same_column && gap > -size * 0.25 && gap < size * 0.5
}

/// Two spans a table cell renders one after the other need a separator when
/// they are not on the same line, whatever their horizontal relationship.
///
/// The cell renderers asked only `has_horizontal_gap`, which compares x. A
/// cell that stacks its members vertically — a CAD sheet's contour labels, a
/// wrapped sentence — has consecutive spans at nearly the same x and different
/// y, so that test found no gap and ran them together, inventing words the
/// page never draws (`128` above `126` became `128126`). The paragraph path
/// has always inserted a separator between lines; the cell path had no
/// equivalent.
///
/// The 0.5 × font-size threshold is the same line test used throughout.
pub(crate) fn spans_are_stacked(prev: &TextSpan, current: &TextSpan) -> bool {
    let font_size = prev.font_size.max(current.font_size).max(1.0);
    line_separation_y(prev, current) >= font_size * 0.5
}

/// Does a line ending and the run beneath it form a hyphenated wrap that must
/// be closed?
///
/// Two markers do this job. U+00AD is the one ISO 32000-1:2008 §14.8.2.2.3
/// names — a break offered *inside* a word — and an ordinary hyphen is what a
/// typesetter leaves at a line end when it breaks one. Both mean the same
/// thing to a reader and neither is content.
///
/// The distinction the shared rule already draws, and the reason a fix cannot
/// simply delete every hyphen at a line end: a **lowercase** tail continues a
/// wrapped word, while a capital marks a proper-noun compound that keeps its
/// hyphen (`co-` / `Worker` is not `coWorker`). U+00AD carries no such
/// ambiguity — it is only ever a wrap — so it accepts either case, exactly as
/// `converters::whitespace::dehyphenate_line_breaks` does for the text
/// surface.
///
/// Geometry, not string shape, is what says a line ended here, and it is gone
/// once the output is a string — which is why this lives at assembly rather
/// than in a pass over the result.
/// What to do with the hyphen or soft hyphen at a closing wrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WrapClose {
    /// Strip this many bytes from the end of the line — the marker — and join.
    StripMarker(usize),
    /// Join, but **keep** the hyphen: it belongs to the word.
    KeepHyphen,
}

/// Marks a compound `hyphenated_words_drawn_mid_line` met more than once.
const COMPOUND_DRAWN_AGAIN_PREFIX: &str = "\u{1}a:";

/// Marks a standalone word among the compounds of `hyphenated_words_drawn_mid_line`.
const STANDALONE_WORD_PREFIX: &str = "\u{1}w:";

/// Marks two neighbouring parts of a longer compound the document draws
/// mid-line (`garden-state` of `store-garden-state`).
const COMPOUND_PAIR_PREFIX: &str = "\u{1}p:";

/// How far, as a share of the larger size, the run read after a line that
/// ends on a wrap hyphen may differ in size from the hyphenated run and still
/// continue its word. A word wraps in its own size; a margin note or a
/// figure's label is set a fifth smaller or more.
pub(crate) const WRAP_SIZE_SLACK: f32 = 0.15;

/// Whether `text` is a number alone (ASCII digits, blank around them): the
/// shape the de-hyphenator sets aside between a wrap's halves, and a margin's
/// line number.
pub(crate) fn is_lone_number(text: &str) -> bool {
    let t = text.trim();
    !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
}

/// Whether the run read after `prev`, a line's last run ending on a wrap
/// hyphen, is set in another size and so continues no word: a word wraps in
/// its own size, and a run [`WRAP_SIZE_SLACK`] off it is a note in the margin
/// beside the next line or a figure's label. `span` is the next run; `rest`
/// the runs read after it. A number alone in the margin between the halves —
/// a line or page number left of the next run or right of the broken line —
/// is set aside by the de-hyphenator, so the run measured is the next one
/// with ink; a number inside the column (a note's marker opening a note's
/// line) is measured itself. An OCR layer's sizes are estimates (`Tr` 3 or 7,
/// §9.3.6) and are not compared. Layout heuristic.
pub(crate) fn wrap_run_of_another_size<'a>(
    prev: &TextSpan,
    span: &'a TextSpan,
    rest: impl IntoIterator<Item = &'a TextSpan>,
) -> bool {
    if !prev.text.trim_end().ends_with('-') {
        return false;
    }
    let measured = if is_lone_number(&span.text) {
        rest.into_iter()
            .find(|s| !s.text.trim().is_empty())
            .filter(|next| {
                let margin = 0.5 * next.font_size.max(prev.font_size).max(1.0);
                span.bbox.x + span.bbox.width < next.bbox.x - margin
                    || span.bbox.x > prev.bbox.x + prev.bbox.width + margin
            })
            .unwrap_or(span)
    } else {
        span
    };
    let estimated = |s: &TextSpan| matches!(s.render_mode, 3 | 7);
    !estimated(prev)
        && !estimated(measured)
        && !measured.text.trim().is_empty()
        && (measured.font_size - prev.font_size).abs()
            > WRAP_SIZE_SLACK * measured.font_size.max(prev.font_size)
}

/// Whether `prev` ends in a space that `span`, on its baseline, is drawn over:
/// it starts more than half that space back inside `prev`'s advance, so the
/// space opened no gap on the page (§9.4.4: the next run was drawn over its
/// advance) and parts nothing — two subsets of one face, a value `5k ` and its
/// unit `Ω`. Only for a short run (within an em and a half of its start: past
/// that the overlap is an inflated width table's) whose advances come from a
/// real width table (three distinct advances or more; a missing `/Widths`
/// gives every glyph one advance and overlaps runs that do not meet). Layout
/// heuristic.
pub(crate) fn trailing_space_drawn_over(prev: &TextSpan, span: &TextSpan) -> bool {
    let fs = prev.font_size.max(span.font_size);
    if !(span.bbox.x > prev.bbox.x
        && span.bbox.x - prev.bbox.x <= 1.5 * fs
        && (prev.bbox.y - span.bbox.y).abs() < 2.0f32.min(0.5 * prev.font_size.min(span.font_size))
        && prev.text.ends_with(' ')
        && !prev.text.ends_with("  ")
        && !span.text.starts_with(char::is_whitespace)
        && has_proportional_advances(prev))
    {
        return false;
    }
    let space = (prev.char_widths.len() == prev.text.chars().count())
        .then(|| prev.char_widths.last().copied())
        .flatten()
        .filter(|w| *w > 0.0)
        .unwrap_or(0.25 * prev.font_size);
    // An invisible text layer's word pieces (an OCR layer, render mode 3 or
    // 7, its boxes estimated) drawn back into the previous piece's letters:
    // the pieces are one word (`Le ` + `ad`), whatever the fonts. Drawn text keeps the rule below: a
    // label or a large initial set against the next word is its own word.
    let invisible = |s: &TextSpan| matches!(s.render_mode, 3 | 7);
    // Letters on both sides of the seam: a rule of underscores drawn after a
    // word is a field, not the word's rest.
    let letters_meet = prev.text.trim_end().ends_with(char::is_alphabetic)
        && span.text.starts_with(char::is_alphabetic);
    // Only drawn back into the letters: a piece starting past the last
    // letter's ink, however little, follows the space the layer itself
    // wrote (§14.8.2.5), and a scanner's layer that starts every word a
    // little early over the space before it keeps its words apart.
    let into_the_ink = span.bbox.x < prev.bbox.x + prev.bbox.width - space - 0.05 * fs;
    let ocr_pieces = invisible(prev) && invisible(span) && letters_meet && into_the_ink;
    span.bbox.x - (prev.bbox.x + prev.bbox.width) < -0.5 * space
        && !starts_a_word_space_past_the_ink(prev, span)
        // Two subsets of one face (the value's and its unit's): a space
        // drawn and then overdrawn by the same font's next word is that
        // font's own word boundary (§14.8.2.5), and a change of face (roman
        // to italic, a serif to a sans) is a word boundary in running text;
        // both keep the space however the runs were placed.
        && (ocr_pieces
            || prev.font_name != span.font_name
                && face_of(&prev.font_name) == face_of(&span.font_name))
}

/// Whether `span` starts a word space (a fifth of an em) or more past the
/// last inked glyph of `prev`, a run ending in a space: the space stands
/// there, however far its advance reaches. A space widened by word spacing
/// reaches over the next word (`to ` then `the`), while a unit drawn against
/// a value's last glyph (`5k ` then `Ω`) starts at its ink. Measured by the
/// run's own advances; without them nothing is known past the box.
pub(crate) fn starts_a_word_space_past_the_ink(prev: &TextSpan, span: &TextSpan) -> bool {
    let n = prev.text.chars().count();
    if prev.char_widths.len() != n {
        return false;
    }
    let trailing = prev
        .text
        .chars()
        .rev()
        .take_while(|c| c.is_whitespace())
        .count();
    let ink: f32 = prev.char_widths[..n - trailing].iter().sum();
    let ink_end = prev.bbox.x + ink;
    ink_end.is_finite() && span.bbox.x - ink_end >= 0.2 * prev.font_size.max(span.font_size)
}

/// Whether `span`'s per-glyph advances come from a real width table: three
/// distinct advances or more. A missing `/Widths` falls back to one advance
/// for every glyph, and a coarse table to two.
pub(crate) fn has_proportional_advances(span: &TextSpan) -> bool {
    let mut distinct: Vec<i32> = Vec::with_capacity(3);
    for w in span.char_widths.iter().map(|w| (w * 100.0).round() as i32) {
        if !distinct.contains(&w) {
            distinct.push(w);
            if distinct.len() >= 3 {
                return true;
            }
        }
    }
    false
}

/// Whether `span` is a blank run lying within the run of ink `prev` on its
/// line. Drawn under that run's glyphs it opens no gap where it stands; read
/// after the run, it put a space into the word the next run goes on with
/// (`e` + ` ` + `ffort`). One reaching over the run's last glyph lies under
/// it only when `next`, the run read after the blank, goes on from the ink's
/// end on its baseline (`Vasudev` + ` ` + `an`); with nothing after it on
/// the line it is the word space at the line's end, and dropped it glued the
/// line's last word to the next line's first. Layout heuristic.
pub(crate) fn blank_run_lies_under(
    prev: &TextSpan,
    span: &TextSpan,
    next: Option<&TextSpan>,
) -> bool {
    let fs = prev.font_size.max(1.0);
    let ink_end = prev.bbox.x + prev.bbox.width;
    let within = !span.text.is_empty()
        && span.text.trim().is_empty()
        && !prev.text.trim().is_empty()
        && prev.rotation_degrees == 0.0
        && span.rotation_degrees == 0.0
        && prev.bbox.x < span.bbox.x
        && span.bbox.x + span.bbox.width <= ink_end
        && (prev.bbox.y - span.bbox.y).abs() < 0.5 * fs;
    if !within {
        return false;
    }
    let last_glyph = (prev.char_widths.len() == prev.text.chars().count())
        .then(|| prev.char_widths.last().copied())
        .flatten()
        .filter(|w| *w > 0.0)
        .unwrap_or(0.5 * fs);
    // Ink of the run itself after the blank.
    if span.bbox.x + span.bbox.width <= ink_end - last_glyph {
        return true;
    }
    // The next run goes on from the ink's end on its baseline: a word's rest,
    // or a second blank that is the word space itself (`e` drawn with one
    // blank over it and one after it: one space, not two). A word's rest
    // meets the ink; a run starting a gap past it (a tenth of an em or
    // more) is the next word, and the blank drawn before it is the space
    // between them, however small that blank is drawn.
    next.is_some_and(|n| {
        n.rotation_degrees == 0.0
            && (n.bbox.y - prev.bbox.y).abs() < 0.5 * fs
            && n.bbox.x >= span.bbox.x
            && n.bbox.x < ink_end + 0.1 * fs
    })
}

/// Is `word` part of an address — a URL or a path — whose hyphens are the
/// address's own, never a typesetter's word division?
///
/// A single slash between two plain words does not make one: words joined by
/// a slash (`input/output`, `handheld/desktop`) are prose, and a wrap inside
/// their last word is the typesetter's like any other. An address names its
/// scheme (`https://`), opens with `www.`, `/`, `./`, `../` or `~/`, puts a
/// host before its first slash — a dotted name whose labels are not single
/// letters (`example.org/`, not `e.g./`) — or is path-shaped: two slashes or
/// more, or a part holding an underscore or a digit (`docs/v2/`,
/// `src/main_loop/`). Layout heuristic on the word's own characters.
pub(crate) fn word_is_an_address(word: &str) -> bool {
    if word.contains("://") || word.starts_with("www.") {
        return true;
    }
    let word = word.trim_start_matches(|c: char| !c.is_alphanumeric() && !"/.~".contains(c));
    if ["/", "./", "../", "~/"].iter().any(|p| word.starts_with(p)) {
        return true;
    }
    let Some((host, _)) = word.split_once('/') else {
        return false;
    };
    if word.matches('/').count() >= 2
        || word
            .split('/')
            .any(|p| p.contains('_') || p.chars().any(|c| c.is_ascii_digit()))
    {
        return true;
    }
    // A host: a label longer than one letter on each side of a dot
    // (`example.org`); `e.g.` and `U.S.` are abbreviations.
    let labels: Vec<&str> = host.split('.').collect();
    labels.windows(2).any(|w| {
        w[0].chars().filter(|c| c.is_alphanumeric()).count() >= 2
            && w[1].chars().filter(|c| c.is_alphanumeric()).count() >= 2
    })
}

/// Add to `into` every hyphenated word the spans draw with the hyphen inside
/// one line: the document's own spelling of its compounds.
///
/// Only a span one line tall counts. A line-end hyphen cannot fall inside such
/// a span, so its `x-y` tokens are drawn with the hyphen mid-line — evidence
/// span assembly cannot manufacture by joining a wrap, which is what made a
/// page-level oracle over assembled text vouch for its own output.
/// Is `word` one the document draws whole, inside a line?
fn standalone_word_attested(attested: &std::collections::HashSet<String>, word: &str) -> bool {
    attested.contains(&format!("{STANDALONE_WORD_PREFIX}{}", word.to_lowercase()))
}

/// The widest gap between two words of one run that is still a word space,
/// in ems. A justified line's word spaces, widened by `Tw` (ISO 32000-1:2008
/// §9.3.3), stay under it; a column gutter a run was joined across does not.
const MAX_WORD_SPACE_EM: f32 = 1.0;

/// The width of each gap between the words of `span`, in user-space points:
/// entry `k` is the white space between word `k` and word `k + 1`, as
/// `split_whitespace` counts words. `None` when the run carries no width
/// for each of its characters.
fn word_gap_widths(span: &TextSpan) -> Option<Vec<f32>> {
    if span.char_widths.len() != span.text.chars().count() {
        return None;
    }
    let mut gaps = Vec::new();
    let mut gap = 0.0f32;
    let mut in_word = false;
    let mut seen_word = false;
    for (c, w) in span.text.chars().zip(&span.char_widths) {
        if c.is_whitespace() {
            if in_word {
                gap = 0.0;
                in_word = false;
            }
            gap += w;
        } else {
            if !in_word && seen_word {
                gaps.push(gap);
            }
            in_word = true;
            seen_word = true;
        }
    }
    Some(gaps)
}

pub(crate) fn hyphenated_words_drawn_mid_line<'a>(
    spans: impl IntoIterator<Item = &'a TextSpan>,
    into: &mut std::collections::HashSet<String>,
) {
    for span in spans {
        if span.rotation_degrees.abs() > 0.5 || span.font_size <= 0.0 {
            continue;
        }
        if span.bbox.height > span.font_size * 1.6 {
            continue;
        }
        let token_count = span.text.split_whitespace().count();
        // Only a word inside the run asks for the gap before it, and a run of
        // two words has none inside.
        if token_count < 3 && !span.text.contains('-') {
            continue;
        }
        let gaps = word_gap_widths(span);
        for (k, token) in span.text.split_whitespace().enumerate() {
            let t = token.trim_matches(|c: char| !c.is_alphanumeric());
            if !t.contains('-') {
                // A word drawn whole inside a line is evidence of how the
                // document spells it; kept in the same set under a prefix no
                // hyphenated word carries. The first and last word of a run
                // may be half of a wrapped word and are not taken, and nor is
                // a word after a gap wider than a word space: a run that took
                // in the next column's line across the gutter begins a line
                // there, so its word after the gap may be the tail of a word
                // the column divided. The word before the gap ends a line,
                // and is whole unless it ends in the hyphen, which no word
                // taken here does.
                let inside = k > 0
                    && k + 1 < token_count
                    && gaps
                        .as_ref()
                        .is_none_or(|g| g[k - 1] <= MAX_WORD_SPACE_EM * span.font_size);
                if inside && t.chars().count() >= 3 && t.chars().all(char::is_alphabetic) {
                    into.insert(format!("{STANDALONE_WORD_PREFIX}{}", t.to_lowercase()));
                }
                continue;
            }
            // Every hyphen joins two word characters: `x-y`, `out-of-scope`.
            let chars: Vec<char> = t.chars().collect();
            let joined = chars.iter().enumerate().all(|(i, &c)| {
                c != '-'
                    || (i > 0
                        && i + 1 < chars.len()
                        && chars[i - 1].is_alphanumeric()
                        && chars[i + 1].is_alphanumeric())
            });
            if joined {
                let word = t.to_lowercase();
                // Each pair of neighbouring parts of a longer compound is
                // drawn with its hyphen too: a wrap of `fetch-garden-` /
                // `state` beside a drawn `store-garden-state` keeps it.
                let parts: Vec<&str> = word.split('-').collect();
                if parts.len() > 2 {
                    for pair in parts.windows(2) {
                        into.insert(format!("{COMPOUND_PAIR_PREFIX}{}-{}", pair[0], pair[1]));
                    }
                }
                if into.contains(&word) {
                    into.insert(format!("{COMPOUND_DRAWN_AGAIN_PREFIX}{word}"));
                } else {
                    into.insert(word);
                }
            }
        }
    }
}

/// Marks, in the document vocabulary, that the document divides a word at a
/// line-end U+002D; see [`division_candidates`].
pub(crate) const DIVIDES_WORDS_AT_A_HYPHEN: &str = "\u{1}divides-at-hyphen";

/// The document vocabulary read from every page's raw spans: the words
/// [`hyphenated_words_drawn_mid_line`] records, and the
/// [`DIVIDES_WORDS_AT_A_HYPHEN`] mark when [`division_candidates`]
/// finds a word divided at a line-end hyphen. The mark needs every page's
/// words first, so the pages are read twice.
pub(crate) fn document_vocabulary<'a>(
    pages: impl Iterator<Item = &'a [TextSpan]> + Clone,
) -> std::collections::HashSet<String> {
    let mut vocabulary = DocumentVocabulary::default();
    for spans in pages {
        vocabulary.add_page(spans);
    }
    vocabulary.finish()
}

/// [`document_vocabulary`] built one page at a time, so a caller need not
/// hold every page's spans at once. Each page adds its words and the
/// candidate word divisions its line-end hyphens offer (which depend on the
/// page alone); [`DocumentVocabulary::finish`] then tests those candidates
/// against the words of every page — the result
/// [`document_vocabulary`] gives over the same pages.
#[derive(Default)]
pub(crate) struct DocumentVocabulary {
    words: std::collections::HashSet<String>,
    /// Each distinct candidate once: only whether any of them divides an
    /// attested word matters, not which page offered it. Bounded by
    /// [`MAX_VOCABULARY_DIVISIONS`] and [`MAX_VOCABULARY_DIVISION_BYTES`].
    divisions: std::collections::HashSet<Box<[u8]>>,
    /// Bytes of text the kept candidates hold.
    division_bytes: usize,
}

/// Distinct candidate divisions a document keeps until every page's words
/// are known. A page's own search is bounded ([`MAX_DIVISION_PAIRS_PER_PAGE`],
/// [`MAX_DIVISION_BYTES_PER_PAGE`]); this bounds what the pages leave behind,
/// so a document of many pages built to offer many pairs cannot hold more
/// than a fixed amount. Past it no more are kept: a candidate not kept is
/// read as no division, as a page past its own bound already is.
const MAX_VOCABULARY_DIVISIONS: usize = 65_536;

/// Bytes of text the kept candidate divisions may hold; see
/// [`MAX_VOCABULARY_DIVISIONS`].
const MAX_VOCABULARY_DIVISION_BYTES: usize = 8 << 20;

/// A candidate division as one allocation: the length of its head, then its
/// head and tail. A long document holds tens of thousands of them until every
/// page is read, and only asks of each whether it divides a word.
fn division_key(head: &str, tail: &str) -> Box<[u8]> {
    let mut key = Vec::with_capacity(4 + head.len() + tail.len());
    key.extend_from_slice(&(head.len() as u32).to_le_bytes());
    key.extend_from_slice(head.as_bytes());
    key.extend_from_slice(tail.as_bytes());
    key.into_boxed_slice()
}

/// The head and tail of a [`division_key`].
fn division_of_key(key: &[u8]) -> (&str, &str) {
    let (len, text) = key.split_at(4);
    let head_len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
    let (head, tail) = text.split_at(head_len);
    (
        std::str::from_utf8(head).expect("made from a str"),
        std::str::from_utf8(tail).expect("made from a str"),
    )
}

/// What one page offers a [`DocumentVocabulary`]: its words and its
/// candidate divisions, read from the page alone, so that pages can be read
/// apart (on other threads) and added in page order.
pub(crate) struct PageVocabulary {
    words: std::collections::HashSet<String>,
    divisions: Vec<(String, String)>,
}

impl PageVocabulary {
    /// Read one page's words and candidate divisions.
    pub(crate) fn of(spans: &[TextSpan]) -> Self {
        let mut words = std::collections::HashSet::new();
        hyphenated_words_drawn_mid_line(spans.iter(), &mut words);
        words_drawn_alone_mid_line(spans, &mut words);
        Self {
            words,
            divisions: division_candidates(spans),
        }
    }
}

impl DocumentVocabulary {
    /// Read one page, in page order.
    pub(crate) fn add_page(&mut self, spans: &[TextSpan]) {
        self.add_read_page(PageVocabulary::of(spans));
    }

    /// Add one page read by [`PageVocabulary::of`], in page order: the
    /// result is that of [`Self::add_page`] over the same page.
    pub(crate) fn add_read_page(&mut self, page: PageVocabulary) {
        #[expect(
            clippy::iter_over_hash_type,
            reason = "each word is checked against the earlier pages' words alone"
        )]
        for word in page.words {
            // A hyphenated word an earlier page drew too is drawn again, as
            // `hyphenated_words_drawn_mid_line` marks it reading both pages.
            if !word.starts_with('\u{1}') && self.words.contains(&word) {
                self.words
                    .insert(format!("{COMPOUND_DRAWN_AGAIN_PREFIX}{word}"));
            }
            self.words.insert(word);
        }
        for (head, tail) in page.divisions {
            if self.divisions.len() >= MAX_VOCABULARY_DIVISIONS
                || self.division_bytes + head.len() + tail.len() > MAX_VOCABULARY_DIVISION_BYTES
            {
                break;
            }
            // The words only grow: a candidate whose hyphenated spelling is
            // already drawn can never divide a word, so it is not kept.
            if self.words.contains(&format!("{head}-{tail}")) {
                continue;
            }
            let bytes = head.len() + tail.len();
            if self.divisions.insert(division_key(&head, &tail)) {
                self.division_bytes += bytes;
            }
        }
    }

    /// The vocabulary, with [`DIVIDES_WORDS_AT_A_HYPHEN`] when a page
    /// divides a word the document draws whole.
    pub(crate) fn finish(mut self) -> std::collections::HashSet<String> {
        let divides = self.divisions.iter().any(|key| {
            let (head, tail) = division_of_key(key);
            divides_attested_word(&self.words, head, tail)
        });
        if divides {
            self.words.insert(DIVIDES_WORDS_AT_A_HYPHEN.to_string());
        }
        self.words
    }
}

/// Marks a word drawn as a run of its own with runs either side of it on
/// its line, among the words of [`words_drawn_alone_mid_line`].
const ALONE_MID_LINE_PREFIX: &str = "\u{1}m:";

/// Add to `into` every word drawn as a run of its own, inside a line: a run
/// of one word with another run to its left and to its right on the same
/// line. A producer that draws each word as its own run never puts two in
/// one run, so [`hyphenated_words_drawn_mid_line`] finds none of its words;
/// these are recorded apart and read only by [`division_candidates`].
fn words_drawn_alone_mid_line(spans: &[TextSpan], into: &mut std::collections::HashSet<String>) {
    let mut runs: Vec<&TextSpan> = spans
        .iter()
        .filter(|s| {
            s.rotation_degrees.abs() <= 0.5
                && s.font_size > 0.0
                && s.bbox.y.is_finite()
                && s.bbox.x.is_finite()
                && !s.text.trim().is_empty()
        })
        .collect();
    runs.sort_by(|a, b| a.bbox.y.total_cmp(&b.bbox.y));
    let mut start = 0;
    while start < runs.len() {
        // One line: the runs whose baselines lie within half a font size of
        // the first one's.
        let mut end = start + 1;
        while end < runs.len()
            && runs[end].bbox.y - runs[start].bbox.y < runs[start].font_size * 0.5
        {
            end += 1;
        }
        let mut line = runs[start..end].to_vec();
        line.sort_by(|a, b| a.bbox.x.total_cmp(&b.bbox.x));
        for run in line.iter().skip(1).take(line.len().saturating_sub(2)) {
            let word = run.text.trim();
            if word.chars().all(char::is_alphabetic) {
                into.insert(format!("{ALONE_MID_LINE_PREFIX}{}", word.to_lowercase()));
            }
        }
        start = end;
    }
}

/// How many runs [`division_candidates`] may look at on one page,
/// over all its line-end hyphens: a dense page's hyphens see a few runs each.
const MAX_DIVISION_PAIRS_PER_PAGE: usize = 4 * MAX_SEAM_PAGE_RUNS;

/// How many bytes of text [`division_candidates`] may read on one
/// page, over all its hyphens and the runs each looks at.
const MAX_DIVISION_BYTES_PER_PAGE: usize = 1 << 24;

/// The longest half of a divided word read, in characters. A resource bound,
/// not a rule about words: far above any word of any script, it keeps one
/// run of megabytes from being read once per hyphen.
const MAX_DIVIDED_HALF_CHARS: usize = 256;

/// Does the document divide an ordinary word at a line-end U+002D?
///
/// ISO 32000-1 §14.8.2.2.3 has a Tagged PDF write a word division as
/// U+00AD, so its U+002D is a hard hyphen. Many marked files still divide
/// words with U+002D, and show it: a line ends in a letter and `-`, a run on
/// the next line down opens with a letter of the same script, and the two
/// halves joined make a word the document draws whole inside a line
/// (`tempera-` / `ture` and `temperature`) while it never draws the
/// hyphenated spelling.
///
/// The candidate divisions of one page, in the order they are met: each
/// line-end hyphen's head and every continuation one line below it, under
/// the page's work bounds. Whether a candidate divides a word is read
/// against the whole document's words by [`divides_attested_word`].
fn division_candidates(spans: &[TextSpan]) -> Vec<(String, String)> {
    let mut candidates = Vec::new();
    // Runs by height, so each hyphen looks only at the runs a line below it.
    // Each run's text is trimmed once here: a run of megabytes of spaces is
    // then not trimmed again for every hyphen whose window holds it.
    let mut by_height: Vec<(&TextSpan, &str)> = spans
        .iter()
        .filter(|s| s.rotation_degrees.abs() <= 0.5 && s.bbox.y.is_finite())
        .map(|s| (s, s.text.trim_start()))
        .collect();
    by_height.sort_by(|a, b| a.0.bbox.y.total_cmp(&b.0.bbox.y));
    // A page built to put every run in every hyphen's window costs runs × runs;
    // the runs looked at are bounded per page, which ends the page's search.
    let mut budget = MAX_DIVISION_PAIRS_PER_PAGE;
    let mut bytes = MAX_DIVISION_BYTES_PER_PAGE;
    for (i, line) in spans.iter().enumerate() {
        if line.rotation_degrees.abs() > 0.5 || line.font_size <= 0.0 {
            continue;
        }
        let Some(mut before) = line.text.trim_end().strip_suffix('-') else {
            continue;
        };
        // A producer may draw the hyphen as a run of its own; the word it
        // ends is then the run before it, on the same line.
        if before.trim().is_empty() {
            match i.checked_sub(1).map(|k| &spans[k]) {
                Some(prev) if !spans_are_stacked(prev, line) => before = prev.text.trim_end(),
                _ => continue,
            }
        }
        let Some(last) = before.chars().next_back() else {
            continue;
        };
        let head: Vec<char> = before
            .chars()
            .rev()
            .take_while(|c| c.is_alphabetic())
            .take(MAX_DIVIDED_HALF_CHARS + 1)
            .collect();
        if head.is_empty() || head.len() > MAX_DIVIDED_HALF_CHARS {
            continue;
        }
        let head: String = head.into_iter().rev().collect();
        // The continuation is a run on the next line down. Drawing order does
        // not say which: columns, form fields and OCR layers draw the other
        // column's line, or a field beside it, next. Any run one line below
        // that completes a word the document draws whole is the evidence.
        let lowest = line.bbox.y - line.font_size * 2.5;
        let highest = line.bbox.y - line.font_size * 0.5;
        let from = by_height.partition_point(|(s, _)| s.bbox.y < lowest);
        let to = by_height.partition_point(|(s, _)| s.bbox.y <= highest);
        let window = &by_height[from..to.max(from)];
        if window.len() > budget {
            return candidates;
        }
        budget -= window.len();
        let head = head.to_lowercase();
        for &(_, text) in window {
            // Each pair reads the head and at most a half's length of the run.
            let cost = head.len() + MAX_DIVIDED_HALF_CHARS * 4;
            if cost > bytes {
                continue;
            }
            bytes -= cost;
            let Some(first) = text.chars().next() else {
                continue;
            };
            if !wraps_one_word(last, first) {
                continue;
            }
            let tail: String = text
                .chars()
                .take_while(|c| c.is_alphabetic())
                .take(MAX_DIVIDED_HALF_CHARS + 1)
                .collect();
            if tail.chars().count() > MAX_DIVIDED_HALF_CHARS {
                continue;
            }
            candidates.push((head.clone(), tail.to_lowercase()));
        }
    }
    candidates
}

/// Does `head` + `tail` make a word the document draws whole (on its own, or
/// as a run of its own mid-line) while it never draws `head-tail`?
fn divides_attested_word(
    words: &std::collections::HashSet<String>,
    head: &str,
    tail: &str,
) -> bool {
    let whole = format!("{head}{tail}");
    (standalone_word_attested(words, &whole)
        || words.contains(&format!("{ALONE_MID_LINE_PREFIX}{whole}")))
        && !words.contains(&format!("{head}-{tail}"))
}

/// The word a line-end hyphen would form with the hyphen kept: the last word
/// of `before` (the line without its hyphen), a hyphen, and the first word of
/// `next`, lowercased — the key [`hyphenated_words_drawn_mid_line`] records.
pub(crate) fn wrapped_compound(before: &str, next: &str) -> Option<String> {
    let head = before
        .rsplit(char::is_whitespace)
        .next()?
        .trim_start_matches(|c: char| !c.is_alphanumeric());
    let tail = next
        .trim_start()
        .split(char::is_whitespace)
        .next()?
        .trim_end_matches(|c: char| !c.is_alphanumeric());
    (!head.is_empty() && !tail.is_empty()).then(|| format!("{head}-{tail}").to_lowercase())
}

/// Does the document draw the compound broken at this line-end hyphen with its
/// hyphen mid-line, and not also as one word? A word drawn whole outweighs one
/// hyphenated sighting of it: one slip of the printer's would otherwise put its
/// hyphen into every wrap of a common word. A compound drawn again and again is
/// no slip, whatever one sighting of the letters run together says.
pub(crate) fn compound_attested_at_wrap(
    before: &str,
    next: &str,
    attested: &std::collections::HashSet<String>,
) -> bool {
    wrapped_compound(before, next).is_some_and(|compound| {
        if !attested.contains(&compound) {
            // The wrap's last two parts drawn inside a longer compound.
            let pair = compound
                .rsplit_once('-')
                .and_then(|(head, tail)| Some((head.rsplit('-').next()?, tail)))
                .map(|(last, tail)| format!("{COMPOUND_PAIR_PREFIX}{last}-{tail}"));
            // A word the document draws whole still outweighs it.
            return compound.rsplit_once('-').is_some_and(|(head, tail)| {
                let last = head.rsplit('-').next().unwrap_or(head);
                let whole = format!("{last}{tail}");
                pair.as_ref().is_some_and(|p| attested.contains(p))
                    && !standalone_word_attested(attested, &whole)
                    && !attested.contains(&whole)
            });
        }
        if attested.contains(&format!("{COMPOUND_DRAWN_AGAIN_PREFIX}{compound}")) {
            return true;
        }
        // The wrap's own hyphen is the last: one inside the head is the word's.
        !compound.rsplit_once('-').is_some_and(|(head, tail)| {
            let whole = format!("{head}{tail}");
            standalone_word_attested(attested, &whole) || attested.contains(&whole)
        })
    })
}

/// How many runs a page may have for [`column_seam`] to look for a column's
/// foot and head. Well above a dense two-column page; it bounds the work of a
/// page built to make every line a candidate seam.
const MAX_SEAM_PAGE_RUNS: usize = 8000;

/// Does the run `next` continue a word `prev` broke at the foot of a column,
/// at the head of the next column?
///
/// A wrap inside a column drops about one line and returns left. One across a
/// column break does neither: the continuation stands more than two lines
/// higher and starts right of where `prev` began. That alone is also true of
/// a table cell, a form field or a side column read next, so the seam must
/// also be a column's foot and a column's head: no run of the `page` lies
/// below `prev` across its width, and none above `next` across its width.
/// Whether a word was broken there at all is still decided by the line
/// itself — a word hyphen and a lowercase continuation (see
/// [`hyphenated_wrap_len`]).
pub(crate) fn column_seam<'a, I>(prev: &TextSpan, next: &TextSpan, em: f32, page: I) -> bool
where
    I: IntoIterator<Item = &'a TextSpan>,
    I::IntoIter: Clone,
{
    let rise = next.bbox.y - prev.bbox.y;
    if rise <= em * 2.0 || next.bbox.x <= prev.bbox.x + prev.bbox.width - em {
        return false;
    }
    // Each question reads the whole page, and a page may ask it once per
    // hyphenated line; past this many runs the seam is left unjoined rather
    // than pay a square of the page.
    let page = page.into_iter();
    if page.clone().take(MAX_SEAM_PAGE_RUNS + 1).count() > MAX_SEAM_PAGE_RUNS {
        return false;
    }
    let overlaps = |a: &TextSpan, b: &TextSpan| {
        a.bbox.x < b.bbox.x + b.bbox.width && b.bbox.x < a.bbox.x + a.bbox.width
    };
    !page.into_iter().any(|s| {
        !s.text.trim().is_empty()
            && ((s.bbox.y < prev.bbox.y - em * 0.5 && overlaps(s, prev))
                || (s.bbox.y > next.bbox.y + em * 0.5 && overlaps(s, next)))
    })
}

/// Does the run `next`, a line below `prev`, continue `prev`'s line rather
/// than open a line of another column?
///
/// A table's wrapped column heading has its own continuation under it, set at
/// its column's left edge: on `next`'s baseline, a run that starts within two
/// ems of where `prev`'s line starts, three ems or more past the run before it
/// (a column's gap, not a word space). When such a run stands there, `next` is
/// another column's line read first, and the heading `Harbour-to-` is not
/// continued by the first column's `Ledger` a page width to the left. A
/// paragraph's wrap has no such run: the next line runs on from its left
/// edge in word spaces, however loosely it is set. The line's start is found
/// from `prev` leftward along its baseline through gaps of an em and a half
/// at most (word spaces, a run per word or not); a line standing right of a
/// gap of the next row three ems wide (the gutter as that row shows it) is
/// not walked back across that gap. A line ending near the gutter is
/// anchored at its column's edge, and a right column's line beside a ragged
/// left one at its own (layout heuristic; the spec is silent on wraps).
pub(crate) fn wrap_returns_to_its_column<'a, I>(prev: &TextSpan, next: &TextSpan, page: I) -> bool
where
    I: IntoIterator<Item = &'a TextSpan>,
    I::IntoIter: Clone,
{
    let em = next.font_size.max(prev.font_size).max(1.0);
    let page = page.into_iter();
    // The gaps of three ems and more on `next`'s row: a gutter as the next
    // row shows it. A broken line in the column right of one is not walked
    // back across it.
    let mut next_row: Vec<&TextSpan> = page
        .clone()
        .filter(|s| !s.text.trim().is_empty() && (s.bbox.y - next.bbox.y).abs() <= 0.3 * em)
        .collect();
    next_row.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
    let gutters: Vec<(f32, f32)> = next_row
        .windows(2)
        .map(|w| (w[0].bbox.x + w[0].bbox.width, w[1].bbox.x))
        .filter(|(a, b)| b - a >= 3.0 * em)
        .collect();
    let mut on_prev: Vec<&TextSpan> = page
        .clone()
        .filter(|s| {
            !s.text.trim().is_empty()
                && (s.bbox.y - prev.bbox.y).abs() <= 0.3 * em
                && s.bbox.x + s.bbox.width <= prev.bbox.x + 0.5
        })
        .collect();
    on_prev.sort_by(|a, b| crate::utils::safe_float_cmp(b.bbox.x, a.bbox.x));
    let mut start = prev.bbox.x;
    for s in on_prev {
        let right = s.bbox.x + s.bbox.width;
        // The broken line stands in the column right of that gutter (it
        // starts at or past where the next row's right-hand lines start):
        // its start is not to the left of the gutter.
        let crosses_a_gutter = gutters
            .iter()
            .any(|&(_, b)| start >= b - 0.5 * em && right <= b);
        if start - right > 1.5 * em || crosses_a_gutter {
            break;
        }
        start = start.min(s.bbox.x);
    }
    let mut row: Vec<&TextSpan> = page
        .filter(|s| {
            !s.text.trim().is_empty()
                && (s.bbox.y - next.bbox.y).abs() <= 0.3 * em
                && s.bbox.x >= next.bbox.x
        })
        .collect();
    row.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
    !row.windows(2).any(|w| {
        let (before, s) = (w[0], w[1]);
        (s.bbox.x - start).abs() <= 2.0 * em
            && s.bbox.x - (before.bbox.x + before.bbox.width) >= 3.0 * em
    })
}

/// Does a table cell need a space between its consecutive spans `prev` and
/// `span`?
///
/// The same visible gap, line break or word-boundary verdict that separates
/// runs in flowing text — except across a line break after a word-final
/// hyphen, where the wrapped word continues (`sam-` / `ple`), as the body-text
/// join treats it (see [`ends_with_word_hyphen`]).
pub(crate) fn cell_spans_need_space(prev: &TextSpan, span: &TextSpan) -> bool {
    let stacked = spans_are_stacked(prev, span);
    if stacked && ends_with_word_hyphen(&prev.text) {
        return false;
    }
    has_horizontal_gap(prev, span) || stacked || span.split_boundary_before
}

/// Does `line` end in a hyphen the next line continues without a space?
///
/// A hyphen attached to what precedes it (`three sub-`, `2020-`, `(3, 12)-`,
/// `[1]-`) breaks a word or a compound across the wrap. A rule of dashes
/// (`------`), a lone dash, or a dash set apart by a space (`1.85 -`) does
/// not: joining the next line to them glued a receipt's separator to the
/// item below it (`------2% MILK`). A line that already ends in whitespace
/// needs no space added either way.
pub(crate) fn ends_with_word_hyphen(line: &str) -> bool {
    let trimmed = line.trim_end();
    word_hyphen_ends(trimmed, trimmed.len() != line.len())
}

/// As [`ends_with_word_hyphen`] of the line `trimmed`, which ends in no white space, for
/// one that knows where its text ends: `has_space_after` tells whether white space follows.
pub(crate) fn word_hyphen_ends(trimmed: &str, has_space_after: bool) -> bool {
    let mut rev = trimmed.chars().rev();
    if rev.next() != Some('-') {
        return false;
    }
    let attached = rev.next().is_some_and(|c| c != '-' && !c.is_whitespace());
    attached || has_space_after
}

/// Whether a line ending in `last` joins the next line, starting with
/// `first`, with a space. A line break is a word break only in a script
/// that spaces its words: Chinese, Japanese, Thai, Lao, Khmer and Myanmar
/// write none, so a wrap between two of their letters, or between one and
/// the full-width punctuation they set, joins with nothing (UAX #14 allows a
/// break there without a space, and taking the break out takes nothing).
pub(crate) fn line_join_needs_space(last: char, first: char) -> bool {
    use unicode_script::{Script, UnicodeScript};
    let unspaced = |c: char| {
        matches!(
            c.script(),
            Script::Han
                | Script::Hiragana
                | Script::Katakana
                | Script::Thai
                | Script::Lao
                | Script::Khmer
                | Script::Myanmar
        )
    };
    // CJK punctuation and the full-width forms, which these scripts set.
    let east_asian_mark = |c: char| matches!(c as u32, 0x3000..=0x303F | 0x30FB | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF5B..=0xFF65);
    !((unspaced(last) || east_asian_mark(last))
        && (unspaced(first) || east_asian_mark(first))
        && (unspaced(last) || unspaced(first)))
}

/// Can `c`, the character before a line-end hyphen, end the first half of a
/// wrapped word? A letter that is not a capital, in any script: lowercase in
/// a cased script, any letter in a caseless one.
pub(crate) fn breaks_a_word(c: char) -> bool {
    c.is_alphabetic() && !c.is_uppercase()
}

/// Can `c`, the first character after a line-end hyphen, continue a wrapped
/// word? The same test: a capital opens a name or a new word (`Jean-` /
/// `Pierre`), so the break stays; a letter of a caseless script continues.
pub(crate) fn continues_a_wrapped_word(c: char) -> bool {
    c.is_alphabetic() && !c.is_uppercase()
}

/// Are `a` and `b` letters of one script (Unicode Script, UAX #24)? A
/// character of no script of its own (Common, Inherited) shares none.
pub(crate) fn one_script(a: char, b: char) -> bool {
    use unicode_script::{Script, UnicodeScript};
    let script = a.script();
    script == b.script() && !matches!(script, Script::Common | Script::Inherited | Script::Unknown)
}

/// Are `before` and `after`, either side of a line-end hyphen, two halves of
/// one wrapped word? Each must be a letter that can break or continue a word
/// (`breaks_a_word`, `continues_a_wrapped_word`), and both of one script: a
/// word is set in one script, while a Greek letter or a mathematical symbol
/// before a hyphen is a prefix of a compound (`α-` / `synuclein`, `𝑑-` /
/// `dimensional`), whose hyphen stays.
pub(crate) fn wraps_one_word(before: char, after: char) -> bool {
    breaks_a_word(before) && continues_a_wrapped_word(after) && one_script(before, after)
}

pub(crate) fn hyphenated_wrap_len(
    line: &str,
    next: &str,
    attested: &std::collections::HashSet<String>,
    hyphens_declared: bool,
) -> Option<WrapClose> {
    let tail_starts = next.trim_start().chars().next()?;
    let head = line.trim_end_matches(' ');
    if let Some(before) = head.strip_suffix('\u{00AD}') {
        // The character before the marker may itself be part of the word. A
        // compound hyphenated at its own hyphen is written `Cross-` + U+00AD:
        // the marker is the wrap, the hyphen is content, and closing the wrap
        // must leave `Cross-sectional` rather than `Crosssectional`, which is
        // not a word in any language. Requiring a letter there kept the marker
        // instead and emitted both.
        let word_char_before = before.ends_with(char::is_alphabetic)
            || before
                .strip_suffix('-')
                .is_some_and(|b| b.ends_with(char::is_alphabetic));
        if word_char_before && tail_starts.is_alphabetic() {
            return Some(WrapClose::StripMarker(line.len() - head.len() + '\u{00AD}'.len_utf8()));
        }
    }
    if let Some(before) = head.strip_suffix('-') {
        if before.ends_with(char::is_alphanumeric) && continues_a_wrapped_word(tail_starts) {
            // A letter of another script before the hyphen is a compound's
            // prefix (`α-` / `synuclein`): the break closes, the hyphen stays.
            let other_script = before
                .chars()
                .next_back()
                .is_some_and(|b| b.is_alphabetic() && !one_script(b, tail_starts));
            // §14.8.2.2.3: a document that declares its hyphens writes a
            // word division as U+00AD, so this one is part of the word.
            // The document draws this compound with its hyphen mid-line
            // elsewhere (see `hyphenated_words_drawn_mid_line`).
            let attested_here = compound_attested_at_wrap(before, next, attested);
            if other_script
                || hyphens_declared
                || attested_here
                || hyphen_belongs_to_the_word(before, next, line)
            {
                return Some(WrapClose::KeepHyphen);
            }
            return Some(WrapClose::StripMarker(line.len() - head.len() + 1));
        }
    }
    None
}

/// The output a page's string is written in, for [`close_hyphen_across_pages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageSurface {
    /// Plain text, one line per line of the page.
    Text,
    /// Markdown, one line per paragraph.
    Markdown,
    /// HTML, one element per line.
    Html,
}

/// What [`close_hyphen_across_pages`] needs to know about one page besides
/// its output.
pub(crate) struct PageSeam {
    /// The words of the page's running headers, footers and page numbers: a
    /// line made of nothing else is not the page's body. Gathered from the
    /// page's runs when first asked ([`Self::running`]): a page that ends on
    /// no hyphen never asks, and gathering them copied every running line.
    pub running: std::sync::OnceLock<std::collections::HashSet<String>>,
    /// Whether the page declares its hyphens (§14.8.2.2.3); see
    /// [`hyphenated_wrap_len`].
    pub hyphens_declared: bool,
    /// The page's runs, shared with its span cache: [`Self::body`] reads
    /// them with the running lines left out. A copy of every page's runs
    /// made a whole-document read cost more than reading its pages.
    pub spans: std::sync::Arc<Vec<TextSpan>>,
}

impl PageSeam {
    /// The words of the page's running lines (see the field).
    pub(crate) fn running(&self) -> &std::collections::HashSet<String> {
        self.running.get_or_init(|| {
            self.spans
                .iter()
                .filter(|s| {
                    matches!(
                        s.artifact_type,
                        Some(crate::extractors::text::ArtifactType::Pagination(_))
                    )
                })
                .flat_map(|s| s.text.split_whitespace().map(str::to_string))
                .collect()
        })
    }

    /// The page's body runs, running lines left out, in the page's order:
    /// where the broken word and its continuation are drawn, and at what
    /// size.
    pub(crate) fn body(&self) -> impl Iterator<Item = &TextSpan> + '_ {
        self.spans.iter().filter(|s| {
            !matches!(s.artifact_type, Some(crate::extractors::text::ArtifactType::Pagination(_)))
        })
    }
}

/// Join a word hyphenated on the last body line of one page to its
/// continuation on the first body line of the next.
///
/// Each page is assembled and closed on its own, so a wrap at a page break
/// reaches the document writers still broken. The seam is closed by the rule
/// that closes a wrap within a page ([`hyphenated_wrap_len`]): a hyphen after
/// a word character, a continuation in lowercase, the hyphen kept where the
/// document writes the compound with it. Running lines are passed over on
/// both sides, and the continuation word moves back to the page the word
/// began on. Anything other than a plain paragraph on either side — a table
/// row, a heading, a list item, a figure's lone label — leaves the seam
/// alone.
pub(crate) fn close_hyphen_across_pages(
    pages: &mut [String],
    mut seam: impl FnMut(usize) -> PageSeam,
    attested: &std::collections::HashSet<String>,
    surface: PageSurface,
) {
    let mut seams: std::collections::HashMap<usize, PageSeam> = std::collections::HashMap::new();
    for i in 1..pages.len() {
        // The cheap test first: a page with no hyphen ends on none.
        if !pages[i - 1].contains(['-', '\u{00AD}']) {
            continue;
        }
        for k in [i - 1, i] {
            seams.entry(k).or_insert_with(|| seam(k));
        }
        let (prev, next) = (&seams[&(i - 1)], &seams[&i]);
        // A running line the artifact pass does not flag — one whose text
        // never changes — is told by its repeating at the same end of the
        // neighbouring page.
        let foot_echo = page_end_lines(&pages[i], true);
        let head_echo = page_end_lines(&pages[i - 1], false);
        let Some(foot) = body_line(&pages[i - 1], prev.running(), &foot_echo, surface, true) else {
            continue;
        };
        let Some(head) = body_line(&pages[i], next.running(), &head_echo, surface, false) else {
            continue;
        };
        let line = &pages[i - 1][foot.clone()];
        let cont = &pages[i][head.clone()];
        // Digits before a hyphen are a number or a range, not a word.
        let broken = line
            .trim_end()
            .trim_end_matches(['-', '\u{00AD}'])
            .rsplit(char::is_whitespace)
            .next()
            .unwrap_or("");
        if broken.is_empty()
            || !broken.chars().all(char::is_alphabetic)
            || !continues_body_text(line, cont, prev, next)
        {
            continue;
        }
        let Some(close) = hyphenated_wrap_len(line, cont, attested, prev.hyphens_declared) else {
            continue;
        };
        let word_len = cont
            .find(|c: char| c.is_whitespace() || c == '<')
            .unwrap_or(cont.len());
        let (word, rest) = cont.split_at(word_len);
        let mut joined = match close {
            WrapClose::StripMarker(n) => line[..line.len() - n].to_string(),
            WrapClose::KeepHyphen => line.trim_end().to_string(),
        };
        joined.push_str(word);
        let rest = rest.trim_start().to_string();
        pages[i - 1].replace_range(foot, &joined);
        pages[i].replace_range(head, &rest);
    }
}

/// How wide, in its own em, a run must be to be a line of text rather than
/// a label: well under any column's measure, well over a figure's panel
/// letter or an axis tick.
pub(crate) const LINE_OF_TEXT_MIN_EM: f32 = 10.0;

/// Is the run `cont` opens with drawn as the body text the run `line` ends
/// with continues?
///
/// A page often opens on a figure's labels or a table's cells, which can
/// begin in lowercase as well as any wrapped word. Body text is told apart by
/// layout, the same in every script: a continuation starts at the edge of a
/// column of text, where other lines of text — runs at least
/// [`LINE_OF_TEXT_MIN_EM`] wide — start too. A figure's labels line up with
/// one another but are an em or two wide. Size is not compared: a scanned
/// page's recognised text sets each line at its own rounded size. The
/// opening run is the highest on its page starting with the continuation's
/// first token; where none is found the seam is left alone.
fn continues_body_text(line: &str, cont: &str, prev: &PageSeam, next: &PageSeam) -> bool {
    let tail = line
        .trim_end()
        .rsplit(char::is_whitespace)
        .next()
        .unwrap_or("");
    let head = cont
        .trim_start()
        .split(|c: char| c.is_whitespace() || c == '<')
        .next()
        .unwrap_or("");
    if tail.is_empty() || head.is_empty() || !prev.body().any(|s| s.text.trim_end().ends_with(tail))
    {
        return false;
    }
    let Some(opening) = next
        .body()
        .filter(|s| s.text.trim_start().starts_with(head))
        .max_by(|a, b| crate::utils::safe_float_cmp(a.bbox.y, b.bbox.y))
    else {
        return false;
    };
    let em = opening.font_size.max(1.0);
    next.body().any(|s| {
        (s.bbox.y - opening.bbox.y).abs() > 0.5 * em
            && (s.bbox.x - opening.bbox.x).abs() <= 0.5 * em
            && s.bbox.width >= LINE_OF_TEXT_MIN_EM * em
    })
}

/// How many lines at a page's head or foot are compared with the
/// neighbouring page's to find a running line that repeats unchanged.
const RUNNING_ECHO_LINES: usize = 3;

/// The first (or, `from_end`, the last) [`RUNNING_ECHO_LINES`] non-blank
/// lines of a page, trimmed.
fn page_end_lines(page: &str, from_end: bool) -> Vec<&str> {
    let lines = page.lines().map(str::trim).filter(|l| !l.is_empty());
    if from_end {
        lines.rev().take(RUNNING_ECHO_LINES).collect()
    } else {
        lines.take(RUNNING_ECHO_LINES).collect()
    }
}

/// The byte range of the text of a page's last (`from_end`) or first body
/// line: the editable text inside it, with running lines — flagged ones, and
/// lines in `echo`, the same end of the neighbouring page — and blank lines
/// passed over. `None` when that line is not a plain paragraph.
fn body_line(
    page: &str,
    running: &std::collections::HashSet<String>,
    echo: &[&str],
    surface: PageSurface,
    from_end: bool,
) -> Option<std::ops::Range<usize>> {
    let mut offset = 0;
    let mut lines: Vec<(usize, &str)> = Vec::new();
    for line in page.split_inclusive('\n') {
        lines.push((offset, line.trim_end_matches(['\n', '\r'])));
        offset += line.len();
    }
    let order: Box<dyn Iterator<Item = &(usize, &str)>> = if from_end {
        Box::new(lines.iter().rev())
    } else {
        Box::new(lines.iter())
    };
    for &(start, line) in order {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || echo.contains(&trimmed)
            || is_running_line(trimmed, running, surface)
        {
            continue;
        }
        if surface == PageSurface::Markdown && trimmed.starts_with("[^") {
            // A footnote definition sits at the page's foot, below its body.
            continue;
        }
        let lead = line.len() - line.trim_start().len();
        let (inner_start, inner) = match surface {
            PageSurface::Text => (lead, trimmed),
            PageSurface::Markdown => {
                let block = trimmed.starts_with(['|', '#', '>', '<', '!', '`', '-', '*', '+'])
                    || trimmed.starts_with("[")
                    || ordered_marker(trimmed);
                if block {
                    return None;
                }
                (lead, trimmed)
            },
            PageSurface::Html => {
                let inner = strip_paragraph_open(trimmed)?.strip_suffix("</p>")?;
                (lead + (trimmed.len() - inner.len() - "</p>".len()), inner)
            },
        };
        return Some(start + inner_start..start + inner_start + inner.len());
    }
    None
}

/// `html` after the `<p>` that opens it, with or without attributes (a
/// paragraph's tagged layout is its `style`); `None` when no `<p>` opens it.
pub(crate) fn strip_paragraph_open(html: &str) -> Option<&str> {
    if let Some(rest) = html.strip_prefix("<p>") {
        return Some(rest);
    }
    let rest = html.strip_prefix("<p ")?;
    Some(&rest[rest.find('>')? + 1..])
}

/// Whether a line opens with an ordered-list marker (`12.` or `3)` and a
/// space).
fn ordered_marker(line: &str) -> bool {
    let digits = line.len() - line.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    digits > 0 && line[digits..].starts_with(['.', ')']) && line[digits + 1..].starts_with(' ')
}

/// Whether every word of `line` is a word of the page's running lines.
fn is_running_line(
    line: &str,
    running: &std::collections::HashSet<String>,
    surface: PageSurface,
) -> bool {
    if running.is_empty() {
        return false;
    }
    let mut plain = String::with_capacity(line.len());
    let mut in_tag = false;
    for c in line.chars() {
        match c {
            '<' if surface == PageSurface::Html => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                plain.push(' ');
            },
            _ if in_tag => {},
            _ => plain.push(c),
        }
    }
    let mut words = plain
        .split_whitespace()
        .map(|w| w.trim_matches(['*', '_']))
        .filter(|w| !w.is_empty())
        .peekable();
    words.peek().is_some() && words.all(|w| running.contains(w))
}

/// Is the hyphen at this line end part of the word rather than a wrap marker?
///
/// **Deliberately narrow.** Two broader rules were implemented, tried on real
/// documents, and removed because each traded one regression for another:
///
/// * *"the continuation is itself hyphenated"* — meant for `signal-` /
///   `to-noise`, it also fires on `sig-` / `nal-to-noise` and yields
///   `sig-nal-to-noise`, and on `molyb-` / `denum-containing`. The second
///   hyphen belongs to a later compound, not to this break, and nothing in the
///   string says which.
/// * *"the document spells it unbroken elsewhere"* — the oracle every reviewer
///   proposed. It cannot be read from here: the text reaching a
///   converter has already been through span assembly, which joins some wraps
///   itself, so the oracle reads the release's own output as evidence. On a
///   paper that breaks `singular` across lines twice it turned a correct
///   `singular` into `sin-gular` at one sighting and at two, because the witness manufactures its own
///   testimony. Doing it properly needs the content stream's show strings,
///   which are pre-assembly; that is upstream of every converter.
///
/// What is left are two statements about the text that cannot be wrong.
fn hyphen_belongs_to_the_word(before: &str, next: &str, line: &str) -> bool {
    let _ = line;
    let head_word = before
        .rsplit(|c: char| c.is_whitespace())
        .next()
        .unwrap_or(before);
    // A URL's hyphens are address, not typography. A file whose entire
    // content is one URL had a hyphen deleted from its path, so the link
    // stopped resolving.
    //
    // Scoped to the **word**, not the line. Testing the accumulated line was
    // measurably wrong: any paragraph that happens to contain a URL — an
    // arXiv stamp, a references block — then kept every hyphen on that line,
    // which is how `singular`, `signal` and `Interpreters` came back as
    // `sin-gular`, `sig-nal` and `In-terpreters` on four documents.
    if word_is_an_address(head_word) {
        return true;
    }
    let tail_word = next
        .trim_start()
        .split(|c: char| c.is_whitespace())
        .next()
        .unwrap_or("");
    // One character before the hyphen is never a hyphenation point: §14.8.2.2.3
    // offers the break *inside* a word, and there is no inside after one glyph.
    // `G-equivariant`, `𝑚-charges` and `N-effects` are the subject terms of
    // their own papers and the release was writing `Gequivariant`.
    //
    // The tail must be a substantive word, not a function word: `C-` / `or` is
    // a grade followed by "or" in `… minimum grade of C- or ECON 402H`, and
    // joining it gives the non-word `C-or`. Four characters separates
    // `equivariant`, `charges`, `conjugate` and `effects` from `or`.
    let head_len = head_word.chars().count();
    let tail_len = tail_word.chars().count();
    // And the second element begins with a letter. `5-` / `9to` on a
    // cross-column scan is not a compound, and a digit-led tail is never the
    // second half of one.
    let tail_is_wordlike = tail_word.starts_with(char::is_alphabetic);
    (head_len <= 1 || head_word.ends_with(|c: char| c.is_ascii_digit()))
        && tail_len >= 4
        && tail_is_wordlike
}

/// What a page's own lines say about where its paragraphs begin: the pitch its
/// lines are set at, and the left and right edges of its text.
///
/// A gap is a paragraph break when it is large against the page's own line
/// pitch, not against the font size alone: double-spaced text, or a scan's
/// text layer, sets every line more than one and a half sizes below the one
/// before. Where no extra space marks a paragraph, its first line is indented
/// and the line before it ends short (the usual book setting).
#[derive(Debug, Default, Clone)]
pub(crate) struct PageRhythm {
    pitch: Option<f32>,
    /// The type size most lines are set in: the page's body size.
    body: f32,
    /// Each line's baseline, left edge and right edge, highest line first.
    lines: Vec<(f32, f32, f32)>,
    /// For each line, the margin and the right edge of its own column: the
    /// leftmost start and the farthest end among the lines that start within
    /// four sizes of it.
    columns: Vec<(f32, f32)>,
    /// For each line that opens with a short piece set off from the rest, as a
    /// marker is (`4.`, `(a)`), where the rest begins.
    hangs: Vec<Option<f32>>,
    /// The rhythm of each column of text set apart from the ones beside it,
    /// with its left and right edge, where the page has none of its own (on
    /// columns set row by row every row holds a gutter) or a wide one.
    beside: Vec<(f32, f32, PageRhythm)>,
    /// The stretches of text (baseline, left, right) that run over an edge
    /// of a column in `beside`: a footnote under the columns, a page number.
    across: Vec<(f32, f32, f32)>,
    /// Whether this is such a column, two in three of its lines starting at
    /// their margin.
    flush: bool,
}

impl PageRhythm {
    /// The rhythm of `spans`, read from lines of at least a few words. A page
    /// of fewer than five lines says nothing.
    pub(crate) fn of(spans: &[OrderedTextSpan]) -> Self {
        let mut runs: Vec<(f32, f32, f32, f32)> = spans
            .iter()
            .filter(|s| !s.span.text.trim().is_empty() && s.span.font_size > 0.0)
            .filter(|s| {
                let b = s.span.page_bbox();
                [b.x, b.y, b.width]
                    .iter()
                    .all(|v| v.is_finite() && v.abs() < 1.0e7)
            })
            .map(|s| {
                let b = s.span.page_bbox();
                (b.y, b.x, b.x + b.width, s.span.font_size)
            })
            .collect();
        runs.sort_by(|a, b| b.0.total_cmp(&a.0));
        Self::of_runs(&runs, true)
    }

    /// The rhythm of `runs` (baseline, left, right, size), highest first, and
    /// where they have none, of the columns they stand in (`split`).
    fn of_runs(runs: &[(f32, f32, f32, f32)], split: bool) -> Self {
        let mut lines: Vec<(f32, f32, f32)> = Vec::new();
        let mut size_of_line: Vec<f32> = Vec::new();
        let mut pieces_of_line: Vec<Vec<(f32, f32)>> = Vec::new();
        for &(y, x0, x1, size) in runs {
            match lines.last_mut() {
                Some(l) if (l.0 - y).abs() <= 0.5 * size => {
                    l.1 = l.1.min(x0);
                    l.2 = l.2.max(x1);
                    if let Some(pieces) = pieces_of_line.last_mut() {
                        pieces.push((x0, x1));
                    }
                },
                _ => {
                    lines.push((y, x0, x1));
                    size_of_line.push(size);
                    pieces_of_line.push(vec![(x0, x1)]);
                },
            }
        }
        if lines.len() < 5 {
            return Self::default();
        }
        // A line of running text has no gap inside it wider than two sizes;
        // a row of axis ticks or of table cells has, and its spacing is the
        // spacing of the rows, not the leading of a paragraph.
        let running_text: Vec<bool> = pieces_of_line
            .iter_mut()
            .zip(size_of_line.iter())
            .map(|(pieces, size)| {
                pieces.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut end = f32::NEG_INFINITY;
                pieces.iter().all(|&(x0, x1)| {
                    let joined = end == f32::NEG_INFINITY || x0 - end <= 2.0 * size;
                    end = end.max(x1);
                    joined
                })
            })
            .collect();
        let mut drops: Vec<f32> = (1..lines.len())
            .filter(|&i| running_text[i - 1] && running_text[i])
            .map(|i| (lines[i - 1].0 - lines[i].0, size_of_line[i - 1]))
            .filter(|&(d, size)| d > 0.8 * size && d < 4.0 * size)
            .map(|(d, _)| d)
            .collect();
        let mut pitch = (drops.len() >= 4).then(|| {
            drops.sort_by(f32::total_cmp);
            drops[drops.len() / 2]
        });
        // The body size: the size most lines are set in, to half a point.
        let mut sizes: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
        for size in &size_of_line {
            *sizes.entry((size * 2.0).round() as i32).or_insert(0) += 1;
        }
        let body = sizes
            .iter()
            .max_by_key(|(k, n)| (**n, **k))
            .map_or(0.0, |(k, _)| *k as f32 / 2.0);
        // The right edge is where most long lines end.
        let mut ends: Vec<f32> = lines.iter().map(|l| l.2).collect();
        ends.sort_by(f32::total_cmp);
        let right_edge = ends[ends.len() * 85 / 100];
        // A pitch means wrapped paragraphs only where most lines run to the
        // right edge: a page of one-line items spaced alike has the spacing
        // of its items for a pitch, which is no wrap.
        let full = lines
            .iter()
            .filter(|l| l.2 >= right_edge - 6.0 * body.max(1.0))
            .count();
        if full * 5 < lines.len() * 2 {
            pitch = None;
        }
        // The margin of each line, by buckets of half a size along the page: the
        // leftmost start among the lines starting within four sizes. The right
        // edge is the page's (a row of two columns is one line to this).
        let width = (0.5 * body).max(1.0);
        let bucket = |x: f32| ((x / width).floor() as i64).clamp(-(1 << 40), 1 << 40);
        let mut by_bucket: std::collections::BTreeMap<i64, Vec<(f32, f32)>> =
            std::collections::BTreeMap::new();
        for l in &lines {
            by_bucket.entry(bucket(l.1)).or_default().push((l.1, l.2));
        }
        let reach = (4.0 * body.max(1.0) / width).ceil() as i64;
        let mut of_bucket: std::collections::HashMap<i64, (f32, f32)> =
            std::collections::HashMap::new();
        for &b in by_bucket.keys() {
            let near: Vec<(f32, f32)> = by_bucket
                .range(b.saturating_sub(reach)..=b.saturating_add(reach))
                .flat_map(|(_, v)| v.iter().copied())
                .collect();
            let left = near.iter().map(|l| l.0).fold(f32::INFINITY, f32::min);
            of_bucket.insert(b, (left, right_edge));
        }
        // Where the text after a marker begins: a first piece of three sizes or
        // less, and a gap wider than a word space after it.
        let hangs = pieces_of_line
            .iter()
            .zip(&size_of_line)
            .map(|(pieces, size)| match pieces.as_slice() {
                [(x0, x1), (text, _), ..] if x1 - x0 <= 3.0 * size && text - x1 >= 0.5 * size => {
                    Some(*text)
                },
                _ => None,
            })
            .collect();
        let columns = lines
            .iter()
            .map(|l| of_bucket.get(&bucket(l.1)).copied().unwrap_or((l.1, l.2)))
            .collect();
        // Nor does a page spaced wide speak for every column: one set double
        // would join the paragraphs of the close-set column beside it.
        let wide = pitch.is_some_and(|p| p > 1.5 * body);
        let beside = if split && (drops.len() < 4 || wide) {
            Self::columns_beside(runs, &pieces_of_line, &size_of_line)
        } else {
            Vec::new()
        };
        let across = if beside.is_empty() {
            Vec::new()
        } else {
            lines
                .iter()
                .zip(pieces_of_line.iter().zip(&size_of_line))
                .flat_map(|(line, (pieces, size))| {
                    let over = |&(x0, x1): &(f32, f32)| {
                        beside.iter().any(|&(left, right, _)| {
                            x0 < right
                                && x1 > left
                                && Self::runs_over_an_edge(pieces, (x0, x1), (left, right), *size)
                        })
                    };
                    let mut row = Self::stretches_of(pieces, *size);
                    row.retain(over);
                    row.into_iter().map(|(x0, x1)| (line.0, x0, x1))
                })
                .collect()
        };
        Self {
            pitch,
            body,
            lines,
            columns,
            hangs,
            beside,
            across,
            flush: false,
        }
    }

    /// The stretches of text a row's `pieces` (sorted from the left) make:
    /// those no more than two sizes apart are one.
    fn stretches_of(pieces: &[(f32, f32)], size: f32) -> Vec<(f32, f32)> {
        let mut row: Vec<(f32, f32)> = Vec::new();
        for &(x0, x1) in pieces {
            match row.last_mut() {
                Some(last) if x0 - last.1 <= 2.0 * size => last.1 = last.1.max(x1),
                _ => row.push((x0, x1)),
            }
        }
        row
    }

    /// Whether the text of `stretch` runs over an edge of `column`: a piece of
    /// it reaches past the edge, or to within a word space of it from outside.
    /// The line of the next column stands farther off, over the gutter, though
    /// a narrow gutter makes one stretch of the two.
    fn runs_over_an_edge(
        pieces: &[(f32, f32)],
        stretch: (f32, f32),
        column: (f32, f32),
        size: f32,
    ) -> bool {
        let space = 0.8 * size;
        // The stretch's own pieces, which stand together in the row.
        let first = pieces.partition_point(|p| p.0 < stretch.0);
        pieces[first..]
            .iter()
            .take_while(|p| p.0 <= stretch.1)
            .any(|&(x0, x1)| {
                (x0 < column.0 - 1.0 && x1 > column.0 - space)
                    || (x1 > column.1 + 1.0 && x0 < column.1 + space)
            })
    }

    /// The columns of running text the rows `pieces_of_line` (sorted from the
    /// left) are cut into by gaps of more than two sizes, each with the rhythm
    /// of its own lines. A column is kept where its lines are a paragraph's:
    /// twelve sizes wide or more, two in three of them running to the column's
    /// right edge and two in three of the drops between them alike, and eight
    /// or more of them: a few labels under one another end alike by chance.
    /// Cells and tick labels are narrower, or end where their words do.
    fn columns_beside(
        runs: &[(f32, f32, f32, f32)],
        pieces_of_line: &[Vec<(f32, f32)>],
        size_of_line: &[f32],
    ) -> Vec<(f32, f32, PageRhythm)> {
        // The stretches of the rows a gutter divides; a heading over all the
        // columns is one stretch and names none.
        let mut stretches: Vec<(f32, f32)> = Vec::new();
        for (pieces, size) in pieces_of_line.iter().zip(size_of_line) {
            let row = Self::stretches_of(pieces, *size);
            if row.len() >= 2 {
                stretches.extend(row);
            }
        }
        stretches.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut columns: Vec<(f32, f32)> = Vec::new();
        for (x0, x1) in stretches {
            match columns.last_mut() {
                Some(last) if x0 <= last.1 => last.1 = last.1.max(x1),
                _ => columns.push((x0, x1)),
            }
        }
        if columns.len() < 2 {
            return Vec::new();
        }
        columns
            .into_iter()
            .filter_map(|(left, right)| {
                let own: Vec<(f32, f32, f32, f32)> = runs
                    .iter()
                    .copied()
                    .filter(|r| r.1 >= left - 1.0 && r.2 <= right + 1.0)
                    .collect();
                let mut rhythm = Self::of_runs(&own, false);
                let (pitch, em) = (rhythm.pitch?, rhythm.body.max(1.0));
                let drops: Vec<f32> = rhythm.lines.windows(2).map(|w| w[0].0 - w[1].0).collect();
                let alike = drops
                    .iter()
                    .filter(|&&d| (d - pitch).abs() <= 0.1 * pitch)
                    .count();
                let full = rhythm
                    .lines
                    .iter()
                    .filter(|l| l.2 >= right - 6.0 * em)
                    .count();
                let flush = rhythm
                    .lines
                    .iter()
                    .zip(&rhythm.columns)
                    .filter(|(l, column)| l.1 - column.0 <= 0.5 * em)
                    .count();
                rhythm.flush = flush * 3 >= rhythm.lines.len() * 2;
                (rhythm.lines.len() >= 8
                    && right - left >= 12.0 * em
                    && alike * 3 >= drops.len() * 2
                    && full * 3 >= rhythm.lines.len() * 2)
                    .then_some((left, right, rhythm))
            })
            .collect()
    }

    /// The rhythm of the column `span` stands in, the page's own where it
    /// stands in none, or in a line that runs over the column's edge.
    fn around(&self, span: &TextSpan) -> &Self {
        if self.beside.is_empty() {
            return self;
        }
        let b = span.page_bbox();
        let (left, right) = (b.x, b.x + b.width);
        let near = 0.5 * span.font_size.max(1.0);
        // Highest first, as the lines are.
        let first = self.across.partition_point(|a| a.0 > b.y + near);
        if self.across[first..]
            .iter()
            .take_while(|a| a.0 >= b.y - near)
            .any(|&(_, x0, x1)| x0 <= left + 1.0 && right <= x1 + 1.0)
        {
            return self;
        }
        self.beside
            .iter()
            .find(|(left, right, _)| b.x >= left - 1.0 && b.x + b.width <= right + 1.0)
            .map_or(self, |(_, _, rhythm)| rhythm)
    }

    /// Whether `size` is the page's body size: the pitch of the page's lines
    /// says nothing of a footnote or a caption set smaller.
    fn is_body_size(&self, size: f32) -> bool {
        size >= 0.85 * self.body
    }

    /// The line whose baseline is within `tol` of `y`, if any. The lines run
    /// from the highest to the lowest, so the search is by position.
    fn line_at(&self, y: f32, tol: f32) -> Option<(usize, (f32, f32, f32))> {
        let first = self.lines.partition_point(|l| l.0 > y + tol);
        self.lines
            .get(first)
            .filter(|l| (l.0 - y).abs() <= tol)
            .map(|l| (first, *l))
    }

    /// The gap, in points, past which two lines are two paragraphs: the font
    /// size's limit, or a margin over the page's own pitch when the lines
    /// themselves are set wider apart than that limit.
    pub(crate) fn gap_limit(&self, line: &TextSpan, line_height: f32, ratio: f32) -> f32 {
        let limit = line_height * ratio;
        let own = self.around(line);
        match own.pitch {
            Some(p) if p > limit && own.is_body_size(line_height) => p * 1.4,
            _ => limit,
        }
    }

    /// How far below the line before a wrapped line may stand: two sizes, or
    /// one and a half of the page's own pitch when that is more.
    pub(crate) fn wrap_drop_limit(&self, line: &TextSpan, font_size: f32) -> f32 {
        let limit = 2.0 * font_size;
        let own = self.around(line);
        match own.pitch {
            Some(p) if own.is_body_size(font_size) => limit.max(1.5 * p),
            _ => limit,
        }
    }

    /// Whether `previous` is a short line standing alone — space above it
    /// wider than the page's pitch, its text ending well short of the right
    /// edge — and `current` opens with a number of its own (`1.1`, `１．１`):
    /// the short line is a title, and the numbered line is not its text.
    pub(crate) fn short_title_before_number(
        &self,
        current: &TextSpan,
        previous: &TextSpan,
    ) -> bool {
        let own = self.around(previous);
        let Some(pitch) = own.pitch else {
            return false;
        };
        // The number opens a line of its own, below the short line.
        let em = previous.font_size.max(current.font_size).max(1.0);
        let (cur, prev) = (current.page_bbox(), previous.page_bbox());
        if (cur.y - prev.y).abs() < 0.5 * em {
            return false;
        }
        let token: String = current
            .text
            .trim_start()
            .chars()
            .take_while(|&c| {
                crate::text::numerals::digit_value(c).is_some()
                    || matches!(c, '.' | '\u{FF0E}' | ')' | '\u{FF09}' | '\u{3001}')
            })
            .collect();
        if !(token
            .chars()
            .any(|c| crate::text::numerals::digit_value(c).is_some())
            && token
                .chars()
                .any(|c| crate::text::numerals::digit_value(c).is_none()))
        {
            return false;
        }
        let Some((at, _)) = own.line_at(prev.y, 0.5 * em) else {
            return false;
        };
        at > 0
            && own.lines[at - 1].0 - own.lines[at].0 >= 1.5 * pitch
            && own.lines[at].2 <= own.columns[at].1 - 4.0 * em
    }

    /// Whether `current`, the first run of a line, opens a paragraph by its
    /// indent: it stands one to four sizes in from the page's left margin,
    /// the line before began at the margin, and that line ended well short of
    /// the page's right edge.
    pub(crate) fn indent_opens(&self, current: &TextSpan, previous: &TextSpan) -> bool {
        let em = current.font_size.max(previous.font_size).max(1.0);
        let (cur, prev) = (current.page_bbox(), previous.page_bbox());
        let own = self.around(previous);
        let Some((at, line)) = own.line_at(prev.y, 0.5 * em) else {
            return false;
        };
        // The margin and the right edge of the column the line before is in.
        let (left, right) = own.columns[at];
        let indent = cur.x - left;
        // On a page whose lines are set wider apart than the paragraph limit,
        // each line used to be a paragraph of its own: a line that ends a
        // sentence short of the right edge still ends its paragraph, indent or
        // no. Elsewhere a paragraph that is not set apart is marked by indent.
        let wide = own.pitch.is_some_and(|p| p > 1.5 * em) && own.is_body_size(em);
        let (least, most) = if wide {
            (-0.5 * em, 12.0 * em)
        } else {
            (em, 4.0 * em)
        };
        // The run opens a line below the one before, not beside or above it.
        if !(least..=most).contains(&indent) || cur.y > prev.y - 0.5 * em {
            return false;
        }
        // The line before began at the margin or outside it, not set in.
        if line.1 - left > 0.5 * em {
            return false;
        }
        // A paragraph's last line ends a sentence; a hanging indent or an
        // indented wrap follows a line that stops mid-sentence. On a widely
        // spaced page a line that stops far short of the edge (a label, a
        // link, a single line) ends its paragraph whatever it ends with.
        let ends_sentence = previous
            .text
            .trim_end()
            .chars()
            .next_back()
            .is_some_and(crate::text::sentence::ends_sentence);
        let short = line.2 <= right - 2.0 * em;
        let far_short = line.2 <= right - 6.0 * em;
        // A line set under the text of the item over it, not under the
        // item's marker, goes on with the item, whatever the line before
        // ends with (`Inc.`), where its first word had no room left on that
        // line. A word that had room was not wrapped: it opens a paragraph.
        let hangs = own.hangs[at].is_some_and(|text| (cur.x - text).abs() <= 0.3 * em);
        if hangs
            && line.2
                + 0.25 * em
                + crate::structure::spatial_table_detector::first_word_width(current)
                > right
        {
            return false;
        }
        if wide {
            far_short || (short && ends_sentence)
        } else {
            // A full line ends a paragraph too: in a column of running text
            // the indent alone marks the next one.
            ends_sentence && (short || own.sets_first_lines_in(at, left, cur.y, em))
        }
    }

    /// Whether the line at `y`, set in from the margin `left` under the line
    /// numbered `at`, is a paragraph's first line and not the wrap of a hanging
    /// indent: in a column of flush lines, the line over `at` and the two
    /// under the one set in stand at the margin. An entry's wrap has the next
    /// entry's under it, a line further down.
    fn sets_first_lines_in(&self, at: usize, left: f32, y: f32, em: f32) -> bool {
        let at_margin = |l: &(f32, f32, f32)| (l.1 - left).abs() <= 0.5 * em;
        let under = self.lines.partition_point(|l| l.0 >= y - 0.5 * em);
        self.flush
            && at > 0
            && at_margin(&self.lines[at - 1])
            && self
                .lines
                .get(under..under + 2)
                .is_some_and(|two| two.iter().all(at_margin))
    }
}

/// Vertical separation of two runs' lines, in the frame the page displays.
///
/// Every surface asks this question — is the next run on a new line? — and
/// each asked it of [`TextSpan::bbox`] directly. For a run in a rotated
/// writing frame that box is transposed: the advance sits in `height` and
/// `width` is only the font size. A chart's month label and the year beneath
/// it, drawn with `Tm [0 18 -18 0]` one `1.2 Td` step apart, therefore
/// differed in raw y by about 7.6 pt where the real line step was 21.6 — under
/// every surface's half-em threshold, so all of them read the two as one line
/// and fused them into `Nov07`, which no consumer can split back apart.
///
/// [`TextSpan::page_bbox`] is the identity at `rotation_degrees == 0`, so
/// upright text — everything but the rotated runs this exists for — cannot
/// move.
///
/// ISO 32000-1:2008 §9.4.4 (`docs/spec/pdf.md`): a glyph's displacement is
/// applied in text space, so which page axis a line advances along is a
/// property of the text matrix and not an assumption a consumer may make.
///
/// Two runs turned to the same free angle (not a quarter turn) are measured
/// across their shared writing axis, between their origins: the hull of a
/// box turned 48° drops with the run's length, so a word's first letter
/// shown alone stood a line above the rest of the word (`d` / `iagnosed`).
/// The turned measure only joins: runs the page sets on one row stay on it.
pub(crate) fn line_separation_y(prev: &TextSpan, current: &TextSpan) -> f32 {
    let r = prev.rotation_degrees;
    let free_angle = r != 0.0 && (r / 90.0 - (r / 90.0).round()).abs() > 1e-3;
    if free_angle
        && (current.rotation_degrees - r).abs() <= 0.5
        && !prev.mirrored
        && !current.mirrored
        && prev.page_rotation_applied == 0
        && current.page_rotation_applied == 0
    {
        // Only ever joins: slanted labels side by side (an axis's tick
        // labels turned 45°) stand on parallel baselines a label apart, yet
        // the page reads them as one row.
        let (sin, cos) = r.to_radians().sin_cos();
        let (dx, dy) = (current.bbox.x - prev.bbox.x, current.bbox.y - prev.bbox.y);
        return (-sin * dx + cos * dy)
            .abs()
            .min((current.page_bbox().y - prev.page_bbox().y).abs());
    }
    (current.page_bbox().y - prev.page_bbox().y).abs()
}

/// Does `current` start a new column of vertical writing after `prev`?
///
/// In vertical writing (WMode 1, §9.7.4.3) a line is a column running down
/// the page, and the next line the column beside it. The writing mode alone
/// does not say a run starts one: a vertical font may still set glyphs along
/// a baseline (§9.4.4), and ruby sits beside its base column in a smaller
/// size. A new column is a run of the same size, a column away, where either
/// run is a column — taller than wide — or the new one starts back up above
/// the previous run's top, as the next column's first glyph does.
pub(crate) fn starts_vertical_column(prev: &TextSpan, current: &TextSpan) -> bool {
    if prev.wmode != 1 || current.wmode != 1 {
        return false;
    }
    let (p, c) = (prev.page_bbox(), current.page_bbox());
    let (ps, cs) = (prev.font_size.abs().max(1.0), current.font_size.abs().max(1.0));
    let similar_size = ps.max(cs) <= 1.25 * ps.min(cs);
    let size = ps.max(cs);
    let a_column_apart = ((c.x + c.width / 2.0) - (p.x + p.width / 2.0)).abs() >= 0.5 * size;
    let tall = |b: crate::geometry::Rect| b.height.abs() > 1.5 * b.width.abs();
    // One glyph to a run, the next column starts back up at the top, above
    // the last glyph of the column before; along a row it starts level.
    let back_at_the_top = c.y + c.height.abs() > p.y + p.height.abs() + 0.5 * size;
    similar_size && a_column_apart && (tall(p) || tall(c) || back_at_the_top)
}

/// Put a table's caption line next to the table in reading order.
///
/// A caption is the line set alone, centred on a table and inside its width,
/// within two and a half of its own line heights below the table's last row
/// or above its first, with nothing between. Reading order may place it
/// elsewhere (a producer draws a page's captions last, and the order across
/// the page reads a centred line as a column of its own), and the table is
/// written where its first run comes in order: the caption then landed after
/// the next table, or at the end of the page. The caption's runs are moved to
/// stand right after that run for a caption below, right before it for one
/// above; the order otherwise is kept. Page chrome (artifacts) and a line of
/// no letters are no captions, and a tagged page keeps its structure order.
pub(crate) fn place_captions_beside_their_tables(
    sorted: &mut Vec<&OrderedTextSpan>,
    tables: &[Table],
) {
    // A tagged page's order is the structure tree's (§14.8.2.3), not ours.
    if tables.is_empty() || sorted.iter().any(|s| s.struct_role.is_some()) {
        return;
    }
    let ownership = TableOwnership::new(tables);
    let owner: Vec<Option<usize>> = sorted.iter().map(|s| ownership.owner(s)).collect();
    // Lines of the runs no table owns, by baseline: (indices, x0, x1, bottom, top, size).
    let mut free: Vec<usize> = (0..sorted.len())
        // Page chrome is not a caption.
        .filter(|&k| {
            owner[k].is_none()
                && sorted[k].span.artifact_type.is_none()
                && !sorted[k].span.text.trim().is_empty()
        })
        .collect();
    free.sort_by(|&a, &b| sorted[b].span.bbox.y.total_cmp(&sorted[a].span.bbox.y));
    let mut lines: Vec<(Vec<usize>, f32, f32, f32, f32, f32)> = Vec::new();
    for k in free {
        let b = sorted[k].span.bbox;
        let size = sorted[k].span.font_size.max(1.0);
        match lines.last_mut() {
            Some(l) if (sorted[l.0[0]].span.bbox.y - b.y).abs() <= 0.3 * l.5.max(size) => {
                l.0.push(k);
                l.1 = l.1.min(b.x);
                l.2 = l.2.max(b.x + b.width);
                l.3 = l.3.min(b.y);
                l.4 = l.4.max(b.y + b.height);
                l.5 = l.5.max(size);
            },
            _ => lines.push((vec![k], b.x, b.x + b.width, b.y, b.y + b.height, size)),
        }
    }
    // Candidates (line, table, below, distance); each line goes to the
    // table it stands nearer, a line between two tables to one of them only.
    let mut candidates: Vec<(usize, usize, bool, f32)> = Vec::new();
    for (t, table) in tables.iter().enumerate() {
        let Some(b) = table.bbox else { continue };
        if !owner.contains(&Some(t)) {
            continue;
        }
        let (left, right, bottom, top) = (b.x, b.x + b.width, b.y, b.y + b.height);
        let centre = (left + right) / 2.0;
        // A caption has words: a centred page number under a table is not one.
        let fits = |l: &(Vec<usize>, f32, f32, f32, f32, f32)| {
            l.0.iter()
                .any(|&k| sorted[k].span.text.chars().any(char::is_alphabetic))
                && l.1 >= left - 2.0
                && l.2 <= right + 2.0
                && l.2 - l.1 <= 0.8 * b.width
                && ((l.1 + l.2) / 2.0 - centre).abs() <= (0.08 * b.width).max(l.5)
        };
        // The nearest free line under the table and over it, within reach.
        let under = lines
            .iter()
            .enumerate()
            .filter(|(_, l)| l.4 <= bottom + 1.0 && bottom - l.4 <= 2.5 * l.5)
            .filter(|(_, l)| l.2 > left && l.1 < right)
            .max_by(|a, b| a.1 .4.total_cmp(&b.1 .4));
        let over = lines
            .iter()
            .enumerate()
            .filter(|(_, l)| l.3 >= top - 1.0 && l.3 - top <= 2.5 * l.5)
            .filter(|(_, l)| l.2 > left && l.1 < right)
            .min_by(|a, b| a.1 .3.total_cmp(&b.1 .3));
        if let Some((i, l)) = under.filter(|(_, l)| fits(l)) {
            candidates.push((i, t, true, bottom - l.4));
        }
        if let Some((i, l)) = over.filter(|(_, l)| fits(l)) {
            candidates.push((i, t, false, l.3 - top));
        }
    }
    candidates.sort_by(|a, b| a.3.total_cmp(&b.3));
    let mut taken_lines: Vec<usize> = Vec::new();
    let mut taken_slots: Vec<(usize, bool)> = Vec::new();
    // (caption run indices, table, below)
    let mut moves: Vec<(Vec<usize>, usize, bool)> = Vec::new();
    for (line, t, below, _) in candidates {
        if taken_lines.contains(&line) || taken_slots.contains(&(t, below)) {
            continue;
        }
        taken_lines.push(line);
        taken_slots.push((t, below));
        moves.push((lines[line].0.clone(), t, below));
    }
    if moves.is_empty() {
        return;
    }
    let moved: std::collections::HashSet<usize> =
        moves.iter().flat_map(|m| m.0.iter().copied()).collect();
    let mut out: Vec<&OrderedTextSpan> = Vec::with_capacity(sorted.len());
    let mut placed = vec![false; tables.len()];
    for k in 0..sorted.len() {
        if moved.contains(&k) {
            continue;
        }
        if let Some(t) = owner[k] {
            if !placed[t] {
                placed[t] = true;
                let caption = |below: bool| {
                    moves
                        .iter()
                        .filter(move |m| m.1 == t && m.2 == below)
                        .flat_map(|m| {
                            let mut idx = m.0.clone();
                            idx.sort_by(|&a, &b| {
                                sorted[a].span.bbox.x.total_cmp(&sorted[b].span.bbox.x)
                            });
                            idx
                        })
                        .collect::<Vec<usize>>()
                };
                for i in caption(false) {
                    out.push(sorted[i]);
                }
                out.push(sorted[k]);
                for i in caption(true) {
                    out.push(sorted[i]);
                }
                continue;
            }
        }
        out.push(sorted[k]);
    }
    *sorted = out;
}

/// Return the index of the table whose bounding box contains the span's
/// origin AND that has a cell whose bbox also contains the span — i.e.
/// the table is actually going to render this span as part of a cell.
///
/// Returning `Some(idx)` causes `convert_semantic_mode` (md/html) to skip
/// the span from paragraph flow on the assumption that the table render
/// will emit it.  If the span sits inside the table's *outer* bbox but
/// the spatial column-clustering missed the column it belongs to (a
/// sparse / variable-width score column on wide sailing-results grids),
/// no cell will contain it and the table render
/// drops the content.  Treating that span as "outside the table" lets
/// the paragraph flow pick it up so the text is not lost.
#[cfg(test)]
pub(crate) fn span_in_table(span: &OrderedTextSpan, tables: &[Table]) -> Option<usize> {
    TableOwnership::new(tables).owner(span)
}

/// Boxes ordered by their bottom edge, for finding those that can hold a
/// point or meet a band without testing every one: a superset window by the
/// bottom edge and the tallest box, the exact test left to the caller. A
/// box with an edge or height that is not finite is always a candidate.
struct BoxesByY {
    /// (bottom edge, index) of the boxes with finite, non-negative extent.
    by_y: Vec<(f32, usize)>,
    tallest: f32,
    always: Vec<usize>,
}

impl BoxesByY {
    fn new(boxes: impl Iterator<Item = (f32, f32)>) -> Self {
        let (mut by_y, mut always, mut tallest) = (Vec::new(), Vec::new(), 0.0f32);
        for (i, (y, h)) in boxes.enumerate() {
            if y.is_finite() && h.is_finite() {
                // A box of negative height reaches no lower than its edge.
                by_y.push((y, i));
                tallest = tallest.max(h);
            } else {
                always.push(i);
            }
        }
        by_y.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        Self {
            by_y,
            tallest,
            always,
        }
    }

    /// The boxes whose extent can reach `[lo, hi]` across the line.
    fn reaching(&self, lo: f32, hi: f32) -> impl Iterator<Item = usize> + '_ {
        crate::work::add(crate::work::Work::TableMembers, 1);
        // The exact tests round a box's top, `y + height`, which can be far
        // larger than the window's lower edge (a tall box whose bottom is
        // near 0): the slack is scaled by every magnitude a top inside the
        // window can have, the query's and the tallest box's.
        let slack = 1e-5 * (1.0 + lo.abs() + hi.abs() + self.tallest);
        let (lo, hi) = (lo - self.tallest - slack, hi + slack);
        let (a, b) = if lo.is_nan() || hi.is_nan() {
            (0, 0)
        } else {
            let a = self.by_y.partition_point(|&(y, _)| y < lo);
            (a, self.by_y.partition_point(|&(y, _)| y <= hi).max(a))
        };
        crate::work::add(crate::work::Work::TableMembers, b - a + self.always.len());
        self.by_y[a..b]
            .iter()
            .map(|&(_, i)| i)
            .chain(self.always.iter().copied())
    }
}

/// What [`span_in_table`] needs of each of a page's tables, gathered once:
/// asking it for every span walked every table's cells and runs again, so a
/// page with a table of S_t runs among S cost O(S × S_t).
pub(crate) struct TableOwnership<'t> {
    tables: &'t [Table],
    facts: Vec<TableFacts>,
}

struct TableFacts {
    /// Tier 1: whether a cell carries marked content, and the identifiers.
    has_mcids: bool,
    mcids: std::collections::HashSet<u32>,
    /// Tier 1 (a run inside a cell's run) and tier 2: the runs the cells
    /// render.
    has_spans: bool,
    members: Vec<Rect>,
    members_by_y: BoxesByY,
    /// Tier 3: the cells' boxes.
    has_any_cell_bbox: bool,
    cells: Vec<Rect>,
    cells_by_y: BoxesByY,
}

impl<'t> TableOwnership<'t> {
    pub(crate) fn new(tables: &'t [Table]) -> Self {
        let facts = tables
            .iter()
            .map(|table| {
                let all_cells = || table.rows.iter().flat_map(|r| r.cells.iter());
                let mcids: std::collections::HashSet<u32> =
                    all_cells().flat_map(|c| c.mcids.iter().copied()).collect();
                let members: Vec<Rect> = all_cells()
                    .flat_map(|c| c.spans.iter())
                    .map(|t| t.bbox)
                    .collect();
                let cells: Vec<Rect> = all_cells().filter_map(|c| c.bbox).collect();
                TableFacts {
                    has_mcids: all_cells().any(|c| !c.mcids.is_empty()),
                    mcids,
                    has_spans: all_cells().any(|c| !c.spans.is_empty()),
                    members_by_y: BoxesByY::new(members.iter().map(|b| (b.y, b.height))),
                    members,
                    has_any_cell_bbox: !cells.is_empty(),
                    cells_by_y: BoxesByY::new(cells.iter().map(|b| (b.y, b.height))),
                    cells,
                }
            })
            .collect();
        Self { tables, facts }
    }

    /// [`span_in_table`] of `span` over these tables.
    pub(crate) fn owner(&self, span: &OrderedTextSpan) -> Option<usize> {
        let tables = self.tables;
        let sx = span.span.bbox.x;
        let sy = span.span.bbox.y;

        // Two tiers ahead of the geometric fallback, so this predicate answers from
        // what the table ACTUALLY renders rather than re-deriving ownership from a
        // different test over a different span population.
        //
        // The detector claims a span by its **centre**, with a 3 pt snap, over
        // *populated* cells. This function historically claimed by the span's
        // **origin**, with a 2 pt slack, over the *full lattice* — placeholder cells
        // included. Those disagree at the edges: a span whose centre snaps in from
        // outside is rendered by the cell AND emitted in prose (duplication, at the
        // left and bottom edges), while one whose origin lands in an empty lattice
        // square is suppressed from prose and rendered by nobody (loss, at the top
        // and right).
        //
        // `TableCell::spans` is the bridge: it holds the word spans the cell really
        // renders, and a placeholder cell has none. That distinction already exists,
        // so no field and no struct change is needed. Identity matching was tried
        // before and reverted because the detector consumes
        // `extract_table_word_spans` while the converters walk flow spans — two
        // populations whose `sequence` values do not correspond. Geometry against
        // the cell's own spans works where identity cannot.
        //
        // A tier that applies is **decisive** for its table: it answers both ways,
        // so the span it declines is left to prose rather than falling through to a
        // rule that would suppress it and leave it rendered by nobody.
        let mut undecided: Vec<usize> = Vec::with_capacity(tables.len());
        for (i, table) in tables.iter().enumerate() {
            let facts = &self.facts[i];
            // Tier 1 — marked content. Exact for tagged PDFs, and the same test
            // `extract_text` applies.
            let table_has_mcids = facts.has_mcids;
            //
            // A shared identifier claims a run only inside the table. §14.7.4.2
            // makes a marked-content sequence the unit a structure element owns,
            // but nothing makes one as small as a cell: a producer that wraps the
            // whole page in one `/P <</MCID 0>> BDC` gives every run on it the
            // identifier the cells carry, and the table then claimed the
            // paragraphs around it, emitting runs it does not hold in neither.
            if table_has_mcids {
                if let Some(mcid) = span.span.mcid {
                    let inside = table.bbox.as_ref().is_none_or(|b| {
                        const SLACK: f32 = 2.0;
                        sx >= b.x - SLACK
                            && sx <= b.x + b.width + SLACK
                            && sy >= b.y - SLACK
                            && sy <= b.y + b.height + SLACK
                    });
                    if inside && facts.mcids.contains(&mcid) {
                        return Some(i);
                    }
                    // A run the table renders as part of a cell's run: a script
                    // or a piece of a word set as its own marked-content sequence,
                    // which the cell's run took into itself and so carries the
                    // first piece's identifier only. Its centre lies inside the
                    // run the cell renders; printed again in prose, the glyphs
                    // came out twice.
                    let (cx, cy) =
                        (sx + span.span.bbox.width / 2.0, sy + span.span.bbox.height / 2.0);
                    if inside
                        && facts.members_by_y.reaching(cy, cy).any(|k| {
                            let t = &facts.members[k];
                            cx >= t.x && cx <= t.x + t.width && cy >= t.y && cy <= t.y + t.height
                        })
                    {
                        return Some(i);
                    }
                    continue;
                }
            }

            // Tier 2 — the cell's own ink. Claim the span only where the runs the
            // cell renders actually cover it, on the same line.
            let table_has_spans = facts.has_spans;
            if table_has_spans {
                // The run's inked part: blank advances before and after its
                // glyphs carry no ink (§9.4.4 — a space only moves the pen), and a
                // number right-aligned by leading spaces (`(   2) Tj`) would
                // otherwise be three blanks the cell's digit cannot cover.
                //
                // Coverage is counted glyph by glyph, over the glyphs alone: the
                // space between two words is no glyph either, and word spacing
                // (`Tw`, §9.3.3) can make it a column wide — a row of values set
                // as one run, `- 1 1`, was mostly gap and no cell covered half of
                // its extent, so it was printed again after the table.
                let band = span.span.font_size.max(1.0) * 0.5;
                // The runs of the cells on the span's line. The largest
                // coverage of each glyph is the same whichever order they are
                // taken in, so the index's order does not matter.
                let members: Vec<(f32, f32)> = facts
                    .members_by_y
                    .reaching(sy - band, sy + band)
                    .map(|k| &facts.members[k])
                    .filter(|m| (m.y - sy).abs() <= band)
                    .map(|m| (m.x, m.x + m.width))
                    .collect();
                let (mut ink, mut covered) = (0.0f32, 0.0f32);
                for (g0, g1) in inked_glyphs(&span.span) {
                    ink += g1 - g0;
                    covered += members
                        .iter()
                        .map(|&(m0, m1)| (g1.min(m1) - g0.max(m0)).max(0.0))
                        .fold(0.0f32, f32::max);
                }
                if ink > 0.0 && covered >= ink * 0.5 {
                    return Some(i);
                }
                continue;
            }

            // Tier 3 — a table whose cells carry neither MCIDs nor spans
            // (MCID-built tables and unit-test fixtures). The legacy geometric rule
            // is all there is.
            undecided.push(i);
        }

        for i in undecided {
            let table = &tables[i];
            let Some(ref bbox) = table.bbox else { continue };
            let tolerance = 2.0;
            let in_outer_bbox = sx >= bbox.x - tolerance
                && sx <= bbox.x + bbox.width + tolerance
                && sy >= bbox.y - tolerance
                && sy <= bbox.y + bbox.height + tolerance;
            if !in_outer_bbox {
                continue;
            }
            // Span is geometrically inside the table — verify a cell will
            // own it.  Walks all rows / cells once; tables that get through
            // is_real_grid are typically small enough (≤30 rows × ≤25 cols)
            // that this is negligible vs. the cost of running the conversion.
            //
            // Special case: a Table with no cell bboxes at all (e.g. when
            // built from MCID-based tagged-PDF extraction, or in unit-test
            // fixtures) carries the rendering responsibility wholesale —
            // there is no per-cell layout to consult.  Fall back to the
            // outer-bbox containment for that case so we don't silently
            // skip the table rendering.
            let facts = &self.facts[i];
            let has_any_cell_bbox = facts.has_any_cell_bbox;
            if !has_any_cell_bbox {
                return Some(i);
            }
            let span_owned = facts
                .cells_by_y
                .reaching(sy - tolerance, sy + tolerance)
                .any(|k| {
                    let cb = &facts.cells[k];
                    sx >= cb.x - tolerance
                        && sx <= cb.x + cb.width + tolerance
                        && sy >= cb.y - tolerance
                        && sy <= cb.y + cb.height + tolerance
                });
            if span_owned {
                return Some(i);
            }
            // Span sits in the outer bbox but no cell claims it; fall through
            // to paragraph flow so the content is not silently dropped.
        }
        None
    }
}

/// Post-process rendered text to merge key-value pairs that were split across
/// lines due to column-based reading order.
///
/// Detects the pattern where a text label (e.g. "Grand Total") appears on one
/// line and its corresponding value (e.g. "$750.00") appears alone on the next
/// line.  When detected, the two lines are merged into one with a separating
/// space (e.g. "Grand Total $750.00").
///
/// A line is considered a "value" if it is short (< 30 chars), starts with a
/// digit, currency symbol, or parenthesized number, and does not look like a
/// sentence continuation.  A line is considered a "label" if it ends with
/// alphabetic text (no trailing punctuation that would indicate a complete
/// sentence).
/// Whether two runs are pieces of one word: on one baseline, at one size,
/// the second starting where the first ends — within a fifth of an em, or
/// back over it by its kerning — between two letters or digits. A title
/// whose initials are runs of their own (`T` + `he`) is such a word.
pub(crate) fn runs_form_one_word(a: &crate::layout::TextSpan, b: &crate::layout::TextSpan) -> bool {
    let size = a.font_size.max(b.font_size).max(1.0);
    let gap = b.bbox.x - (a.bbox.x + a.bbox.width);
    (a.bbox.y - b.bbox.y).abs() <= size * 0.2
        && (a.font_size - b.font_size).abs() <= size * 0.05
        && gap <= size * 0.2
        && gap >= -a.bbox.width.min(size * 0.5)
        && a.text
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric)
        && b.text.chars().next().is_some_and(char::is_alphanumeric)
}

/// Whether a list label is a multi-level number — `1.1`, `2.3.4`, `A.1` —
/// whose levels a separator joins between two letters or digits: it gives
/// more than the one number a list's declared numbering generates. A single
/// marker (`1.`, `(a)`, `[1]`, `xviii.`) is not.
pub(crate) fn is_multi_level_number(label: &str) -> bool {
    let core: Vec<char> = label
        .trim()
        .trim_end_matches(['.', ')', ':'])
        .chars()
        .collect();
    core.windows(3)
        .any(|w| w[1] == '.' && w[0].is_alphanumeric() && w[2].is_alphanumeric())
}

pub(crate) fn merge_key_value_pairs(text: &str) -> String {
    merge_label_and_value_lines(text, |line| line.into(), |_| false)
}

/// [`merge_key_value_pairs`] of Markdown, whose lines are judged by what they
/// show, without the escapes, leaving apart a value line the converter knows
/// to stand apart (`keep_apart`): one it set below the line before by more
/// than the text's line pitch, which is no value split from its label by
/// reading order.
pub(crate) fn merge_key_value_pairs_except(
    text: &str,
    keep_apart: impl Fn(&str) -> bool,
) -> String {
    merge_label_and_value_lines(text, without_markdown_escapes, keep_apart)
}

/// `line` without the backslashes that escape what follows them (CommonMark
/// §2.4: an ASCII punctuation character).
fn without_markdown_escapes(line: &str) -> std::borrow::Cow<'_, str> {
    if !line.contains('\\') {
        return line.into();
    }
    let mut shown = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match chars.peek() {
            Some(&next) if c == '\\' && next.is_ascii_punctuation() => {
                shown.push(next);
                chars.next();
            },
            _ => shown.push(c),
        }
    }
    shown.into()
}

/// Joins each value line to the label line above it, telling both by what
/// `shown` gives for a line.
fn merge_label_and_value_lines(
    text: &str,
    shown: impl Fn(&str) -> std::borrow::Cow<'_, str>,
    keep_apart: impl Fn(&str) -> bool,
) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 2 {
        return text.to_string();
    }
    let shown: Vec<_> = lines.iter().map(|line| shown(line)).collect();

    // Determine which lines are "value-only" lines that should merge upward.
    // A value line is short and starts with a digit, $, (, -, or similar
    // numeric indicator.
    fn is_value_line(line: &str) -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.chars().count() > 30 {
            return false;
        }
        // A markdown list item (bullet or ordered marker like "1. Finalize")
        // is never a value — merging it into the line above would glue a list
        // item onto a heading or label.
        if is_ordered_list_marker(trimmed).is_some() || starts_with_bullet(trimmed) {
            return false;
        }
        // A range enumerator opening a line (`11-14. Two friends meet`) is a
        // contents entry's number, not a value.
        if is_range_enumerator(trimmed) {
            return false;
        }
        // Nor is an enumerator alone (`2.`, `b)`): the label of a list item
        // with no body, which merged onto the item before it
        // (`1. first entry 2.`).
        if !trimmed.contains(char::is_whitespace)
            && is_ordered_list_marker(&format!("{trimmed} x")).is_some()
        {
            return false;
        }
        // Multi-word prose that ends a sentence is a paragraph, not a value,
        // no matter what it starts with ("2024 was a record year.").
        if trimmed.ends_with(['.', '!', '?']) && crate::text::script_class::word_count(trimmed) >= 3
        {
            return false;
        }
        let mut chars = trimmed.chars();
        let first = chars.next().unwrap();
        match first {
            '0'..='9' | '$' | '€' | '£' | '¥' | '(' => true,
            // '-' / '.' indicate a value ("-$42.50", "-50", ".50") unless
            // followed by a space — i.e. a markdown list bullet "- ", which must
            // NOT merge a list item into the line above it (e.g. a heading).
            '-' | '.' => !matches!(chars.next(), Some(' ') | None),
            _ => false,
        }
    }

    // A label line: non-empty, ends with a word character (letter or digit),
    // does not end with sentence-terminal punctuation.  We also reject lines
    // that are themselves value-only (to avoid merging two values).
    fn is_label_line(line: &str) -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return false;
        }
        // A markdown heading is a complete block in its own right — it
        // labels the section below it, never a value line.
        if trimmed.starts_with('#') {
            return false;
        }
        // Must not itself be a value-only line
        if is_value_line(line) {
            return false;
        }
        // Last non-whitespace character should be alphanumeric or ')' or ':'
        // (not sentence-ending like '.', '!', '?')
        let last = trimmed.chars().next_back().unwrap();
        last.is_alphanumeric() || last == ')' || last == ':'
    }

    let mut result = String::with_capacity(text.len());
    let mut i = 0;
    while i < lines.len() {
        // Pattern 1: label immediately followed by value (no blank line)
        if i + 1 < lines.len() && is_label_line(&shown[i]) && is_value_line(&shown[i + 1]) {
            result.push_str(lines[i].trim_end());
            result.push(' ');
            result.push_str(lines[i + 1].trim_start());
            result.push('\n');
            i += 2;
        }
        // Pattern 2: label, blank line, value (paragraph break between them)
        else if i + 2 < lines.len()
            && is_label_line(&shown[i])
            && lines[i + 1].trim().is_empty()
            && is_value_line(&shown[i + 2])
            && !keep_apart(shown[i + 2].trim())
        {
            result.push_str(lines[i].trim_end());
            result.push(' ');
            result.push_str(lines[i + 2].trim_start());
            result.push('\n');
            i += 3;
        } else {
            result.push_str(lines[i]);
            result.push('\n');
            i += 1;
        }
    }

    // Restore the exact trailing-newline count of the original input.
    // `text.lines()` strips all trailing empty lines, so we count them here
    // and re-append them after processing.
    let orig_trailing_newlines = text.chars().rev().take_while(|&c| c == '\n').count();
    // Strip any trailing newlines we added, then re-append the original count.
    while result.ends_with('\n') {
        result.pop();
    }
    for _ in 0..orig_trailing_newlines {
        result.push('\n');
    }

    result
}

/// Create a converter based on the output format name.
///
/// An unknown format is an error naming it, as an unknown stream filter is
/// (`create_decoder`), not an absence a caller has to turn into one.
pub fn create_converter(format: &str) -> crate::error::Result<Box<dyn OutputConverter>> {
    match format.to_lowercase().as_str() {
        "markdown" | "md" => Ok(Box::new(MarkdownOutputConverter::new())),
        "html" => Ok(Box::new(HtmlOutputConverter::new())),
        "text" | "plain" | "txt" => Ok(Box::new(PlainTextConverter::new())),
        _ => Err(crate::error::Error::Unsupported(format!("output format {format}"))),
    }
}

#[cfg(test)]
#[path = "_tests/mod__tests.rs"]
mod tests;

#[cfg(test)]
#[path = "_tests/mod__span_ownership_tests.rs"]
mod span_ownership_tests;

/// The visible text of a cell, by the same span walk `render_cell_html`
/// performs — same gap rule, same `push_span_text` — but without the
/// escaping and the `<strong>`/`<em>` wrappers.
///
/// This exists so the orphan-recovery guard can ask "will the table
/// already show these glyphs?" against the string the table actually
/// shows, rather than against `cell.text`, which the renderer does not
/// use when the cell carries spans.
pub(crate) fn cell_plain_text(cell: &crate::structure::table_extractor::TableCell) -> String {
    if cell.spans.is_empty() {
        return cell.text.trim().to_string();
    }
    let mut out = String::new();
    for (i, span) in cell.spans.iter().enumerate() {
        if i > 0 {
            let prev = &cell.spans[i - 1];
            let already_has_space = out.ends_with(' ') || span.text.starts_with(' ');
            let needs_break = has_horizontal_gap(prev, span) || spans_are_stacked(prev, span);
            if needs_break && !already_has_space {
                out.push(' ');
            }
        }
        crate::document::PdfDocument::push_span_text(&mut out, span);
    }
    out
}

/// The glyph sequence of a string, with every whitespace character removed.
///
/// Both converters compare a flow span against what a table already renders,
/// and the two sides legitimately disagree about where the spaces fall: a cell
/// builder joins its member spans with a space where the flow assembler joins
/// the same glyphs with none. The glyphs are the content; the spacing is each
/// side's rendering choice.
pub(crate) fn glyph_sequence(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

/// The glyphs of each row of a table (its cells' text, whitespace left out),
/// for asking whether a run's glyphs stand in one row: the orphan check of
/// the converters.
///
/// A row's glyphs are its cells' glyphs one after another, so a run whose
/// glyphs are a cell's is in that row, found in the set of the cells' glyphs
/// without a search; any other run is searched for in every row. Searching
/// every row for every run a table holds cost O(runs × rows).
pub(crate) struct RowGlyphs {
    rows: Vec<String>,
    cells: std::collections::HashSet<String>,
}

impl RowGlyphs {
    pub(crate) fn new(table: &Table) -> Self {
        let mut cells = std::collections::HashSet::new();
        let rows = table
            .rows
            .iter()
            .map(|r| {
                let mut row = String::new();
                for c in &r.cells {
                    let g = glyph_sequence(&cell_plain_text(c));
                    row.push_str(&g);
                    cells.insert(g);
                }
                row
            })
            .collect();
        Self { rows, cells }
    }

    /// Whether some row holds `glyphs`, as `rows.iter().any(|r| r.contains(glyphs))`.
    pub(crate) fn hold(&self, glyphs: &str) -> bool {
        if !glyphs.is_empty() && self.cells.contains(glyphs) {
            crate::work::add(crate::work::Work::TableMembers, 1);
            return true;
        }
        crate::work::add(crate::work::Work::TableMembers, self.rows.len());
        self.rows.iter().any(|r| r.contains(glyphs))
    }
}

#[cfg(test)]
#[path = "_tests/mod__page_seam_tests.rs"]
mod page_seam_tests;

#[cfg(test)]
#[path = "_tests/mod__chrome_paragraph_tests.rs"]
mod chrome_paragraph_tests;
