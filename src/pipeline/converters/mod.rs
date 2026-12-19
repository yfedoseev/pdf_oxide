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

/// Does a line of text end in a leader run, with or without the number a
/// contents entry ends in? Such a line is a whole entry: the line after it
/// opens another. A run of three glyphs counts only beside an entry number;
/// bare, three dots are a prose ellipsis. A layout heuristic: the
/// specification has no contents pages.
pub(crate) fn ends_with_a_leader(line: &str) -> bool {
    let t = line.trim_end();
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
            .count()
            >= 5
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
        .count();
    // A short run is an ellipsis unless an entry number follows it.
    leaders >= 5 || (leaders >= 3 && without_number.len() != t.len())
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

pub(crate) fn is_safe_link_uri(uri: &str) -> bool {
    let lower = uri.trim_start().to_ascii_lowercase();
    [
        "http://", "https://", "mailto:", "tel:", "ftp://", "ftps://",
    ]
    .iter()
    .any(|scheme| lower.starts_with(scheme))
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
    let mut rev = trimmed.chars().rev();
    if rev.next() != Some('-') {
        return false;
    }
    let attached = rev.next().is_some_and(|c| c != '-' && !c.is_whitespace());
    attached || trimmed.len() != line.len()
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
    let head = line.trim_end_matches(' ');
    let tail_starts = next.trim_start().chars().next()?;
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
        let mut lines: Vec<(f32, f32, f32)> = Vec::new();
        let mut size_of_line: Vec<f32> = Vec::new();
        let mut pieces_of_line: Vec<Vec<(f32, f32)>> = Vec::new();
        for (y, x0, x1, size) in runs {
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
        let columns = lines
            .iter()
            .map(|l| of_bucket.get(&bucket(l.1)).copied().unwrap_or((l.1, l.2)))
            .collect();
        Self {
            pitch,
            body,
            lines,
            columns,
        }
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
    pub(crate) fn gap_limit(&self, line_height: f32, ratio: f32) -> f32 {
        let limit = line_height * ratio;
        match self.pitch {
            Some(p) if p > limit && self.is_body_size(line_height) => p * 1.4,
            _ => limit,
        }
    }

    /// How far below the line before a wrapped line may stand: two sizes, or
    /// one and a half of the page's own pitch when that is more.
    pub(crate) fn wrap_drop_limit(&self, font_size: f32) -> f32 {
        let limit = 2.0 * font_size;
        match self.pitch {
            Some(p) if self.is_body_size(font_size) => limit.max(1.5 * p),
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
        let Some(pitch) = self.pitch else {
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
        let Some((at, _)) = self.line_at(prev.y, 0.5 * em) else {
            return false;
        };
        at > 0
            && self.lines[at - 1].0 - self.lines[at].0 >= 1.5 * pitch
            && self.lines[at].2 <= self.columns[at].1 - 4.0 * em
    }

    /// Whether `current`, the first run of a line, opens a paragraph by its
    /// indent: it stands one to four sizes in from the page's left margin,
    /// the line before began at the margin, and that line ended well short of
    /// the page's right edge.
    pub(crate) fn indent_opens(&self, current: &TextSpan, previous: &TextSpan) -> bool {
        let em = current.font_size.max(previous.font_size).max(1.0);
        let (cur, prev) = (current.page_bbox(), previous.page_bbox());
        let Some((at, line)) = self.line_at(prev.y, 0.5 * em) else {
            return false;
        };
        // The margin and the right edge of the column the line before is in.
        let (left, right) = self.columns[at];
        let indent = cur.x - left;
        // On a page whose lines are set wider apart than the paragraph limit,
        // each line used to be a paragraph of its own: a line that ends a
        // sentence short of the right edge still ends its paragraph, indent or
        // no. Elsewhere a paragraph that is not set apart is marked by indent.
        let wide = self.pitch.is_some_and(|p| p > 1.5 * em) && self.is_body_size(em);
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
        if wide {
            far_short || (short && ends_sentence)
        } else {
            short && ends_sentence
        }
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
    merge_key_value_pairs_except(text, |_| false)
}

/// [`merge_key_value_pairs`], leaving apart a value line the converter knows
/// to stand apart (`keep_apart`): one it set below the line before by more
/// than the text's line pitch, which is no value split from its label by
/// reading order.
pub(crate) fn merge_key_value_pairs_except(
    text: &str,
    keep_apart: impl Fn(&str) -> bool,
) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 2 {
        return text.to_string();
    }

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
        if i + 1 < lines.len() && is_label_line(lines[i]) && is_value_line(lines[i + 1]) {
            result.push_str(lines[i].trim_end());
            result.push(' ');
            result.push_str(lines[i + 1].trim_start());
            result.push('\n');
            i += 2;
        }
        // Pattern 2: label, blank line, value (paragraph break between them)
        else if i + 2 < lines.len()
            && is_label_line(lines[i])
            && lines[i + 1].trim().is_empty()
            && is_value_line(lines[i + 2])
            && !keep_apart(lines[i + 2].trim())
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
mod tests {
    use super::*;

    /// A page's paragraph styles are those of lines whose sentence runs on
    /// into the next line at their left edge; a regular-weight run in one is
    /// body text wherever it stands, a run in another size or bold is not.
    #[test]
    fn test_a_run_in_the_pages_paragraph_style_is_body_text() {
        let run = |text: &str, x: f32, y: f32, size: f32, weight: crate::layout::FontWeight| {
            OrderedTextSpan::new(
                TextSpan {
                    text: text.to_string(),
                    bbox: crate::geometry::Rect::new(x, y, 300.0, size),
                    font_size: size,
                    font_weight: weight,
                    font_name: "ABCDEF+Serif".to_string(),
                    ..Default::default()
                },
                0,
            )
        };
        use crate::layout::FontWeight::{Bold, Normal};
        let lone = |r: OrderedTextSpan| {
            let mut page = vec![
                run("a paragraph set at twelve points that", 72.0, 600.0, 12.0, Normal),
                run("runs on into its next line here", 72.0, 586.0, 12.0, Normal),
            ];
            page.push(r);
            page
        };
        let check = |page: &[OrderedTextSpan], at: usize| {
            let sorted: Vec<&OrderedTextSpan> = page.iter().collect();
            in_paragraph_style(&paragraph_styles(&sorted), &sorted, at)
        };
        // A one-line note in the style, its subset tag another one.
        let mut note = run("* a one-line note", 72.0, 500.0, 12.0, Normal);
        note.span.font_name = "GHIJKL+Serif".to_string();
        assert!(check(&lone(note), 2));
        assert!(!check(&lone(run("Title", 72.0, 700.0, 18.0, Normal)), 2));
        assert!(!check(&lone(run("Label", 72.0, 700.0, 12.0, Bold)), 2));
        // A subhead opening its line in another face keeps its level.
        let mut subhead = run("Subhead", 72.0, 700.0, 12.0, Normal);
        subhead.span.font_name = "Sans".to_string();
        assert!(!check(&lone(subhead), 2), "another face");
        // A link in mid-line, in another colour, is in the prose's style.
        let mut page = lone(run("a line of prose with a", 72.0, 520.0, 12.0, Normal));
        let mut link = run("link", 300.0, 520.0, 12.0, Normal);
        link.span.color = crate::model::Color::new(0.0, 0.0, 0.8);
        page.push(link);
        assert!(check(&page, 3), "a mid-line link");
    }

    /// A run of three or more of one bullet glyph is content (a rating row),
    /// not a list marker; one glyph, or a pair drawn twice, is a marker.
    #[test]
    fn test_a_run_of_three_bullet_glyphs_is_not_a_bullet() {
        assert!(starts_with_bullet_glyph("\u{2022} item"));
        assert!(starts_with_bullet_glyph("\u{2022}\u{2022} item"));
        assert!(!starts_with_bullet_glyph("\u{2022}\u{2022}\u{2022} Rust"));
        assert!(!starts_with_bullet_glyph("\u{25CF}\u{25CF}\u{25CF}\u{25CB}\u{25CB} Rust"));
    }

    /// An ellipsis with its full stop is prose, and only a numeral is an entry
    /// number: a word of roman letters is not.
    #[test]
    fn test_an_ellipsis_and_a_roman_looking_word_do_not_end_a_contents_entry() {
        assert!(!ends_with_a_leader("and then...."));
        // A page number directly against the leader run is the entry's number.
        assert!(ends_with_a_leader("Chapter 1.......................................1"));
        assert!(ends_with_a_leader("Chapter 2 . . . . . . . . . . . .14"));
        // ... but a short run beside digits is an ellipsis or a decimal.
        assert!(!ends_with_a_leader("and then...3"));
        assert!(!ends_with_a_leader("version 1.2"));
        assert!(!ends_with_a_leader("Total 12"));
        assert!(!ends_with_a_leader("Wait ... mild"));
        assert!(!ends_with_a_leader("Wait . . . vivid"));
        assert!(ends_with_a_leader("Methods ..... iv"));
        assert!(ends_with_a_leader("Methods ..... XIV"));
        assert!(ends_with_a_leader("Introduction ........ 5"));
    }

    fn marker(x: f32, y: f32, bottom: f32) -> ListMarker {
        ListMarker {
            x,
            y,
            size: 10.0,
            bottom,
            width: 2,
        }
    }

    /// Four indents of one step are four levels, each past its parent's
    /// content column; markers set at irregular places (centred lines) are
    /// not read for depth.
    #[test]
    fn test_regular_indents_are_levels_and_irregular_ones_are_not() {
        let stair = [
            marker(72.0, 700.0, 700.0),
            marker(90.0, 688.0, 688.0),
            marker(108.0, 676.0, 676.0),
            marker(126.0, 664.0, 664.0),
        ];
        let got = list_marker_depths(&stair);
        assert_eq!(got.iter().map(|d| d.0).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(got.iter().map(|d| d.1).collect::<Vec<_>>(), [0, 2, 4, 6]);
        let centred = [
            marker(150.0, 700.0, 700.0),
            marker(131.0, 688.0, 688.0),
            marker(188.0, 676.0, 676.0),
            marker(120.0, 664.0, 664.0),
            marker(171.0, 652.0, 652.0),
        ];
        assert!(list_marker_depths(&centred).iter().all(|d| *d == (0, 0)));
    }

    /// A body that wraps over many lines does not end the run: the next
    /// marker follows the end of the item, not its marker.
    #[test]
    fn test_a_long_item_body_does_not_end_the_list_run() {
        let items = [
            marker(72.0, 700.0, 700.0),
            marker(90.0, 688.0, 640.0),
            marker(90.0, 628.0, 628.0),
        ];
        assert_eq!(
            list_marker_depths(&items)
                .iter()
                .map(|d| d.0)
                .collect::<Vec<_>>(),
            [0, 1, 1]
        );
    }

    /// A line under the start of a full line's text wraps it, whatever group
    /// the order put it in; under a short line, set in from the text's start,
    /// under a stack of short labels or figures, under a table row, after a
    /// blank line, or after the only line of its group, it does not.
    #[test]
    fn test_a_line_under_a_full_lines_text_wraps_it() {
        let at = |text: &str, x: f32, y: f32, w: f32, group: usize| {
            OrderedTextSpan::new(
                crate::layout::TextSpan {
                    text: text.to_string(),
                    bbox: crate::geometry::Rect::new(x, y, w, 10.0),
                    font_size: 10.0,
                    ..Default::default()
                },
                0,
            )
            .with_group(group)
        };
        // A keyed entry's first line, then its second line run to the margin.
        let key = at("[K1] ", 72.0, 700.0, 36.0, 0);
        let first = at("the boat left the harbour at dawn", 130.0, 700.0, 410.0, 0);
        let second = at("and sailed along the coast", 130.0, 686.0, 250.0, 0);
        let rest = at("until the evening", 380.0, 686.0, 160.0, 0);
        let last = at("Noon, 1990.", 128.0, 672.0, 130.0, 1);
        let before = [&key, &first, &second, &rest];
        let edges = group_extents(&before);
        assert!(wraps_a_full_line(&before, &last, &edges));
        // The second line wraps the first, the key aside, under an earlier
        // entry's full line that sets the measure.
        let earlier = at("an earlier entry ends on a full line", 130.0, 728.0, 410.0, 0);
        let opening = [&earlier, &key, &first];
        assert!(wraps_a_full_line(&opening, &second, &group_extents(&opening)));
        // Under a short line, or set in by a paragraph indent, it does not.
        let short = at("a short last line.", 130.0, 686.0, 90.0, 0);
        assert!(!wraps_a_full_line(&[&key, &first, &short], &last, &edges));
        let indented = at("A new paragraph", 142.0, 672.0, 130.0, 1);
        assert!(!wraps_a_full_line(&before, &indented, &edges));
        // A stack of short labels at the margin is no text.
        let label_above = at("PUMP A INLET", 420.0, 714.0, 120.0, 13);
        let label = at("PUMP B INLET", 420.0, 700.0, 120.0, 13);
        let label_below = at("PUMP B OUTLET", 420.0, 686.0, 120.0, 14);
        let labels = [&label_above, &label];
        assert!(!wraps_a_full_line(&labels, &label_below, &group_extents(&labels)));
        // Nor is a column of figures.
        let figure_above = at("1,200,300", 470.0, 714.0, 70.0, 6);
        let figure = at("340,050", 470.0, 700.0, 70.0, 6);
        let figure_below = at("90,400", 470.0, 686.0, 70.0, 7);
        let figures = [&figure_above, &figure];
        assert!(!wraps_a_full_line(&figures, &figure_below, &group_extents(&figures)));
        // A table row reaches the margin with its cells a column gap apart;
        // the next row is no wrap of it.
        let head = at("Station 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17", 130.0, 658.0, 410.0, 0);
        let row_label = at("Quay", 130.0, 644.0, 30.0, 0);
        let cells = at("5,100 0 0 3,000 0 900 0 0", 300.0, 644.0, 240.0, 0);
        let next_row = at("Pier", 130.0, 630.0, 25.0, 1);
        let rows = [&head, &row_label, &cells];
        assert!(!wraps_a_full_line(&rows, &next_row, &group_extents(&rows)));
        // A list in a narrow column beside wider text in its group is no
        // full line, though it ends where the line above it does.
        let wide = at("a line of the text beside the list, at full measure", 72.0, 560.0, 300.0, 4);
        let entry_above = at("a keeper of the lighthouse on", 390.0, 564.0, 130.0, 4);
        let entry = at("the northern cape near the town", 390.0, 550.0, 132.0, 4);
        let next_entry = at("Another Keeper, Warden of", 390.0, 536.0, 118.0, 5);
        let list = [&wide, &entry_above, &entry];
        assert!(!wraps_a_full_line(&list, &next_entry, &group_extents(&list)));
        // A blank line of spaces is no wrap, nor a line past a blank line.
        let blank_line = at(" ", 130.0, 672.0, 2.7, 1);
        assert!(!wraps_a_full_line(&before, &blank_line, &edges));
        let after_blank = at("Dusk, 1991.", 128.0, 658.0, 130.0, 1);
        assert!(!wraps_a_full_line(&before, &after_blank, &edges));
        // A group of one line under a running head sets no margin.
        let head_line = at("A RUNNING HEAD", 400.0, 760.0, 140.0, 8);
        let alone = at("the only line of its paragraph, at the margin", 130.0, 700.0, 410.0, 9);
        let below = at("the next line", 130.0, 686.0, 140.0, 10);
        let lone = [&head_line, &alone];
        assert!(!wraps_a_full_line(&lone, &below, &group_extents(&lone)));
        // Right-to-left lines are left as they were.
        let rtl_above = at("\u{5d0}\u{5d1}\u{5d2}", 130.0, 714.0, 410.0, 11);
        let rtl = at("\u{5d0}\u{5d1}\u{5d2}", 130.0, 700.0, 410.0, 11);
        let rtl_next = at("\u{5d0}\u{5d1}\u{5d2}", 130.0, 686.0, 300.0, 12);
        let rtl_lines = [&rtl_above, &rtl];
        assert!(!wraps_a_full_line(&rtl_lines, &rtl_next, &group_extents(&rtl_lines)));
    }

    /// A bracketed label standing alone before a gapped run on its baseline
    /// opens an entry; a citation with no gap after it does not.
    #[test]
    fn test_a_label_with_a_gapped_run_beside_it_opens_an_entry() {
        let at = |text: &str, x: f32, w: f32| crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 700.0, w, 10.0),
            font_size: 10.0,
            ..Default::default()
        };
        let label = at("[AB09] ", 72.0, 36.0);
        assert!(opens_a_labelled_entry(&label, Some(&at("Ann Brown", 130.0, 50.0))));
        assert!(!opens_a_labelled_entry(&label, Some(&at("Ann Brown", 109.0, 50.0))));
        assert!(!opens_a_labelled_entry(
            &at("[12] shows", 72.0, 50.0),
            Some(&at("x", 130.0, 5.0))
        ));
        assert!(!opens_a_labelled_entry(&label, None));
    }

    /// A contents entry ends in a leader run (and its number); a prose
    /// ellipsis does not, and neither does a line with no leader at all.
    #[test]
    fn test_a_leader_run_ends_a_contents_entry_but_a_prose_ellipsis_does_not() {
        assert!(ends_with_a_leader("Introduction ........ 5"));
        assert!(ends_with_a_leader("Introduction ........"));
        assert!(ends_with_a_leader("Methods . . . iv"));
        assert!(!ends_with_a_leader("and so on..."));
        assert!(!ends_with_a_leader("wait for it . . ."));
        assert!(!ends_with_a_leader("The results are in Table 5"));
    }

    /// One row of bold cells is a heading laid out as a table only when it
    /// names a section: a number, then a title. A totals row is data.
    #[test]
    fn test_only_a_numbered_title_row_is_a_heading_layout() {
        use crate::structure::table_extractor::{Table, TableCell, TableRow};
        let one_row = |cells: &[&str]| {
            let mut row = TableRow::new(false);
            row.cells = cells
                .iter()
                .map(|t| {
                    let mut c = TableCell::new(t.to_string(), false);
                    c.spans = vec![TextSpan {
                        text: t.to_string(),
                        font_size: 10.0,
                        font_weight: crate::layout::FontWeight::Bold,
                        ..Default::default()
                    }];
                    c
                })
                .collect();
            let mut table = Table::new();
            table.rows.push(row);
            table
        };
        assert!(is_heading_layout_table(&one_row(&["6.1", "Network preparation"]), 9.0));
        assert!(is_heading_layout_table(&one_row(&["4.", "Results"]), 9.0));
        assert!(!is_heading_layout_table(&one_row(&["Total", "1,250.00"]), 9.0));
        assert!(!is_heading_layout_table(&one_row(&["2024", "1,250.00"]), 9.0));
        assert!(is_heading_layout_table(&one_row(&["1", "Introduction"]), 9.0));
        assert!(is_heading_layout_table(&one_row(&["12", "Appendix"]), 9.0));
        assert!(is_heading_layout_table(&one_row(&["A.1", "Appendix"]), 9.0));
        assert!(is_heading_layout_table(&one_row(&["IV.", "Results"]), 9.0));
    }

    /// A heading line whose geometry is not a number is neither demoted nor
    /// the cause of a panic: every comparison with it is false, so it keeps
    /// its tag.
    #[test]
    fn test_headings_with_non_finite_geometry_stay_headings() {
        let line = |y: f32, size: f32, width: f32, tag: Option<StructRole>| {
            let mut s = OrderedTextSpan::new(
                TextSpan {
                    text: "A line of text that is long enough".to_string(),
                    font_size: size,
                    bbox: crate::geometry::Rect::new(72.0, y, width, size),
                    ..Default::default()
                },
                0,
            );
            s.struct_role = tag;
            s
        };
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let spans = [
                line(700.0, 11.0, 400.0, None),
                line(680.0, bad, 400.0, Some(StructRole::Heading(1))),
                line(bad, 11.0, 100.0, Some(StructRole::Heading(1))),
            ];
            let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
            let body_text = headings_set_as_body_text(&refs);
            assert!(!body_text[1], "size {bad}");
            assert!(!body_text[2], "short line, baseline {bad}");
        }
    }

    #[test]
    fn test_page_anchor() {
        assert_eq!(page_anchor(0), "#page-1");
        assert!(is_page_anchor("#page-12"));
        assert!(!is_page_anchor("#page-"));
        assert!(!is_page_anchor("#page-1x"));
        assert!(!is_page_anchor("javascript:#page-1"));
        // Markdown keeps its scheme check: a page anchor is not a URL.
        assert!(!is_safe_link_uri("#page-1"));
    }

    /// RFC 3986 §5.4.1's normal examples.
    #[test]
    fn test_resolve_uri_reference() {
        let base = "http://a/b/c/d;p?q";
        for (r, want) in [
            ("g", "http://a/b/c/g"),
            ("./g", "http://a/b/c/g"),
            ("g/", "http://a/b/c/g/"),
            ("/g", "http://a/g"),
            ("//g", "http://g"),
            ("?y", "http://a/b/c/d;p?y"),
            ("g?y", "http://a/b/c/g?y"),
            ("#s", "http://a/b/c/d;p?q#s"),
            ("g#s", "http://a/b/c/g#s"),
            ("..", "http://a/b/"),
            ("../g", "http://a/b/g"),
            ("../..", "http://a/"),
            ("../../g", "http://a/g"),
            ("", "http://a/b/c/d;p?q"),
            ("https://x/y", "https://x/y"),
        ] {
            assert_eq!(resolve_uri_reference(base, r), want, "{r}");
        }
        // A base that is not absolute leaves the reference alone.
        assert_eq!(resolve_uri_reference("docs/", "a.html"), "a.html");
    }

    #[test]
    fn test_create_converter_markdown() {
        let converter = create_converter("markdown").unwrap();
        assert_eq!(converter.name(), "MarkdownOutputConverter");
        assert_eq!(converter.mime_type(), "text/markdown");
    }

    #[test]
    fn test_create_converter_html() {
        let converter = create_converter("html").unwrap();
        assert_eq!(converter.name(), "HtmlOutputConverter");
        assert_eq!(converter.mime_type(), "text/html");
    }

    #[test]
    fn test_create_converter_text() {
        let converter = create_converter("text").unwrap();
        assert_eq!(converter.name(), "PlainTextConverter");
        assert_eq!(converter.mime_type(), "text/plain");
    }

    #[test]
    fn test_create_converter_unknown() {
        // An unknown format is an error that names it, as an unknown filter is.
        match create_converter("unknown") {
            Err(crate::error::Error::Unsupported(what)) => assert!(what.contains("unknown")),
            other => panic!("expected an unsupported-format error, got {:?}", other.map(|_| ())),
        }
    }

    // ========================================================================
    // Key-value pair merging tests
    // ========================================================================

    #[test]
    fn test_key_value_pair_merging_basic() {
        let input = "Grand Total\n$750.00\nNet Amount\n$250.00\n";
        let expected = "Grand Total $750.00\nNet Amount $250.00\n";
        assert_eq!(merge_key_value_pairs(input), expected);
    }

    #[test]
    fn test_a_value_line_that_opens_with_a_run_kept_apart_is_not_joined() {
        let input = "- Third byte: the device returns the low byte\n\n3.3 V **Part** VDD\n";
        let kept = merge_key_value_pairs_except(input, |line| line.starts_with("3.3 V"));
        assert_eq!(kept, input);
        // Without the run kept apart, the pass joins the pair as before.
        let joined = merge_key_value_pairs_except("Grand Total\n\n$750.00\n", |_| false);
        assert_eq!(joined, "Grand Total $750.00\n");
    }

    #[test]
    fn test_key_value_pair_merging_no_false_positive_on_sentences() {
        // Lines ending with period should not be treated as labels.
        let input = "This is a sentence.\n$100.00\n";
        assert_eq!(merge_key_value_pairs(input), input);
    }

    #[test]
    fn test_key_value_pair_merging_negative_numbers() {
        let input = "Balance Due\n-$42.50\n";
        let expected = "Balance Due -$42.50\n";
        assert_eq!(merge_key_value_pairs(input), expected);
    }

    #[test]
    fn test_key_value_pair_merging_plain_numbers() {
        let input = "Account Number\n434508032\n";
        let expected = "Account Number 434508032\n";
        assert_eq!(merge_key_value_pairs(input), expected);
    }

    #[test]
    fn test_a_markdown_link_destination_is_safe_and_cannot_break_out() {
        assert_eq!(
            markdown_link_destination("https://a.example/x y(1)"),
            Some("https://a.example/x%20y%281%29".to_string())
        );
        assert_eq!(markdown_link_destination("javascript:alert(1)"), None);
        assert_eq!(markdown_link_destination("https://a.example/\n# x"), None);
        assert_eq!(
            markdown_link_destination("https://a.example/<b>\"`[]"),
            Some("https://a.example/%3Cb%3E%22%60%5B%5D".to_string())
        );
    }

    #[test]
    fn test_is_safe_link_uri_allows_navigable_and_rejects_active_content() {
        for ok in [
            "https://example.com",
            "http://x",
            "mailto:a@b.com",
            "tel:+15551234",
            "FTP://h",
        ] {
            assert!(is_safe_link_uri(ok), "{ok} should be allowed");
        }
        for bad in [
            "javascript:alert(1)",
            "  javascript:alert(1)",
            "JavaScript:alert(1)",
            "data:text/html,<script>",
            "vbscript:msgbox",
            "file:///etc/passwd",
            "relative/path",
            "",
        ] {
            assert!(!is_safe_link_uri(bad), "{bad} should be rejected");
        }
    }

    /// Runs under the placeholder a font that names itself nowhere is
    /// reported under are one face when one font drew them and two when two
    /// did; a name is one face with itself and with its subset-tagged forms.
    #[test]
    fn test_runs_under_the_unnamed_font_placeholder_are_told_apart_by_their_font() {
        let unnamed = crate::fonts::font_dict::UNNAMED_FONT;
        let run = |font_key: u32| TextSpan {
            font_name: unnamed.to_string(),
            font_key,
            ..TextSpan::default()
        };
        assert!(same_face_of(&run(1), &run(1)), "one font is one face");
        assert!(!same_face_of(&run(1), &run(2)), "two fonts are two faces");
        let named = TextSpan {
            font_name: "Helvetica".to_string(),
            ..TextSpan::default()
        };
        assert!(!same_face_of(&run(1), &named), "a nameless font is not a named one");
        assert!(!same_face_of(&run(0), &run(1)), "an unkeyed run is not a keyed font's");
        // The same, by font rather than by face.
        assert!(same_font_of(&run(1), &run(1)));
        assert!(!same_font_of(&run(1), &run(2)));
        assert!(
            !same_font_of(
                &named,
                &TextSpan {
                    font_name: "ABCDEF+Helvetica".to_string(),
                    ..TextSpan::default()
                }
            ),
            "two subsets are two fonts, though one face"
        );
        assert!(same_face(unnamed, unnamed));
        assert!(same_face("ABCDEF+Helvetica", "GHIJKL+Helvetica"));
        assert!(!same_face("Helvetica", "Courier"));
    }

    #[test]
    fn test_key_value_merge_does_not_glue_list_items_to_headings() {
        // A heading/label must not absorb the following list item, whether
        // the item is a bullet ("- ...") or an ordered marker ("1. ...").
        let bullet = "## Highlights\n- Revenue grew steadily.\n";
        assert_eq!(merge_key_value_pairs(bullet), bullet, "bullet item glued");
        let ordered = "## Next Steps\n1. Finalize the budget.\n";
        assert_eq!(merge_key_value_pairs(ordered), ordered, "ordered item glued");
    }

    #[test]
    fn test_a_line_opening_with_a_range_enumerator_is_not_merged_upward() {
        let entry = "Part one\n11-14. Two friends meet\n";
        assert_eq!(merge_key_value_pairs(entry), entry);
        // A bare number after a label is still its value.
        assert_eq!(merge_key_value_pairs("Total\n11-14\n"), "Total 11-14\n");
    }

    #[test]
    fn test_key_value_pair_merging_skips_long_values() {
        // A long "value" line should not be merged (it is probably a paragraph).
        let input = "Introduction\nThis is a full paragraph of text that continues.\n";
        assert_eq!(merge_key_value_pairs(input), input);
    }

    #[test]
    fn test_key_value_pair_merging_preserves_blank_lines() {
        let input = "Section A\n\nTotal\n$100\n";
        let expected = "Section A\n\nTotal $100\n";
        assert_eq!(merge_key_value_pairs(input), expected);
    }

    #[test]
    fn test_key_value_pair_merging_consecutive_pairs() {
        let input = "Subtotal\n$200.00\nTax\n$18.00\nTotal\n$218.00\n";
        let expected = "Subtotal $200.00\nTax $18.00\nTotal $218.00\n";
        assert_eq!(merge_key_value_pairs(input), expected);
    }

    #[test]
    fn test_key_value_pair_merging_euro_and_pound() {
        let input = "Price\n€49.99\nShipping\n£5.00\n";
        let expected = "Price €49.99\nShipping £5.00\n";
        assert_eq!(merge_key_value_pairs(input), expected);
    }

    #[test]
    fn test_key_value_pair_merging_parenthesized_negative() {
        let input = "Net Loss\n(1,234.56)\n";
        let expected = "Net Loss (1,234.56)\n";
        assert_eq!(merge_key_value_pairs(input), expected);
    }

    #[test]
    fn test_key_value_pair_merging_no_merge_value_value() {
        // Two consecutive value-only lines should not merge.
        let input = "$100\n$200\n";
        assert_eq!(merge_key_value_pairs(input), input);
    }

    /// An enumerator alone is a list item with a label and no body: it starts
    /// its own line, not the end of the item above. A number is still a value.
    #[test]
    fn test_an_enumerator_alone_is_not_a_value() {
        for input in [
            "1. first entry\n2.\n3. third entry\n",
            "a) first entry\n\nb)\n",
        ] {
            assert_eq!(merge_key_value_pairs(input), input);
        }
        assert_eq!(merge_key_value_pairs("Quantity\n2\n"), "Quantity 2\n");
    }

    #[test]
    fn test_key_value_pair_merging_empty_input() {
        assert_eq!(merge_key_value_pairs(""), "");
        assert_eq!(merge_key_value_pairs("single line\n"), "single line\n");
    }

    // ========================================================================
    // has_horizontal_gap CJK suppression tests
    // ========================================================================

    /// A cell's run is linked where linked pieces of one target cover it,
    /// each stretch counted once, a neighbour's sliver aside; a run covered
    /// in part, crossed by another target, on another line, or of several
    /// lines with one linked, is not.
    #[test]
    fn test_a_run_is_linked_where_one_targets_pieces_cover_it() {
        let rect = crate::geometry::Rect::new;
        let piece = |x: f32, w: f32, uri: &str| {
            let mut s = OrderedTextSpan::new(
                crate::layout::TextSpan {
                    text: "x".into(),
                    bbox: rect(x, 100.0, w, 10.0),
                    ..Default::default()
                },
                0,
            );
            s.link_uri = Some(std::sync::Arc::from(uri));
            s
        };
        let run = |x: f32, w: f32, y: f32| crate::layout::TextSpan {
            text: "x".into(),
            bbox: rect(x, y, w, 10.0),
            ..Default::default()
        };
        let pieces = [
            piece(100.0, 60.0, "https://a.example/one"),
            piece(160.0, 40.0, "https://a.example/one"),
            piece(300.0, 50.0, "https://a.example/two"),
            piece(350.0, 50.0, "https://a.example/three"),
        ];
        let links = run_links(pieces.iter());
        assert_eq!(
            links.of(&run(100.0, 100.0, 100.0)).map(|u| &**u),
            Some("https://a.example/one")
        );
        assert!(links.of(&run(100.0, 200.0, 100.0)).is_none(), "linked in part");
        assert!(links.of(&run(300.0, 100.0, 100.0)).is_none(), "two targets");
        assert!(links.of(&run(100.0, 100.0, 140.0)).is_none(), "another line");
        assert!(run_links([].iter()).of(&run(100.0, 100.0, 100.0)).is_none());

        // A run of two lines, its first line linked: plain.
        let tall = crate::layout::TextSpan {
            text: "x".into(),
            bbox: rect(100.0, 95.0, 100.0, 20.0),
            font_size: 8.0,
            ..Default::default()
        };
        assert!(links.of(&tall).is_none(), "one line of two linked");
        // One line with a small superscript cut as a piece of its own.
        let mut sup = piece(895.0, 5.0, "https://a.example/seven");
        sup.span.bbox = rect(895.0, 104.0, 5.0, 6.0);
        let marked = [piece(800.0, 95.0, "https://a.example/seven"), sup];
        let line = crate::layout::TextSpan {
            text: "x".into(),
            bbox: rect(800.0, 100.0, 100.0, 12.0),
            font_size: 10.0,
            ..Default::default()
        };
        assert_eq!(
            run_links(marked.iter()).of(&line).map(|u| &**u),
            Some("https://a.example/seven"),
            "a superscript's piece leaves one line linked"
        );
        // Half the run linked, its piece drawn twice: still half.
        let twice = [
            piece(500.0, 50.0, "https://a.example/four"),
            piece(500.0, 50.0, "https://a.example/four"),
        ];
        assert!(
            run_links(twice.iter())
                .of(&run(500.0, 100.0, 100.0))
                .is_none(),
            "drawn twice"
        );
        // A neighbour's piece reaching over by a sliver leaves the link.
        let sliver = [
            piece(600.0, 100.0, "https://a.example/five"),
            piece(699.5, 60.0, "https://a.example/six"),
        ];
        assert_eq!(
            run_links(sliver.iter())
                .of(&run(600.0, 100.0, 100.0))
                .map(|u| &**u),
            Some("https://a.example/five")
        );
    }

    /// Build a minimal TextSpan for gap tests.
    ///
    /// `x` is the left edge of the span, `w` is its width, `text` is the
    /// content.  Font size is set to 10 so that the 0.15em threshold = 1.5.
    fn make_span(x: f32, w: f32, text: &str) -> crate::layout::TextSpan {
        crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 0.0, w, 10.0),
            font_size: 10.0,
            ..Default::default()
        }
    }

    /// Symbol and Wingdings bullets, given as their private-use code points,
    /// are list markers; another private-use code (a symbol font's letter) is
    /// not.
    #[test]
    fn test_symbol_font_bullets_are_list_markers() {
        let span = |text: &str, font: &str| TextSpan {
            text: text.to_string(),
            font_name: font.to_string(),
            ..Default::default()
        };
        // Symbol's bullet in any font; the Wingdings bullets in Wingdings.
        assert!(is_bullet_span("\u{F0B7}"));
        assert!(span_is_bullet(&span(" \u{F06E} ", "ABCDEF+Wingdings-Regular")));
        assert!(span_starts_with_bullet(&span("\u{F06C} item", "Wingdings")));
        // The same codes in the Symbol font are Greek letters.
        assert!(!span_is_bullet(&span("\u{F06C}", "Symbol")));
        assert!(!span_starts_with_bullet(&span("\u{F06E} = 3", "SymbolMT")));
        assert!(!is_bullet_span("\u{F06E}"));
        assert!(!is_bullet_span("\u{F041}"));
    }

    /// A change of font a tenth of an em or more after a run of the same size
    /// is a word space, under the generic threshold; the same gap in one font,
    /// a contact across fonts, or a smaller script, is not.
    /// Body-sized text after a label ends the heading; a run as large as a
    /// display heading is part of it.
    #[test]
    fn test_a_run_in_label_needs_body_sized_text_after_it() {
        assert!(is_run_in_body_size(11.0, 11.0), "body text after a bold label");
        assert!(is_run_in_body_size(9.0, 9.0), "a label and its text in one size");
        assert!(!is_run_in_body_size(22.0, 11.0), "the rest of a 22 pt title");
        assert!(!is_run_in_body_size(13.77, 10.0), "a small-caps run of a title");
        // A paragraph set a size above the page's most common one.
        assert!(is_run_in_body_size(8.5, 7.0), "instructions over a form's notes");
        assert!(is_run_in_body_size(12.0, 10.0), "body text over table cells");
        assert!(is_run_in_body_size(14.0, 11.5), "a lead paragraph's text");
    }

    /// Text a quarter over the body after a run-in label goes on into the
    /// next line in its size; a heading's own second run that size has no
    /// such line under it.
    #[test]
    fn test_a_headings_second_run_a_quarter_over_the_body_is_no_run_in_text() {
        let run = |text: &str, x: f32, y: f32, size: f32| {
            OrderedTextSpan::new(
                TextSpan {
                    text: text.to_string(),
                    bbox: crate::geometry::Rect::new(x, y, 120.0, size),
                    font_size: size,
                    ..Default::default()
                },
                0,
            )
        };
        let heading = [
            run("What is", 72.0, 700.0, 15.0),
            run("new in this release", 130.0, 700.0, 15.0),
            run("body line", 72.0, 670.0, 12.0),
        ];
        let sorted: Vec<&OrderedTextSpan> = heading.iter().collect();
        assert!(!is_text_after_a_run_in_label(&sorted, 1, 12.0));
        let run_in = [
            run("Further changes.", 72.0, 700.0, 8.5),
            run("The office has made a page for", 150.0, 700.0, 8.5),
            run("the changes of this year and", 72.0, 689.8, 8.5),
        ];
        let sorted: Vec<&OrderedTextSpan> = run_in.iter().collect();
        assert!(is_text_after_a_run_in_label(&sorted, 1, 7.0));
        assert!(is_text_after_a_run_in_label(&sorted, 1, 8.5), "at the body size");
    }

    /// A comma drawn as a run of its own on a heading's line (where a link
    /// is placed) holds no text: it is no body text after a run-in label.
    #[test]
    fn test_a_lone_comma_on_a_headings_line_is_no_text_after_a_label() {
        let run = |text: &str, x: f32, y: f32| {
            OrderedTextSpan::new(
                TextSpan {
                    text: text.to_string(),
                    bbox: crate::geometry::Rect::new(x, y, 90.0, 12.0),
                    font_size: 12.0,
                    ..Default::default()
                },
                0,
            )
        };
        let line = [
            run("Ada Lindqvist", 86.0, 559.5),
            run(",", 150.0, 559.5),
            run(" Bo Moreau, Cy Okafor", 191.2, 559.5),
            run("and Ed Hansen", 86.0, 545.5),
        ];
        let sorted: Vec<&OrderedTextSpan> = line.iter().collect();
        assert!(!is_text_after_a_run_in_label(&sorted, 1, 10.0));
        assert!(is_text_after_a_run_in_label(&sorted, 0, 10.0), "a run of words is");
    }

    #[test]
    fn test_a_font_change_a_tenth_of_an_em_apart_is_a_word_gap() {
        // An italic face is flagged italic, as a font's descriptor or name
        // makes it.
        let run = |x: f32, w: f32, text: &str, font: &str| crate::layout::TextSpan {
            text: text.to_string(),
            font_name: font.to_string(),
            bbox: crate::geometry::Rect::new(x, 700.0, w, 10.0),
            font_size: 10.0,
            is_italic: font.contains("Italic"),
            ..Default::default()
        };
        let word = run(72.0, 30.0, "where", "Times-Roman");
        let gap = |a: &crate::layout::TextSpan, b: &crate::layout::TextSpan| {
            has_horizontal_gap(a, b) || font_change_word_gap(a, b)
        };
        assert!(gap(&word, &run(103.4, 5.0, "r", "MathItalic")));
        assert!(!gap(&word, &run(103.4, 5.0, "r", "Times-Roman")));
        assert!(!gap(&word, &run(102.6, 5.0, "]", "MathItalic")));
        // Punctuation and brackets across the change are no word space.
        assert!(!gap(&word, &run(103.4, 3.0, ",", "MathItalic")));
        assert!(!gap(&word, &run(103.4, 5.0, "(X)", "MathItalic")));
        assert!(!gap(&word, &run(103.4, 20.0, "-module", "MathItalic")));
        assert!(gap(&word, &run(103.4, 20.0, "-0.02", "MathItalic")));
        assert!(!gap(&word, &run(103.4, 8.0, "₊₁", "MathItalic")));
        assert!(!gap(&word, &run(103.4, 8.0, "/c", "MathItalic")));
        // Nor in writing that sets no word spaces.
        let han = run(72.0, 30.0, "分享", "SimSun");
        assert!(!gap(&han, &run(103.4, 10.0, "！", "MS-Mincho")));
        assert!(!gap(&han, &run(103.4, 10.0, "十分", "MS-Mincho")));
        // A CJK character beside a Latin word keeps the rule.
        assert!(gap(
            &run(72.0, 30.0, "string", "Times-Roman"),
            &run(103.4, 10.0, "的", "SimSun")
        ));
        let open = run(72.0, 4.0, "(", "Times-Roman");
        assert!(!gap(&open, &run(77.4, 5.0, "f", "MathItalic")));
        let mut script = run(103.4, 4.0, "2", "MathRoman7");
        script.font_size = 7.0;
        assert!(!gap(&word, &script));
        // Reading-order continuity keeps its own seam test.
        assert!(!has_horizontal_gap(&word, &run(103.4, 5.0, "r", "MathItalic")));
        // One upright face drawn from two font resources changes nothing the
        // reader sees: `AV` from one and an accented `Ś` from another are one
        // word. A seam of two scripts is a change even in one style.
        let av = run(72.0, 14.0, "AV", "TimesRomanStd");
        assert!(!gap(&av, &run(87.5, 7.0, "Śa", "TimesRomanAccents")));
        assert!(gap(&av, &run(87.5, 7.0, "α", "TimesRomanGreek")));
        // Two upright fonts of two families are a seen change.
        let n = run(72.0, 14.0, "πN", "CMR10");
        assert!(gap(&n, &run(87.5, 14.0, "det", "CMMIB10")));
        assert!(one_family_name("ABCDEF+TimesNewRomanMTStd", "TimesNewRomanPSMT"));
        assert!(!one_family_name("CMMI10", "CMR10"));
        // Two fonts without names share no family by their placeholder.
        assert!(!one_family_name(
            crate::fonts::font_dict::UNNAMED_FONT,
            crate::fonts::font_dict::UNNAMED_FONT
        ));
    }

    /// In a table cell, a line break after a word-final hyphen joins the
    /// wrapped word without a space; any other line break, and a dash set
    /// apart, still take one.
    #[test]
    fn test_cell_line_break_after_a_word_hyphen_takes_no_space() {
        let line = |x: f32, y: f32, w: f32, text: &str| crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, 9.0),
            font_size: 9.0,
            ..Default::default()
        };
        let upper = line(144.0, 676.0, 200.0, "in controller sam-");
        let lower = line(144.0, 665.0, 80.0, "ple mode, then hold.");
        assert!(!cell_spans_need_space(&upper, &lower));
        let plain = line(144.0, 676.0, 200.0, "in controller sample");
        assert!(cell_spans_need_space(&plain, &lower));
        let apart = line(144.0, 676.0, 200.0, "range 1.85 -");
        assert!(cell_spans_need_space(&apart, &lower));
    }

    /// A document that declares its hyphens keeps a U+002D at a wrap; its
    /// soft hyphen is still the marker that is stripped.
    #[test]
    fn test_declared_hyphens_keep_a_hard_hyphen_at_a_wrap() {
        let none = std::collections::HashSet::new();
        assert_eq!(
            hyphenated_wrap_len("stored frozen-", "thawed", &none, true),
            Some(WrapClose::KeepHyphen)
        );
        assert!(matches!(
            hyphenated_wrap_len("stored frozen-", "thawed", &none, false),
            Some(WrapClose::StripMarker(1))
        ));
        assert!(matches!(
            hyphenated_wrap_len("hyphen\u{00AD}", "ation", &none, true),
            Some(WrapClose::StripMarker(_))
        ));
    }

    /// A piece of a run cut at a link is a word apart from a run that jumps
    /// back to the left of it: `14`, cut from `Theorem 14`, then a run a
    /// column to its left, as after the uncut run. The jump leaves far more
    /// than a word space, so the piece parts by geometry whatever its
    /// characters' direction.
    #[test]
    fn test_link_cut_piece_parts_from_a_run_far_back_of_it() {
        let piece = make_span(496.8, 10.8, "14");
        let next = make_span(246.5, 7.1, "\u{2206}");
        assert!(has_horizontal_gap(&piece, &next));
        let whole = make_span(450.7, 56.9, "Theorem 14");
        assert!(has_horizontal_gap(&whole, &next));
        let mut cut = crate::pipeline::OrderedTextSpan::new(piece, 0);
        let after = crate::pipeline::OrderedTextSpan::new(next, 1);
        assert!(ordered_spans_have_gap(None, &cut, &after));
        cut.run_reads_ltr = reads_ltr("Theorem 14");
        assert!(ordered_spans_have_gap(None, &cut, &after));
    }

    /// A piece of a run cut at a link keeps the run's direction: a run that
    /// jumps back far to the left of `14` while stretching back over it is
    /// not wholly back of it, and only the direction the piece keeps from
    /// `Theorem 14` tells the jump from a right-to-left number's next piece.
    #[test]
    fn test_link_cut_piece_keeps_its_run_direction() {
        let piece = make_span(496.8, 10.8, "14");
        // A run a column back on the baseline is a word of its own whatever
        // the direction: the step back is far more than a word space.
        assert!(has_horizontal_gap(&piece, &make_span(246.5, 7.1, "\u{2206}")));
        let next = make_span(246.5, 260.0, "\u{2206}");
        assert!(!has_horizontal_gap(&piece, &next), "digits carry no direction");
        let whole = make_span(450.7, 56.9, "Theorem 14");
        assert!(has_horizontal_gap(&whole, &next));
        let mut cut = crate::pipeline::OrderedTextSpan::new(piece, 0);
        let after = crate::pipeline::OrderedTextSpan::new(next, 1);
        assert!(!ordered_spans_have_gap(None, &cut, &after));
        cut.run_reads_ltr = reads_ltr("Theorem 14");
        assert!(ordered_spans_have_gap(None, &cut, &after));
        assert!(!reads_ltr("14") && !reads_ltr("\u{05D0}\u{05D1} 14"));
    }

    /// A field's value beside the text it abuts is a word of its own; two
    /// runs of the page's text with no gap are one.
    #[test]
    fn test_a_field_value_abutting_text_is_apart() {
        let label = make_span(0.0, 30.0, "Agree");
        let mut mark = make_span(30.0, 10.0, "[x]");
        assert!(!has_horizontal_gap(&label, &mark));
        mark.sequence = crate::document::WIDGET_SPAN_SEQUENCE_BASE + 3;
        assert!(has_horizontal_gap(&label, &mark));
        assert!(has_horizontal_gap(&mark, &label));
        // Two fields side by side keep the plain gap test.
        let mut other = make_span(40.0, 10.0, "[ ]");
        other.sequence = crate::document::WIDGET_SPAN_SEQUENCE_BASE + 4;
        assert!(!has_horizontal_gap(&mark, &other));
    }

    /// Korean separates words with spaces, so a word-sized gap between two
    /// Hangul runs is a space; between two Chinese runs it is not.
    #[test]
    fn test_a_gap_between_korean_words_is_a_space() {
        let prev = make_span(0.0, 30.0, "한국어");
        let curr = make_span(33.0, 20.0, "문장");
        assert!(has_horizontal_gap(&prev, &curr));
        let prev = make_span(0.0, 20.0, "中文");
        let curr = make_span(23.0, 20.0, "文本");
        assert!(!has_horizontal_gap(&prev, &curr));
    }

    /// Ordered-list markers numbered in other scripts: Arabic-Indic and
    /// Persian digits (`١.`, `۲.`), Devanagari and full-width digits, and a
    /// Hebrew letter (`א.`, `ב)`) as a Latin letter is (`a.`). Only ASCII
    /// was read, so those lists were paragraphs.
    #[test]
    fn test_an_ordered_marker_numbered_in_another_script_is_read() {
        assert_eq!(
            is_ordered_list_marker("\u{0661}. \u{0627}\u{0644}\u{0628}\u{0646}\u{062F}"),
            Some(1)
        );
        assert_eq!(is_ordered_list_marker("\u{06F2}) \u{0645}\u{0648}\u{0631}\u{062F}"), Some(2));
        assert_eq!(is_ordered_list_marker("\u{0967}\u{0966}. \u{0915}"), Some(10));
        assert_eq!(is_ordered_list_marker("\u{FF13}. item"), Some(3));
        assert_eq!(is_ordered_list_marker("\u{05D0}. \u{05E1}\u{05E2}\u{05D9}\u{05E3}"), Some(1));
        assert_eq!(is_ordered_list_marker("\u{05D1}) \u{05E1}\u{05E2}\u{05D9}\u{05E3}"), Some(1));
        // Not markers: a digit run with no marker punctuation, a Hebrew word.
        assert_eq!(
            is_ordered_list_marker("\u{0661}\u{0669}\u{0668}\u{0664} \u{0633}\u{0646}\u{0629}"),
            None
        );
        assert_eq!(is_ordered_list_marker("\u{05E9}\u{05DC}\u{05D5}\u{05DD}. \u{05D0}"), None);
    }

    /// Which line-final hyphens a wrap continues without a space: one
    /// attached to what precedes it, and not a rule or a dash set apart.
    #[test]
    fn test_a_hyphen_continues_a_wrap_only_when_attached() {
        for joins in [
            "three sub-",
            "COVID-",
            "2020-",
            "(3, 12)-",
            "[1]-",
            "[-0.32,-",
            "*S*-",
        ] {
            assert!(ends_with_word_hyphen(joins), "{joins:?}");
        }
        for apart in ["-------", "-", "1.85 -", "CUP G43C22004580005 -"] {
            assert!(!ends_with_word_hyphen(apart), "{apart:?}");
        }
        // Already followed by a space: nothing is added.
        assert!(ends_with_word_hyphen("Hughes6 - "));
    }

    /// A list's marker in any script and form opens an item, with its
    /// number where it has one; a word, a figure in running text or a
    /// lone ideograph does not.
    #[test]
    fn test_ordered_markers_of_every_script_open_an_item() {
        for (t, n) in [
            ("б) тропа", 1),
            ("β. μονοπάτι", 1),
            ("א. שביל", 1),
            ("٢. الطريق", 2),
            ("๒. ทาง", 2),
            ("२) रास्ता", 2),
            ("２．绿田", 2),
            ("二、绿田", 2),
            ("十二、绿田", 12),
            ("（二）窓", 2),
            ("(б) тропа", 1),
            ("② 绿田", 2),
            ("⑵绿田", 2),
        ] {
            assert_eq!(is_ordered_list_marker(t), Some(n), "{t}");
        }
        for t in [
            "二十年来",
            "河、水",
            "сад и река",
            "٢٠٢٣ الطريق",
            "①",
            "（二",
            "б)тропа",
        ] {
            assert_eq!(is_ordered_list_marker(t), None, "{t}");
        }
    }

    /// A numeric marker's length takes the marker and its space; a letter
    /// or roman marker has none, so an `<ol>` never redraws it.
    #[test]
    fn test_a_numeric_marker_is_measured_and_a_letter_one_is_not() {
        for (t, rest) in [
            ("1. Item", "Item"),
            ("12) Item", "Item"),
            ("二、绿田", "绿田"),
            ("（二）窓", "窓"),
            ("๒. ทาง", "ทาง"),
            ("② 绿田", "绿田"),
            ("  ٢. الطريق", "الطريق"),
        ] {
            let len = numeric_marker_len(t).unwrap_or_else(|| panic!("{t}"));
            assert_eq!(&t[len..], rest, "{t}");
        }
        for t in ["a) item", "б) тропа", "iv. item", "plain text"] {
            assert_eq!(numeric_marker_len(t), None, "{t}");
        }
    }

    /// A wrap between two letters of a script without word spaces, or
    /// between one and its full-width punctuation, joins with nothing; any
    /// other wrap joins with a space.
    #[test]
    fn test_a_line_join_takes_a_space_only_where_the_script_spaces_words() {
        for (a, b) in [
            ('外', 'に'),
            ('张', '绿'),
            ('。', '绿'),
            ('ก', 'ข'),
            ('ン', '、'),
        ] {
            assert!(!line_join_needs_space(a, b), "{a}{b}");
        }
        for (a, b) in [
            ('d', 'w'),
            ('а', 'б'),
            ('त', 'छ'),
            ('ה', 'ו'),
            ('F', '文'),
            ('文', 'P'),
            ('.', 'T'),
        ] {
            assert!(line_join_needs_space(a, b), "{a}{b}");
        }
    }

    /// A Thai or Devanagari word a producer splits into two runs (a font
    /// switch for a vowel sign or tone mark) keeps no space at the seam, as
    /// in `extract_text`: these scripts carry word breaks as explicit space
    /// glyphs, so a gap between two runs of the same one is inside a word. A
    /// run of another script beside it still gets its space.
    #[test]
    fn test_a_gap_inside_a_complex_script_word_is_not_a_space() {
        let prev = make_span(0.0, 30.0, "\u{0E20}\u{0E32}\u{0E29}\u{0E32}");
        let curr = make_span(33.0, 20.0, "\u{0E44}\u{0E17}\u{0E22}");
        assert!(!has_horizontal_gap(&prev, &curr), "Thai");
        let prev = make_span(0.0, 30.0, "\u{0939}\u{093F}\u{0928}\u{094D}");
        let curr = make_span(33.0, 20.0, "\u{0926}\u{0940}");
        assert!(!has_horizontal_gap(&prev, &curr), "Devanagari");
        let prev = make_span(0.0, 30.0, "\u{0E44}\u{0E17}\u{0E22}");
        let curr = make_span(33.0, 20.0, "Thai");
        assert!(has_horizontal_gap(&prev, &curr), "Thai beside Latin");
    }

    // ========================================================================
    // sentence-fragment rejection for heading promotion
    // ========================================================================

    /// The guard is English-shaped and must only ever reject, so a heading in a
    /// language it knows nothing about has to pass untouched — including
    /// scripts with no case, where `is_lowercase()` is false for every
    /// character.
    #[test]
    fn test_heading_in_another_script_is_untouched() {
        for heading in [
            "\u{7b2c}\u{4e00}\u{7ae0}",
            "\u{627}\u{644}\u{645}\u{642}\u{62f}\u{645}\u{629}",
            "\u{41f}\u{440}\u{435}\u{434}\u{438}\u{441}\u{43b}\u{43e}\u{432}\u{438}\u{435}",
            "\u{7d50}\u{8ad6}\u{3068}\u{8003}\u{5bdf}",
        ] {
            assert!(
                !reads_as_a_sentence_fragment(heading),
                "{heading:?} must not be rejected by an English-shaped rule"
            );
        }
    }

    // ========================================================================
    // has_horizontal_gap right-to-left scoping
    // ========================================================================

    /// Build a span at an explicit x/width/size, for the RTL geometry below.
    fn rtl_span(x: f32, w: f32, fs: f32, text: &str) -> crate::layout::TextSpan {
        crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 0.0, w, fs),
            font_size: fs,
            ..Default::default()
        }
    }

    #[test]
    fn arabic_glyphs_stepping_leftward_are_not_separated() {
        // The shape that exposed this: two glyphs of one Arabic word, the
        // second starting well left of the first and carrying a zero
        // advance. A right-to-left continuation steps leftward by definition,
        // so the backward-step discontinuity rule must not claim it.
        let prev = rtl_span(500.0, 0.0, 22.0, "\u{629}");
        let curr = rtl_span(390.0, 0.0, 22.0, "\u{632}");
        assert!(
            !has_horizontal_gap(&prev, &curr),
            "an RTL continuation is not a reading discontinuity"
        );
    }

    #[test]
    fn hebrew_glyphs_stepping_leftward_are_not_separated() {
        let prev = rtl_span(300.0, 0.0, 12.0, "\u{5e9}");
        let curr = rtl_span(288.0, 0.0, 12.0, "\u{5dc}");
        assert!(!has_horizontal_gap(&prev, &curr), "Hebrew advances right-to-left too");
    }

    #[test]
    fn test_latin_backward_step_is_still_a_discontinuity() {
        // The rule the RTL guard narrows must still fire for left-to-right
        // text, where a run beginning left of the previous run's start is a
        // new line or column — this is what stops `It is the` becoming
        // `theisIt`.
        let prev = rtl_span(300.0, 20.0, 12.0, "the");
        let curr = rtl_span(100.0, 12.0, 12.0, "It");
        assert!(
            has_horizontal_gap(&prev, &curr),
            "a Latin run starting 200pt back is a discontinuity"
        );
    }

    #[test]
    fn adjacent_latin_kerning_is_still_not_a_gap() {
        let prev = rtl_span(100.0, 18.0, 12.0, "Effi");
        let curr = rtl_span(118.1, 26.0, 12.0, "ciency");
        assert!(!has_horizontal_gap(&prev, &curr), "a sub-em gap is inter-glyph kerning");
    }

    /// The four span pairs of a Persian form's issue date, at the geometry the
    /// file actually draws. The digits are laid down left-to-right —
    /// `1403` `/` `09` `/` `19` at ascending x — and the bidi pass reverses
    /// them into reading order, so each consecutive pair in the flow steps
    /// leftward. Nothing here carries an Arabic character, so a guard keyed on
    /// right-to-left characters cannot see that this is a right-to-left run.
    ///
    /// The last pair is the tell: `/`→`1403` ends at 160.32 against a previous
    /// start of 160.22, missing the backward-step test by a tenth of a point
    /// where the other three met it. That is why the damage was asymmetric —
    /// `19 / 09 /1403`, a space before every separator but not after the last.
    #[test]
    fn test_date_in_a_right_to_left_run_is_not_split_at_its_separators() {
        let date = [
            (176.54, 11.28, "19"),
            (174.02, 2.48, "/"),
            (162.74, 11.28, "09"),
            (160.22, 2.48, "/"),
            (137.90, 22.42, "1403"),
        ];
        for pair in date.windows(2) {
            let (px, pw, pt) = pair[0];
            let (cx, cw, ct) = pair[1];
            let prev = rtl_span(px, pw, 12.0, pt);
            let curr = rtl_span(cx, cw, 12.0, ct);
            assert!(
                !has_horizontal_gap(&prev, &curr),
                "a date must not gain a break between {pt:?} and {ct:?}"
            );
        }
    }

    /// A percentage from the same page. `%` is a bidi terminator and the digits
    /// are European numbers; neither establishes a direction, so neither can
    /// justify reading a leftward step as a discontinuity.
    #[test]
    fn test_percentage_in_a_right_to_left_run_keeps_its_sign() {
        let prev = rtl_span(202.49, 5.63, 12.0, "5");
        let curr = rtl_span(197.21, 5.24, 12.0, "%");
        assert!(
            !has_horizontal_gap(&prev, &curr),
            "a percent sign must not be separated from its number"
        );
    }

    /// Two figures of a chart a column apart on one baseline, drawn right
    /// to left: neither carries a letter, and the step back is far more
    /// than a word space. They are two words.
    #[test]
    fn test_figures_a_column_apart_drawn_backward_on_one_baseline_are_apart() {
        let prev = rtl_span(473.82, 15.07, 8.0, "-2.9");
        let curr = rtl_span(351.91, 31.16, 8.0, "$95,450");
        assert!(has_horizontal_gap(&prev, &curr));
    }

    /// A right-to-left word and the number after it in reading order, drawn
    /// leftward, read as before: no gap, whether the number stands closer
    /// than a word space or a column away — a right-to-left run keeps the
    /// plain gap test.
    #[test]
    fn test_a_right_to_left_word_and_a_number_stepping_back_read_as_before() {
        let prev = rtl_span(180.0, 30.0, 12.0, "\u{0635}\u{0641}\u{062d}\u{0629}");
        assert!(!has_horizontal_gap(&prev, &rtl_span(168.5, 11.0, 12.0, "12")));
        assert!(!has_horizontal_gap(&prev, &rtl_span(60.0, 11.0, 12.0, "12")));
    }

    /// The counter-case that keeps the narrowing honest. Identical leftward
    /// geometry, but with strong left-to-right letters on both sides this is a
    /// genuine reading discontinuity and must still separate — it is what stops
    /// a re-ordered OCR layer emitting `It is the` as `theisIt`.
    #[test]
    fn test_latin_backward_step_with_letters_still_separates() {
        let prev = rtl_span(176.54, 11.28, 12.0, "is");
        let curr = rtl_span(160.22, 11.28, 12.0, "the");
        assert!(
            has_horizontal_gap(&prev, &curr),
            "a backward step between Latin words is still a discontinuity"
        );
    }

    #[test]
    fn test_has_horizontal_gap_cjk_cjk_suppressed() {
        // CJK char followed by CJK char with a gap > 0.15em → no space.
        let prev = make_span(0.0, 10.0, "数"); // ends with CJK
        let curr = make_span(12.0, 10.0, "学"); // starts with CJK; gap = 2.0 > 1.5
        assert!(!has_horizontal_gap(&prev, &curr), "CJK→CJK should suppress space insertion");
    }

    /// Ideographs more than a cell apart are two pieces, and so are two
    /// runs most of a line apart in height however close across: a table
    /// cell centred beside the first line of its neighbour.
    #[test]
    fn test_ideograph_runs_apart_are_separated() {
        let prev = make_span(0.0, 20.0, "数学");
        assert!(has_horizontal_gap(&prev, &make_span(29.0, 20.0, "文本")), "0.9 em apart");
        let mut lower = make_span(25.7, 20.0, "文本");
        lower.bbox.y = -9.0;
        assert!(has_horizontal_gap(&prev, &lower), "0.57 em apart, baselines 0.9 em apart");
        assert!(!has_horizontal_gap(&prev, &make_span(25.7, 20.0, "文本")), "same baseline");
    }

    #[test]
    fn test_has_horizontal_gap_cjk_fullwidth_suppressed() {
        // CJK char followed by fullwidth operator → no space.
        let prev = make_span(0.0, 10.0, "Q"); // ends with ASCII (not CJK alone)
                                              // override: use a CJK ending character
        let prev_cjk = make_span(0.0, 10.0, "量");
        let curr = make_span(12.0, 10.0, "＜"); // starts with fullwidth '<'; gap = 2.0
        assert!(
            !has_horizontal_gap(&prev_cjk, &curr),
            "CJK→fullwidth-op should suppress space insertion"
        );
        let _ = prev; // silence unused warning
    }

    #[test]
    fn test_has_horizontal_gap_fullwidth_cjk_suppressed() {
        // Fullwidth operator followed by CJK char → no space.
        let prev = make_span(0.0, 10.0, "≤"); // ends with math op
        let curr = make_span(12.0, 10.0, "Q"); // pure ASCII start — not suppressed
                                               // For suppression we need curr to start with CJK
        let curr_cjk = make_span(12.0, 10.0, "量");
        assert!(
            !has_horizontal_gap(&prev, &curr_cjk),
            "fullwidth-op→CJK should suppress space insertion"
        );
        let _ = curr; // silence unused warning
    }

    #[test]
    fn test_has_horizontal_gap_latin_latin_unchanged() {
        // Latin→Latin: gap-based logic unchanged — gap > threshold → true.
        let prev = make_span(0.0, 10.0, "hello");
        let curr = make_span(12.0, 10.0, "world"); // gap = 2.0 > 1.5
        assert!(
            has_horizontal_gap(&prev, &curr),
            "Latin→Latin with gap > threshold should still insert space"
        );
    }

    #[test]
    fn test_has_horizontal_gap_latin_latin_no_gap() {
        // Latin→Latin: gap ≤ threshold → false (no change from CJK fix).
        let prev = make_span(0.0, 10.0, "hello");
        let curr = make_span(11.0, 10.0, "world"); // gap = 1.0 < 1.5
        assert!(
            !has_horizontal_gap(&prev, &curr),
            "Latin→Latin below threshold should not insert space"
        );
    }

    #[test]
    fn test_has_horizontal_gap_two_pure_math_ops_unchanged() {
        // Two pure math operators (neither is CJK): gap-based logic unchanged.
        let prev = make_span(0.0, 10.0, "≤");
        let curr = make_span(12.0, 10.0, "≥"); // gap = 2.0 > 1.5; neither is CJK
        assert!(
            has_horizontal_gap(&prev, &curr),
            "math-op→math-op (no CJK) should still apply gap-based logic"
        );
    }

    // ========================================================================
    // span_in_table cell-aware regression tests
    //
    // These guarantee that:
    //   * a span inside the outer table bbox is still "in table" when no cell
    //     bbox exists (e.g. MCID-based tagged-PDF tables, or unit-test
    //     fixtures) — preserves the legacy contract
    //   * a span inside the outer bbox but outside every cell bbox is NOT
    //     "in table" — sparse score columns whose cells never got detected
    //     fall through to paragraph flow instead of being silently dropped
    // ========================================================================

    fn make_table_no_cells(x: f32, y: f32, width: f32, height: f32) -> Table {
        let mut t = Table::new();
        t.bbox = Some(crate::geometry::Rect::new(x, y, width, height));
        t
    }

    fn make_table_with_cell(
        table_bbox: (f32, f32, f32, f32),
        cell_bbox: (f32, f32, f32, f32),
    ) -> Table {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let mut t = Table::new();
        t.bbox = Some(crate::geometry::Rect::new(
            table_bbox.0,
            table_bbox.1,
            table_bbox.2,
            table_bbox.3,
        ));
        let mut row = TableRow::new(false);
        let mut cell = TableCell::new(String::new(), false);
        cell.bbox =
            Some(crate::geometry::Rect::new(cell_bbox.0, cell_bbox.1, cell_bbox.2, cell_bbox.3));
        row.cells.push(cell);
        t.rows.push(row);
        t.col_count = 1;
        t
    }

    #[test]
    fn test_a_leading_dash_marker_is_measured_with_its_space() {
        assert_eq!(leading_dash_marker_len("- Item"), Some(2));
        assert_eq!(leading_dash_marker_len("\u{2013}  Item"), Some(5));
        assert_eq!(leading_dash_marker_len("-Item"), None, "a dash glued to a word is the word's");
        assert_eq!(leading_dash_marker_len("- "), None, "no text after it");
        assert_eq!(leading_dash_marker_len("7.2-3 Text"), None);
    }

    #[test]
    fn test_list_ordinals_follow_the_declared_numbering() {
        use crate::structure::ListNumbering;
        assert_eq!(list_ordinal(ListNumbering::Decimal, 12), "12");
        assert_eq!(list_ordinal(ListNumbering::UpperRoman, 14), "XIV");
        assert_eq!(list_ordinal(ListNumbering::LowerRoman, 4), "iv");
        assert_eq!(list_ordinal(ListNumbering::UpperAlpha, 28), "AB");
        assert_eq!(list_ordinal(ListNumbering::LowerAlpha, 1), "a");
    }

    fn make_ordered_span(x: f32, y: f32) -> crate::pipeline::OrderedTextSpan {
        let span = crate::layout::TextSpan {
            text: "test".to_string(),
            bbox: crate::geometry::Rect::new(x, y, 5.0, 10.0),
            font_size: 10.0,
            ..Default::default()
        };
        crate::pipeline::OrderedTextSpan::new(span, 0)
    }

    /// A page whose runs sit at absurd or non-finite positions has no rhythm,
    /// and reading it neither panics nor overflows.
    #[test]
    fn test_page_rhythm_of_absurd_positions_is_empty_and_does_not_panic() {
        for x in [f32::MAX, f32::INFINITY, f32::NAN, -f32::MAX, 1.0e30] {
            let spans: Vec<crate::pipeline::OrderedTextSpan> = (0..8)
                .map(|k| {
                    make_ordered_span(if k % 2 == 0 { x } else { 72.0 }, 700.0 - 14.0 * k as f32)
                })
                .collect();
            let rhythm = PageRhythm::of(&spans);
            let a = spans[0].span.clone();
            let b = spans[1].span.clone();
            assert!(!rhythm.indent_opens(&a, &b) || rhythm.pitch.is_some());
            let _ = rhythm.short_title_before_number(&a, &b);
            let _ = rhythm.gap_limit(10.0, 1.5);
        }
    }

    fn line_of_runs(y: f32, pieces: &[(f32, f32)]) -> Vec<crate::pipeline::OrderedTextSpan> {
        pieces
            .iter()
            .map(|&(x0, x1)| {
                let span = crate::layout::TextSpan {
                    text: "word".to_string(),
                    bbox: crate::geometry::Rect::new(x0, y, x1 - x0, 10.0),
                    font_size: 10.0,
                    ..Default::default()
                };
                crate::pipeline::OrderedTextSpan::new(span, 0)
            })
            .collect()
    }

    /// Rows of separate short runs set a plot or a table apart say nothing
    /// of a paragraph's leading: the pitch is read from lines of running
    /// text only, so rows 20 pt apart above three prose lines leave no pitch,
    /// and the paragraph limit stays the font size's own.
    #[test]
    fn test_page_rhythm_pitch_ignores_rows_of_separate_runs() {
        let mut spans = Vec::new();
        for k in 0..7 {
            // Two tick labels a plot apart, 20 pt down each row.
            spans.extend(line_of_runs(700.0 - 20.0 * k as f32, &[(60.0, 66.0), (320.0, 334.0)]));
        }
        for k in 0..3 {
            // Running text: runs one word space apart, 12 pt leading.
            spans.extend(line_of_runs(500.0 - 12.0 * k as f32, &[(60.0, 200.0), (203.0, 330.0)]));
        }
        let rhythm = PageRhythm::of(&spans);
        assert_eq!(rhythm.pitch, None, "the tick rows set no pitch");
        assert_eq!(rhythm.gap_limit(10.0, 1.5), 15.0);

        // The same rows set as running text are a paragraph's lines, and
        // their 20 pt is the page's pitch.
        let mut spans = Vec::new();
        for k in 0..7 {
            spans.extend(line_of_runs(700.0 - 20.0 * k as f32, &[(60.0, 200.0), (203.0, 334.0)]));
        }
        let rhythm = PageRhythm::of(&spans);
        assert_eq!(rhythm.pitch, Some(20.0));
    }

    fn in_container(
        x: f32,
        y: f32,
        order: usize,
        container: Option<(StructContainer, u32)>,
    ) -> crate::pipeline::OrderedTextSpan {
        let mut s = make_ordered_span(x, y);
        s.reading_order = order;
        s.container = container;
        s
    }

    #[test]
    fn test_split_container_segments_keeps_a_leader_between_two_spans_of_a_line_in_the_container() {
        let toc = Some((StructContainer::Toc, 5));
        let leader = |x: f32, y: f32, order: usize| {
            let mut s = in_container(x, y, order, None);
            s.span.text = "........".to_string();
            s.span.bbox.width = 100.0;
            s
        };
        // Two entries: a tagged title and page number each, the untagged
        // leader between them read after all the tagged spans.
        let spans = vec![
            in_container(72.0, 700.0, 0, toc),
            in_container(540.0, 700.0, 1, toc),
            in_container(72.0, 686.0, 2, toc),
            in_container(540.0, 686.0, 3, toc),
            leader(150.0, 700.0, 4),
            leader(150.0, 686.0, 5),
        ];
        let segments = split_container_segments(&spans, &[]).unwrap();
        assert_eq!(segments.len(), 1, "one contents run, not a run per interruption");
        let xs: Vec<(f32, f32)> = segments[0]
            .spans
            .iter()
            .map(|s| (s.span.bbox.x, s.span.bbox.y))
            .collect();
        assert_eq!(
            xs,
            vec![
                (72.0, 700.0),
                (150.0, 700.0),
                (540.0, 700.0),
                (72.0, 686.0),
                (150.0, 686.0),
                (540.0, 686.0)
            ],
            "each leader stands between its title and its page number"
        );
    }

    #[test]
    fn test_split_container_segments_keeps_the_pages_reading_orders() {
        let toc = Some((StructContainer::Toc, 5));
        let mut leader = in_container(150.0, 700.0, 9, None);
        leader.span.text = "........".to_string();
        leader.span.bbox.width = 100.0;
        let spans = vec![
            in_container(72.0, 700.0, 3, toc),
            in_container(540.0, 700.0, 4, toc),
            leader,
        ];
        let segments = split_container_segments(&spans, &[]).unwrap();
        let orders: Vec<(f32, usize)> = segments[0]
            .spans
            .iter()
            .map(|s| (s.span.bbox.x, s.reading_order))
            .collect();
        // Images are anchored to the page's reading orders, so a span keeps its
        // own; the joined leader takes the order of the title it follows.
        assert_eq!(orders, vec![(72.0, 3), (150.0, 3), (540.0, 4)]);
    }

    #[test]
    fn test_split_container_segments_keeps_two_leaders_of_one_entry_left_to_right() {
        let toc = Some((StructContainer::Toc, 5));
        let leader = |x: f32, order: usize| {
            let mut s = in_container(x, 700.0, order, None);
            s.span.text = "....".to_string();
            s.span.bbox.width = 50.0;
            s
        };
        let spans = vec![
            in_container(72.0, 700.0, 0, toc),
            in_container(540.0, 700.0, 1, toc),
            leader(150.0, 2),
            leader(300.0, 3),
        ];
        let segments = split_container_segments(&spans, &[]).unwrap();
        let xs: Vec<f32> = segments[0].spans.iter().map(|s| s.span.bbox.x).collect();
        assert_eq!(xs, vec![72.0, 150.0, 300.0, 540.0]);
    }

    #[test]
    fn test_split_container_segments_does_not_take_untagged_text_beside_the_container() {
        let toc = Some((StructContainer::Toc, 5));
        let mut text = in_container(700.0, 700.0, 2, None);
        text.span.text = "........".to_string();
        let spans = vec![
            in_container(72.0, 700.0, 0, toc),
            in_container(540.0, 700.0, 1, toc),
            text, // to the right of every span of the container: not between
        ];
        let segments = split_container_segments(&spans, &[]).unwrap();
        assert_eq!(segments.len(), 2);
    }

    #[test]
    fn split_container_segments_is_none_without_a_container() {
        let spans = vec![
            in_container(0.0, 0.0, 0, None),
            in_container(0.0, 20.0, 1, None),
        ];
        assert!(split_container_segments(&spans, &[]).is_none());
    }

    #[test]
    fn split_container_segments_cuts_at_container_boundaries() {
        let quote = Some((StructContainer::BlockQuote, 7));
        let spans = vec![
            in_container(0.0, 0.0, 0, None),
            in_container(0.0, 20.0, 1, quote),
            in_container(0.0, 40.0, 2, quote),
            in_container(0.0, 60.0, 3, None),
        ];
        let segments = split_container_segments(&spans, &[]).unwrap();
        let shape: Vec<(Option<StructContainer>, usize)> = segments
            .iter()
            .map(|s| (s.container, s.spans.len()))
            .collect();
        assert_eq!(shape, vec![(None, 1), (Some(StructContainer::BlockQuote), 2), (None, 1)]);
        assert!(segments
            .iter()
            .all(|s| s.spans.iter().all(|x| x.container.is_none())));
    }

    #[test]
    fn split_container_segments_gives_a_table_to_the_run_of_its_first_span() {
        let caption = Some((StructContainer::Caption, 3));
        let spans = vec![
            in_container(500.0, 500.0, 0, caption),
            in_container(50.0, 70.0, 1, None),
        ];
        let table = make_table_with_cell((10.0, 50.0, 200.0, 100.0), (40.0, 60.0, 100.0, 20.0));
        let segments = split_container_segments(&spans, &[table]).unwrap();
        assert_eq!(segments.len(), 2);
        assert!(segments[0].tables.is_empty());
        assert_eq!(segments[1].tables.len(), 1);
        assert_eq!(segments[1].spans.len(), 1, "the span stays with the table that claims it");
    }

    #[test]
    fn split_container_segments_keeps_a_table_no_span_claims() {
        let caption = Some((StructContainer::Caption, 3));
        let spans = vec![
            in_container(0.0, 0.0, 0, None),
            in_container(0.0, 20.0, 1, caption),
        ];
        let table = make_table_with_cell((300.0, 300.0, 50.0, 50.0), (300.0, 300.0, 50.0, 50.0));
        let segments = split_container_segments(&spans, &[table]).unwrap();
        let kept: usize = segments.iter().map(|s| s.tables.len()).sum();
        assert_eq!(kept, 1, "a table that no span claims is still rendered");
        assert_eq!(segments.last().unwrap().tables.len(), 1);
    }

    /// A row of values set as one run, the values spaced a column apart by
    /// word spacing, is claimed by the cells holding its values: coverage is
    /// counted over its glyphs, not over the gaps between them.
    /// A run whose marked-content identifier no cell carries is still the
    /// table's where it lies inside the run a cell renders (a script the
    /// cell's run took in); one beside every cell run is not.
    #[test]
    fn test_a_marked_piece_inside_a_cell_run_is_the_tables() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let run = |text: &str, x: f32, w: f32, mcid: u32| crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 670.0, w, 8.0),
            font_size: 8.0,
            mcid: Some(mcid),
            ..Default::default()
        };
        let mut table = Table::new();
        table.bbox = Some(crate::geometry::Rect::new(300.0, 650.0, 240.0, 40.0));
        let mut row = TableRow::new(false);
        let mut cell = TableCell::new("Link (I2C)".to_string(), false);
        cell.spans = vec![run("Link (I2C)", 310.0, 60.0, 7)];
        cell.mcids = vec![7];
        row.cells.push(cell);
        table.rows.push(row);
        let piece = crate::pipeline::OrderedTextSpan::new(run("2", 350.0, 3.0, 8), 0);
        assert_eq!(span_in_table(&piece, std::slice::from_ref(&table)), Some(0));
        let beside = crate::pipeline::OrderedTextSpan::new(run("note", 450.0, 20.0, 9), 1);
        assert_eq!(span_in_table(&beside, std::slice::from_ref(&table)), None);
    }

    /// A caption centred over a table, read after it, comes before it; a
    /// centred page number under it stays where it is.
    #[test]
    fn test_a_caption_over_a_table_is_moved_before_it() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let at = |text: &str, x: f32, y: f32, w: f32, order: usize| {
            crate::pipeline::OrderedTextSpan::new(
                crate::layout::TextSpan {
                    text: text.to_string(),
                    bbox: crate::geometry::Rect::new(x, y, w, 10.0),
                    font_size: 10.0,
                    ..Default::default()
                },
                order,
            )
        };
        let mut table = Table::new();
        table.bbox = Some(crate::geometry::Rect::new(100.0, 600.0, 400.0, 100.0));
        let mut row = TableRow::new(false);
        let mut cell = TableCell::new("cell".to_string(), false);
        cell.spans = vec![at("cell", 110.0, 680.0, 20.0, 0).span];
        row.cells.push(cell);
        table.rows.push(row);
        let spans = [
            at("cell", 110.0, 680.0, 20.0, 0),
            at("12", 295.0, 585.0, 10.0, 1),
            at("Caption over it", 265.0, 708.0, 70.0, 2),
        ];
        let mut sorted: Vec<&crate::pipeline::OrderedTextSpan> = spans.iter().collect();
        place_captions_beside_their_tables(&mut sorted, std::slice::from_ref(&table));
        let order: Vec<&str> = sorted.iter().map(|s| s.span.text.as_str()).collect();
        assert_eq!(order, ["Caption over it", "cell", "12"]);
    }

    /// A line centred under a table, read after the next one's runs, is
    /// moved to stand right after the table's first run; a line set across
    /// the measure under it is not a caption and keeps its place.
    #[test]
    fn test_a_caption_under_a_table_is_moved_beside_it() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let at = |text: &str, x: f32, y: f32, w: f32, order: usize| {
            crate::pipeline::OrderedTextSpan::new(
                crate::layout::TextSpan {
                    text: text.to_string(),
                    bbox: crate::geometry::Rect::new(x, y, w, 10.0),
                    font_size: 10.0,
                    ..Default::default()
                },
                order,
            )
        };
        let mut table = Table::new();
        table.bbox = Some(crate::geometry::Rect::new(100.0, 600.0, 400.0, 100.0));
        let mut row = TableRow::new(false);
        let mut cell = TableCell::new("cell".to_string(), false);
        cell.spans = vec![at("cell", 110.0, 680.0, 20.0, 0).span];
        row.cells.push(cell);
        table.rows.push(row);
        let cell_run = at("cell", 110.0, 680.0, 20.0, 0);
        let below = at("A paragraph across the measure under the table", 100.0, 560.0, 400.0, 1);
        let caption = at("Caption of it", 270.0, 585.0, 60.0, 2);
        let spans = [cell_run, below, caption];
        let mut sorted: Vec<&crate::pipeline::OrderedTextSpan> = spans.iter().collect();
        place_captions_beside_their_tables(&mut sorted, std::slice::from_ref(&table));
        let order: Vec<&str> = sorted.iter().map(|s| s.span.text.as_str()).collect();
        assert_eq!(
            order,
            [
                "cell",
                "Caption of it",
                "A paragraph across the measure under the table"
            ]
        );
    }

    #[test]
    fn span_in_table_claims_a_word_spaced_row_of_values() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let at = |text: &str, x: f32, w: f32| crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 670.0, w, 8.0),
            font_size: 8.0,
            ..Default::default()
        };
        let mut table = Table::new();
        table.bbox = Some(crate::geometry::Rect::new(300.0, 650.0, 240.0, 40.0));
        let mut row = TableRow::new(false);
        for (text, x, w) in [("-", 320.0, 2.7), ("1", 388.7, 4.4), ("1", 459.1, 4.4)] {
            let mut cell = TableCell::new(text.to_string(), false);
            cell.spans = vec![at(text, x, w)];
            row.cells.push(cell);
        }
        table.rows.push(row);
        let mut run = at("- 1 1 ", 320.0, 216.0);
        // `-`, a space widened to the column pitch, `1`, the same, `1`, and
        // a trailing space as wide.
        run.char_widths = vec![2.7, 66.0, 4.4, 66.0, 4.4, 72.5];
        let ordered = crate::pipeline::OrderedTextSpan::new(run, 0);
        assert_eq!(span_in_table(&ordered, &[table]), Some(0));
    }

    /// Span inside outer bbox of a Table that has no cells at all — legacy
    /// passthrough must still return Some.  Covers unit-test fixtures and
    /// MCID-based tagged-PDF Tables built without per-cell layout.
    #[test]
    fn span_in_table_no_cells_legacy_passthrough() {
        let table = make_table_no_cells(10.0, 50.0, 200.0, 100.0);
        let span = make_ordered_span(50.0, 70.0); // inside outer bbox
        assert_eq!(
            span_in_table(&span, &[table]),
            Some(0),
            "no-cell Table preserves legacy outer-bbox contract"
        );
    }

    /// Span inside the outer bbox AND owned by a cell → Some.
    #[test]
    fn span_in_table_owned_by_cell() {
        let table = make_table_with_cell(
            (10.0, 50.0, 200.0, 100.0), // outer
            (40.0, 60.0, 100.0, 20.0),  // cell at (40..140, 60..80)
        );
        let span = make_ordered_span(50.0, 70.0); // inside cell
        assert_eq!(span_in_table(&span, &[table]), Some(0));
    }

    /// Span inside outer bbox but outside every cell — sparse score column
    /// case.  Must return None so paragraph flow picks it up.
    #[test]
    fn span_in_table_outer_bbox_only_returns_none() {
        let table = make_table_with_cell(
            (10.0, 50.0, 200.0, 100.0), // outer: x=10..210, y=50..150
            (10.0, 50.0, 50.0, 100.0),  // cell only covers x=10..60
        );
        // Span at x=150 sits inside outer bbox (10..210) but outside cell
        // (10..60) — represents a column the detector missed.
        let span = make_ordered_span(150.0, 70.0);
        assert_eq!(
            span_in_table(&span, &[table]),
            None,
            "span outside every cell must NOT be marked in_table — \
             paragraph flow needs to pick it up instead of dropping"
        );
    }

    /// Span outside every table's outer bbox → None.
    #[test]
    fn span_in_table_outside_all_tables() {
        let table = make_table_with_cell((10.0, 50.0, 200.0, 100.0), (40.0, 60.0, 100.0, 20.0));
        let span = make_ordered_span(500.0, 500.0);
        assert_eq!(span_in_table(&span, &[table]), None);
    }

    // ========================================================================
    // reference-marker boundary
    // ========================================================================

    /// A span at an explicit x/width/size/font, for the marker geometry below.
    fn marker_span(x: f32, w: f32, fs: f32, font: &str, text: &str) -> crate::layout::TextSpan {
        crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 0.0, w, fs),
            font_size: fs,
            font_name: font.to_string(),
            ..Default::default()
        }
    }

    /// A footnote marker set 1 pt after its word at a 10 pt body size, i.e.
    /// 0.10 em — well inside the 0.15 em bar, so `has_horizontal_gap`
    /// declines and the two glue as `harbourmaster55`.
    #[test]
    fn test_footnote_marker_after_a_word_is_a_boundary() {
        let word = marker_span(120.0, 190.0, 10.0, "ABCDEF+Serif10", "harbourmaster");
        let marker = marker_span(311.0, 6.0, 7.0, "GHIJKL+Serif7", "55.");
        assert!(
            !has_horizontal_gap(&word, &marker),
            "precondition: the gap rule must decline this, or the test proves nothing"
        );
        assert!(
            is_reference_marker_boundary(&word, &marker),
            "a numeral set smaller after a prose word is a reference callout"
        );
    }

    /// The counter-case, and the reason gap size cannot be the discriminator:
    /// a maths subscript sits *further* from its base (0.14 em) than the
    /// footnote marker does (0.10 em), so any threshold that splits the marker
    /// fuses this. The base being a symbol rather than a prose word is what
    /// separates them — the same rule `merge_sub_superscript_spans` uses.
    #[test]
    fn test_maths_subscript_is_not_a_boundary() {
        for (base, sub) in [
            ("W", "2"),
            ("H", "2"),
            ("ADP", "3"),
            ("SO", "4"),
            ("x", "2"),
        ] {
            let b = marker_span(100.0, 8.0, 12.0, "BODY+Font", base);
            let s = marker_span(109.7, 4.0, 7.0, "SUB+Font", sub);
            assert!(
                !is_reference_marker_boundary(&b, &s),
                "{base}+{sub} is a subscript on a symbol host and must stay joined"
            );
        }
    }

    /// An italic base is a mathematical expression, not prose.
    #[test]
    fn test_italic_base_is_not_a_prose_word() {
        let mut base = marker_span(100.0, 30.0, 10.0, "BODY+Font", "alpha");
        base.is_italic = true;
        let marker = marker_span(131.0, 5.0, 6.5, "SUB+Font", "2");
        assert!(!is_reference_marker_boundary(&base, &marker));
    }

    /// The marker must be a numeral. A letter following a word at the advance
    /// edge is a glyph-split word, not a callout, and must stay joined.
    #[test]
    fn test_letter_continuation_is_not_a_marker() {
        let base = marker_span(100.0, 30.0, 10.0, "BODY+Font", "ultrasonographi");
        let cont = marker_span(131.0, 20.0, 10.0, "BODY+Font", "cally");
        assert!(!is_reference_marker_boundary(&base, &cont));
    }

    /// Same font means one run, whatever the size — no callout.
    #[test]
    fn test_same_font_resource_is_not_a_boundary() {
        let base = marker_span(100.0, 30.0, 10.0, "SAME+Font", "phosphorylation");
        let marker = marker_span(131.0, 5.0, 6.5, "SAME+Font", "55");
        assert!(!is_reference_marker_boundary(&base, &marker));
    }

    // ========================================================================
    // the body size headings are measured against
    // ========================================================================

    /// `n` spans at `size`, laid out down the page.
    fn sized_spans(spec: &[(f32, usize)]) -> Vec<OrderedTextSpan> {
        let mut out = Vec::new();
        let mut y = 700.0f32;
        for (size, n) in spec {
            for _ in 0..*n {
                let span = crate::layout::TextSpan {
                    text: "text".to_string(),
                    bbox: crate::geometry::Rect::new(0.0, y, 100.0, *size),
                    font_size: *size,
                    ..Default::default()
                };
                out.push(OrderedTextSpan::new(span, 0));
                y -= size * 1.4;
            }
        }
        out
    }

    fn base_of(spec: &[(f32, usize)]) -> f32 {
        let owned = sized_spans(spec);
        let refs: Vec<&OrderedTextSpan> = owned.iter().collect();
        base_heading_font_size(&refs, true)
    }

    /// **The control.** An ordinary page — body at 10pt, a title at 20pt — must
    /// still measure against the body.
    ///
    /// The change below only ever moves a base that is above 12pt, so if this
    /// one moved, it moved something it had no business touching.
    #[test]
    fn test_ordinary_page_measures_against_its_body_text() {
        assert_eq!(base_of(&[(10.0, 40), (20.0, 1)]), 10.0);
        assert_eq!(base_of(&[(11.0, 100), (14.0, 6), (28.0, 1)]), 11.0);
    }

    /// A page whose body text is simply large is not a page of headings.
    ///
    /// The 12pt ceiling made every ratio on such a page 2.0 or more, so every
    /// line of ordinary prose was promoted to H1. Seen on a 20-word
    /// multiscript sample page, which came out as twenty headings, and on a
    /// music score whose noteheads became headings.
    #[test]
    fn test_page_set_entirely_in_large_type_is_not_all_headings() {
        assert_eq!(
            base_of(&[(24.0, 20)]),
            24.0,
            "a page whose every line is 24pt has a body size of 24pt; measuring \
             it against 12pt makes every line an H1"
        );
        // And one large line among large body text is still a heading.
        assert_eq!(base_of(&[(24.0, 20), (48.0, 1)]), 24.0);
    }

    /// **A title page is not what the ceiling protects**, which is worth
    /// recording because it is the first thing anyone assumes.
    ///
    /// Three lines at 28, 20 and 14pt, one each. There is no mode — every
    /// count is 1 — and the tie-break already resolves to the *smallest*
    /// bucket, so the base is 14 whether the ceiling applies or not. The
    /// outcome is the same either way: 2.0x, 1.43x and 1.0x against 14 gives
    /// H1, H2 and no heading, and 2.33x, 1.67x and 1.17x against 12 gives the
    /// same three answers.
    ///
    /// I asserted 12.0 here first on a false premise — that the mode of a page
    /// with no repeated size is its largest line. It is not; `max_by`'s
    /// tie-break is `b.0.cmp(&a.0)`, which is reversed, so the mode is 14. The
    /// answer is 12.0 anyway, but because 14 occurs **once**: a size carried by
    /// a single span is not a body size, and the ceiling applies.
    #[test]
    fn test_title_page_takes_the_ceiling_because_no_size_repeats() {
        assert_eq!(base_of(&[(28.0, 1), (20.0, 1), (14.0, 1)]), 12.0);
    }

    /// One line, alone on the page, is a title.
    ///
    /// `tests/test_pipeline_markdown_converter.rs::test_heading_detection_h1`
    /// is a single 24pt bold span and expects `# Main Heading`. Its size is
    /// trivially the smallest on the page, so the smallest-size rule alone
    /// demoted it — the second failure of this fix that the suite caught and
    /// real documents could not.
    #[test]
    fn test_single_line_alone_on_the_page_is_a_title() {
        assert_eq!(base_of(&[(24.0, 1)]), 12.0, "one 24pt line is a heading");
        // Twenty lines at the same size are each other's body, not twenty
        // headings. This is the multiscript page.
        assert_eq!(base_of(&[(24.0, 20)]), 24.0);
    }

    /// **Where the ceiling does the work it exists for.**
    ///
    /// A page whose *plurality* is large type with smaller type beneath it:
    /// eight 20pt lines and three 11pt ones. The mode is 20, so without the
    /// ceiling every 20pt line measures 1.0 against itself and the page yields
    /// no heading at all — while the 11pt body measures 0.55 and yields none
    /// either. The ceiling makes the 20pt lines 1.67x, which is what they are.
    ///
    /// This is the shape `consecutive_short_headings_stay_separate` has, and a
    /// fix that simply deleted the ceiling would pass every other assertion
    /// here and break this one.
    #[test]
    fn test_large_plurality_over_smaller_text_still_takes_the_ceiling() {
        assert_eq!(
            base_of(&[(20.0, 8), (11.0, 3)]),
            12.0,
            "the mode is the heading size and smaller text exists, so the \
             ceiling stands"
        );
    }

    /// The discriminator is whether any smaller text exists, and **not**
    /// whether the mode is a majority.
    ///
    /// The majority rule was written first, tried on real documents, and
    /// found wrong by `consecutive_short_headings_stay_separate` — three 20pt
    /// headings above one 12pt line make the heading size a three-to-one
    /// majority, and the rule then declared it the body size and demoted all
    /// three. Span counts on a four-span page say nothing about which size is
    /// prose. This test is the counter-example, kept so the majority rule
    /// cannot be reintroduced by someone who finds it more natural.
    #[test]
    fn test_size_with_smaller_text_beneath_it_may_still_be_headings() {
        // Three headings, one line of body: the mode is the heading size and a
        // majority, and the ceiling must still apply.
        assert_eq!(base_of(&[(20.0, 3), (12.0, 1)]), 12.0);
        // The same page with the sizes swapped in count is unchanged, because
        // the counts are not what decides.
        assert_eq!(base_of(&[(20.0, 1), (12.0, 3)]), 12.0);
        // Two large sizes and nothing small: the smaller of them is the body.
        assert_eq!(base_of(&[(24.0, 20), (30.0, 3)]), 24.0);
    }

    /// Sizes below 9pt are not counted towards the body size at all, so they
    /// cannot tip the majority either way. That predates this change; pinning
    /// it because the majority test divides by the counted total and would be
    /// wrong if it divided by the span total instead.
    #[test]
    fn test_text_below_nine_point_does_not_count_towards_the_body_size() {
        assert_eq!(
            base_of(&[(24.0, 10), (6.0, 100)]),
            24.0,
            "100 spans of 6pt footnote matter must not outvote the body text \
             they annotate"
        );
    }

    /// A check-box mark is a field's state, not the page's type: a form's
    /// many marks do not outvote its labels.
    #[test]
    fn test_check_box_marks_do_not_count_towards_the_body_size() {
        let mut owned = sized_spans(&[(12.0, 3), (9.0, 6)]);
        assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 9.0);
        for s in owned.iter_mut().filter(|s| s.span.font_size == 9.0) {
            s.check_box = Some(false);
        }
        assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 12.0);
    }

    /// Plain text measures a seam between two runs of different sizes in the
    /// smaller run's em, the converters and the word list in the larger's; a
    /// sign after a smaller run is measured in its own size on both.
    #[test]
    fn test_each_surface_measures_a_mixed_size_seam_in_its_own_em() {
        let seam = |p, c, h| word_space_bar(p, c, Some(h), SeamEm::Seam);
        let larger = |p, c, h| word_space_bar(p, c, Some(h), SeamEm::Larger);
        assert!((seam(8.0, 10.0, 'n') - 1.2).abs() < 1e-4);
        assert!((larger(8.0, 10.0, 'n') - 1.5).abs() < 1e-4);
        assert!((seam(10.0, 7.0, '2') - 1.05).abs() < 1e-4);
        assert!((larger(10.0, 7.0, '2') - 1.5).abs() < 1e-4);
        // `R^(NxN),`: the comma after a smaller run takes its own size.
        assert!((seam(7.0, 10.0, ',') - 1.5).abs() < 1e-4);
        // A missing size falls back to the larger on both.
        assert!((seam(0.0, 10.0, 'a') - 1.5).abs() < 1e-4);
    }

    /// A run cut at a link is counted once: its later pieces do not vote.
    #[test]
    fn test_link_cut_pieces_count_as_their_run() {
        let mut owned = sized_spans(&[(10.0, 4), (11.0, 9)]);
        assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 11.0);
        // Three 11 pt runs, each cut into three pieces.
        for (i, s) in owned
            .iter_mut()
            .filter(|s| s.span.font_size == 11.0)
            .enumerate()
        {
            s.link_cut_piece = i % 3 != 0;
        }
        assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 10.0);
    }

    /// With heading detection off the function is a constant, and the footnote
    /// detector that also reads it gets that constant.
    #[test]
    fn test_heading_detection_off_yields_the_fixed_base() {
        let owned = sized_spans(&[(24.0, 20)]);
        let refs: Vec<&OrderedTextSpan> = owned.iter().collect();
        assert_eq!(base_heading_font_size(&refs, false), 12.0);
    }

    /// A page with nothing on it at all.
    #[test]
    fn test_page_with_no_countable_text_yields_the_fixed_base() {
        assert_eq!(base_of(&[]), 12.0);
        assert_eq!(base_of(&[(6.0, 5)]), 12.0);
    }
}

#[cfg(test)]
mod span_ownership_tests {
    use super::*;
    use crate::layout::TextSpan;
    use crate::pipeline::ordered_span::OrderedTextSpan;
    use crate::structure::table_extractor::{Table, TableCell, TableRow};

    /// A box as tall as its top: its bottom edge is near 0, so a window's
    /// lower edge is near 0 too, while the exact test rounds the top at 800.
    /// The box is still a candidate for a line just above that top.
    #[test]
    fn test_a_tall_box_with_its_bottom_near_zero_reaches_a_line_at_its_top() {
        let boxes = BoxesByY::new([(-2e-5f32, 800.0f32)].into_iter());
        let (cb_y, cb_h) = (-2e-5f32, 800.0f32);
        let sy = 802.0f32;
        assert!(sy <= cb_y + cb_h + 2.0, "the exact test accepts the line");
        assert_eq!(boxes.reaching(sy - 2.0, sy + 2.0).collect::<Vec<_>>(), vec![0]);
    }

    /// On the small-print base a bold phrase a size up from the body is a
    /// heading only where all the page's larger text is bold; where the base
    /// was taken for one large line, only that line is.
    #[test]
    fn test_small_print_bold_tier_needs_an_all_bold_page() {
        let at = |text: &str, size: f32| {
            let mut s = span_at(text, 72.0, 700.0, 100.0);
            s.font_size = size;
            s.font_weight = crate::layout::FontWeight::Bold;
            OrderedTextSpan::new(s, 0)
        };
        let base = |bold_heads: bool| HeadingBase {
            size: 8.0,
            page_size: 10.0,
            bold_only: true,
            sparse_large: !bold_heads,
            bold_heads,
            running_head_y: None,
            title_stacks: [None; MAX_TITLE_STACKS],
        };
        let wrap = at("ERN OFFICES OF THE AGENCY,", 10.0);
        let large = at("SECTION A", 12.0);
        assert!(!base(false).admits(&wrap), "a title's wrap on a sparse-large page");
        assert!(base(false).admits(&large), "the page's one large line");
        assert!(base(true).admits(&wrap), "a bold section head on an all-bold page");
    }

    /// A small-print page whose larger lines are all bold but for its folio,
    /// a run of figures in the book weight, is measured against the
    /// document's body; a regular line of text there keeps the page's own.
    #[test]
    fn test_a_folio_in_the_book_weight_keeps_a_small_print_page_all_bold() {
        let at = |text: &str, y: f32, size: f32, bold: bool| {
            let mut s = span_at(text, 72.0, y, 100.0);
            s.font_size = size;
            if bold {
                s.font_weight = crate::layout::FontWeight::Bold;
            }
            OrderedTextSpan::new(s, 0)
        };
        let body: Vec<OrderedTextSpan> = (0..20)
            .map(|i| {
                at("Body line of the small print runs on.", 690.0 - 11.0 * i as f32, 8.0, false)
            })
            .collect();
        let base_with = |last: OrderedTextSpan| {
            let mut page = vec![
                at("Part C\u{2014}Notice of Hearing", 730.0, 10.0, true),
                at("Schedules", 719.6, 10.0, true),
                last,
            ];
            page.extend(body.iter().cloned());
            let refs: Vec<&OrderedTextSpan> = page.iter().collect();
            heading_base(&refs, true, Some(8.0))
        };
        let folio = base_with(at("22", 60.0, 10.0, false));
        assert_eq!((folio.size, folio.bold_heads), (8.0, true), "a folio");
        let note = base_with(at("A larger note", 60.0, 10.0, false));
        assert_eq!(note.size, 10.0, "a line of text");
    }

    /// A page's top line in two pieces at the two edges of its text block is
    /// its running head; one centred title, or two columns' first lines a
    /// gutter apart, is not.
    #[test]
    fn test_a_top_line_in_two_pieces_at_the_text_blocks_edges_is_a_running_head() {
        let at = |text: &str, x: f32, y: f32, width: f32| {
            OrderedTextSpan::new(span_at(text, x, y, width), 0)
        };
        let body = at("Body line of the small print runs on to the edge.", 132.0, 600.0, 348.0);
        let head = [
            at("Office of the Hearing Board", 132.0, 626.0, 138.0),
            at("\u{a7} 2.20", 456.0, 626.0, 24.0),
        ];
        let refs: Vec<&OrderedTextSpan> = head.iter().chain(std::iter::once(&body)).collect();
        assert_eq!(running_head_baseline(&refs), Some(626.0));
        let title = at("Part C\u{2014}Notice of Hearing", 230.0, 626.0, 140.0);
        assert_eq!(running_head_baseline(&[&title, &body]), None, "one centred title");
        let columns = [
            at("The left column opens here", 132.0, 626.0, 168.0),
            at("and the right one here", 312.0, 626.0, 168.0),
        ];
        let refs: Vec<&OrderedTextSpan> = columns.iter().chain(std::iter::once(&body)).collect();
        assert_eq!(running_head_baseline(&refs), None, "two columns' first lines");
        // A column's bold head at the top of the page and the other column's
        // first body line, a size down, are no running head.
        let mut head = at("Related Work", 132.0, 626.0, 60.0);
        head.span.font_size = 10.0;
        let mut first = at("the method we build on was first set out", 316.0, 626.0, 164.0);
        first.span.font_size = 8.0;
        let refs: Vec<&OrderedTextSpan> = vec![&head, &first, &body];
        assert_eq!(running_head_baseline(&refs), None, "a column head beside body text");
    }

    /// Three bold lines of one size a line pitch apart are a title stack; two
    /// are a section head and its wrap, and a third line set further down is
    /// a heading of its own.
    #[test]
    fn test_three_bold_lines_at_line_pitch_are_a_title_stack() {
        let at = |y: f32| {
            let mut s = span_at("PART 4\u{2014}RULES FOR THE HEARING", 200.0, y, 180.0);
            s.font_size = 10.0;
            s.font_weight = crate::layout::FontWeight::Bold;
            OrderedTextSpan::new(s, 0)
        };
        let three = [at(740.0), at(730.0), at(720.0)];
        let refs: Vec<&OrderedTextSpan> = three.iter().collect();
        assert_eq!(title_stacks(&refs)[0], Some((10.0, 740.0, 720.0)));
        let apart = [at(740.0), at(730.0), at(690.0)];
        let refs: Vec<&OrderedTextSpan> = apart.iter().collect();
        assert_eq!(title_stacks(&refs), [None; MAX_TITLE_STACKS]);
        // A two-line title and a head set a line and a half under it: the
        // pitch changes, so no stack.
        let head_under = [at(740.0), at(730.0), at(715.0)];
        let refs: Vec<&OrderedTextSpan> = head_under.iter().collect();
        assert_eq!(title_stacks(&refs), [None; MAX_TITLE_STACKS], "a head under a title");
        // Bold lines of two columns at one pitch do not overlap across the
        // page: no stack runs from one column into the other.
        let mut right = at(730.0);
        right.span.bbox.x = 400.0;
        let columns = [at(740.0), right, at(720.0)];
        let refs: Vec<&OrderedTextSpan> = columns.iter().collect();
        assert_eq!(title_stacks(&refs), [None; MAX_TITLE_STACKS], "two columns");
    }

    /// A run's inked extent leaves out the advances of its leading and
    /// trailing blanks; a run without per-character widths keeps its box.
    #[test]
    fn test_inked_extent_trims_blank_advances() {
        let close = |got: (f32, f32), want: (f32, f32)| {
            assert!(
                (got.0 - want.0).abs() < 1e-3 && (got.1 - want.1).abs() < 1e-3,
                "{got:?} != {want:?}"
            )
        };
        let mut s = span_at("   2", 516.8, 700.0, 28.8);
        s.char_widths = vec![7.2, 7.2, 7.2, 7.2];
        close(inked_extent(&s), (516.8 + 21.6, 516.8 + 28.8));
        s.text = "2  ".to_string();
        s.char_widths = vec![7.2, 7.2, 7.2];
        s.bbox.width = 21.6;
        close(inked_extent(&s), (516.8, 516.8 + 7.2));
        let bare = span_at("   2", 516.8, 700.0, 28.8);
        close(inked_extent(&bare), (516.8, 516.8 + 28.8));
        let mut blank = span_at("   ", 516.8, 700.0, 21.6);
        blank.char_widths = vec![7.2, 7.2, 7.2];
        close(inked_extent(&blank), (516.8, 516.8 + 21.6));
    }

    /// A run a column away of the same size starts a new column of vertical
    /// writing; a glyph set along the baseline, or ruby beside its column,
    /// does not.
    #[test]
    fn test_a_new_vertical_column_is_told_by_its_geometry() {
        let column = |x: f32, text: &str| {
            let mut s = span_at(text, x, 600.0, 12.0);
            s.bbox.height = 120.0;
            s.font_size = 12.0;
            s.wmode = 1;
            s
        };
        // Two columns ending at one height.
        assert!(starts_vertical_column(&column(518.0, "ab"), &column(500.0, "cd")));
        // Glyphs of a vertical font set along one baseline.
        let glyph = |x: f32| {
            let mut s = span_at("M", x, 600.0, 12.0);
            s.bbox.height = 12.0;
            s.font_size = 12.0;
            s.wmode = 1;
            s
        };
        assert!(!starts_vertical_column(&glyph(100.0), &glyph(112.0)));
        // Ruby beside its column, half the size.
        let mut ruby = column(531.0, "r");
        ruby.font_size = 6.0;
        ruby.bbox.width = 6.0;
        assert!(!starts_vertical_column(&column(518.0, "ab"), &ruby));
        // Horizontal runs are never columns.
        assert!(!starts_vertical_column(
            &span_at("ab", 518.0, 600.0, 12.0),
            &span_at("cd", 500.0, 600.0, 12.0)
        ));
    }

    #[test]
    fn test_a_superscript_after_its_host_attaches_and_a_word_does_not() {
        let mut host = span_at("x", 72.0, 700.0, 6.0);
        host.font_size = 12.0;
        let mut sup = span_at("2", 78.0 + 0.2 * 12.0, 704.0, 4.0);
        sup.font_size = 8.0;
        let mut word = span_at("next", 120.0, 700.0, 24.0);
        word.font_size = 12.0;
        let spans: Vec<OrderedTextSpan> = [host, sup, word]
            .into_iter()
            .enumerate()
            .map(|(i, s)| OrderedTextSpan::new(s, i))
            .collect();
        let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
        let attached = attached_scripts(&refs);
        assert!(attached.contains(&1) && !attached.contains(&2), "{attached:?}");
    }

    #[test]
    fn test_a_cells_edges_are_its_css_borders_and_padding() {
        use crate::structure::{CellBox, TableBorder};
        let rules = CellBox {
            border: [
                Some(TableBorder::Solid),
                Some(TableBorder::Solid),
                Some(TableBorder::None),
                None,
            ],
            padding: [Some(2.0), Some(2.0), Some(4.0), Some(4.0)],
            border_thickness: [Some(0.5), Some(0.5), None, None],
            ..CellBox::default()
        };
        let css = super::html::cell_box_css(&rules, false);
        assert!(css.contains(&"border-top: 0.5pt solid".to_string()), "{css:?}");
        assert!(css.contains(&"border-left: none".to_string()), "{css:?}");
        assert!(!css.iter().any(|c| c.starts_with("border-right")), "{css:?}");
        assert!(css.contains(&"padding: 2pt 4pt 2pt 4pt".to_string()), "{css:?}");
        let zero = CellBox {
            border: [Some(TableBorder::Solid); 4],
            border_thickness: [Some(0.0); 4],
            ..CellBox::default()
        };
        assert_eq!(super::html::cell_box_css(&zero, false), vec!["border: none".to_string()]);
    }

    #[test]
    fn test_a_blank_last_ruby_part_still_closes_the_ruby() {
        use crate::structure::RubyPart;
        let part = |text: &str, ruby: Option<RubyPart>| {
            let mut s = OrderedTextSpan::new(span_at(text, 0.0, 0.0, 10.0), 0);
            s.layout.ruby = ruby;
            s
        };
        let spans = [
            part("ab", Some(RubyPart::Base)),
            part("t", Some(RubyPart::Text)),
            part(" ", Some(RubyPart::Punct)),
        ];
        let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
        let out: String = (0..refs.len())
            .map(|i| ruby_markup(&refs, i, &refs[i].span.text).unwrap_or(refs[i].span.text.clone()))
            .collect();
        assert_eq!(out, "<ruby>ab<rt>t</rt></ruby> ");
    }

    #[test]
    fn test_the_structure_breaks_a_paragraph_only_at_a_placed_elements_edge() {
        let at = |block: u32, placed: Option<u32>, inline: bool, y: f32| {
            let mut s = OrderedTextSpan::new(span_at("w", 0.0, y, 10.0), 0);
            s.block_id = Some(block);
            s.layout.placed_block = placed;
            s.layout.inline_element = inline;
            s
        };
        // Into and out of a placed element: a break.
        assert_eq!(
            tagged_paragraph_break(&at(2, Some(2), true, 700.0), &at(1, None, false, 700.0)),
            Some(true)
        );
        assert_eq!(
            tagged_paragraph_break(&at(3, None, false, 700.0), &at(2, Some(2), true, 700.0)),
            Some(true)
        );
        // Two blocks inside one placed element, or outside any: the geometry decides.
        assert_eq!(
            tagged_paragraph_break(&at(4, Some(2), false, 700.0), &at(3, Some(2), false, 700.0)),
            None
        );
        assert_eq!(
            tagged_paragraph_break(&at(4, None, false, 640.0), &at(3, None, false, 700.0)),
            None
        );
        // Two different inline elements, each starting a line: the geometry decides.
        assert_eq!(
            tagged_paragraph_break(&at(1, None, true, 640.0), &at(1, None, true, 700.0)),
            None
        );
        // Inline content of one block: no break.
        assert_eq!(
            tagged_paragraph_break(&at(1, None, true, 640.0), &at(1, None, false, 700.0)),
            Some(false)
        );
    }

    #[test]
    fn test_the_parts_of_a_ruby_are_one_ruby_and_the_next_base_starts_another() {
        use crate::structure::RubyPart;
        let part = |text: &str, ruby: Option<RubyPart>| {
            let mut s = OrderedTextSpan::new(span_at(text, 0.0, 0.0, 10.0), 0);
            s.layout.ruby = ruby;
            s
        };
        let spans = [
            part("x ", None),
            part("ab", Some(RubyPart::Base)),
            part("(", Some(RubyPart::Punct)),
            part("t", Some(RubyPart::Text)),
            part(")", Some(RubyPart::Punct)),
            part("cd", Some(RubyPart::Base)),
            part("u", Some(RubyPart::Text)),
            part(" y", None),
        ];
        let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
        let out: String = (0..refs.len())
            .map(|i| ruby_markup(&refs, i, &refs[i].span.text).unwrap_or(refs[i].span.text.clone()))
            .collect();
        assert_eq!(
            out,
            "x <ruby>ab<rp>(</rp><rt>t</rt><rp>)</rp></ruby><ruby>cd<rt>u</rt></ruby> y"
        );
        assert!(continues_ruby(refs[1], refs[3]) && !continues_ruby(refs[4], refs[5]));
        assert!(is_ruby_annotation(refs[3]) && !is_ruby_annotation(refs[1]));
    }

    fn span_at(text: &str, x: f32, y: f32, width: f32) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect {
                x,
                y,
                width,
                height: 10.0,
            },
            font_size: 10.0,
            ..Default::default()
        }
    }

    /// A wrapped table heading is continued by the run under it in its own
    /// column, not by another column's heading read first; a paragraph's
    /// loosely set next line continues its broken line.
    #[test]
    fn test_a_wrap_returns_to_the_column_its_line_is_set_in() {
        let broken = span_at("Harbour-it-", 398.9, 656.7, 39.6);
        let far_left = span_at("Ledger", 120.9, 646.7, 31.1);
        let between = span_at("Fees", 268.7, 646.7, 17.8);
        let under = span_at("Quay", 409.4, 646.7, 18.7);
        let page = [broken.clone(), far_left.clone(), between, under.clone()];
        assert!(!wrap_returns_to_its_column(&broken, &far_left, page.iter()));
        assert!(wrap_returns_to_its_column(&broken, &under, page.iter()));
        // A loose paragraph line broken at a hyphen, its next line one run.
        let judg = span_at("that the judg-", 290.0, 720.0, 60.0);
        let ments = span_at("ments of the committee were fair", 72.0, 708.0, 160.0);
        let page = [judg.clone(), ments.clone()];
        assert!(wrap_returns_to_its_column(&judg, &ments, page.iter()));
        // A left column's line set a run per word, ending at the gutter on
        // `re-`; its last line `ment.` beside the right column's line.
        let words = [
            span_at("the", 72.0, 700.0, 14.0),
            span_at("harbour", 90.0, 700.0, 34.0),
            span_at("wall", 128.0, 700.0, 18.0),
            span_at("will", 150.0, 700.0, 16.0),
            span_at("slowly", 170.0, 700.0, 28.0),
            span_at("shift", 202.0, 700.0, 22.0),
            span_at("and", 228.0, 700.0, 16.0),
            span_at("then", 248.0, 700.0, 20.0),
            span_at("re-", 280.0, 700.0, 12.0),
        ];
        let ment = span_at("ment.", 72.0, 688.0, 24.0);
        let right = span_at("tide", 300.0, 688.0, 16.0);
        let page: Vec<TextSpan> = words.iter().cloned().chain([ment.clone(), right]).collect();
        assert!(wrap_returns_to_its_column(&words[8], &ment, page.iter()));
        // A right column's heading `Harbour-to-` beside a ragged left line
        // ending an em before it: the walk stops at the gutter the next row
        // shows, so the left column's next line read first does not
        // continue it.
        let left = span_at("stone quay pier", 72.0, 656.7, 216.0);
        let broken = span_at("Harbour-to-", 300.0, 656.7, 40.0);
        let left_next = span_at("ledger oar", 72.0, 646.7, 128.0);
        let under = span_at("Quay", 300.0, 646.7, 19.0);
        let page = [left.clone(), broken.clone(), left_next.clone(), under];
        assert!(!wrap_returns_to_its_column(&broken, &left_next, page.iter()));
    }

    /// A table whose single populated cell renders one run, plus an empty
    /// placeholder cell in the lattice beside it. `bbox` covers both.
    fn table_with_a_placeholder_cell() -> Table {
        let mut populated = TableCell::new("Region".to_string(), false);
        populated.bbox = Some(crate::geometry::Rect {
            x: 100.0,
            y: 700.0,
            width: 60.0,
            height: 12.0,
        });
        populated.spans = vec![span_at("Region", 102.0, 701.0, 34.0)];

        // The lattice square the detector left empty — no text was placed in it.
        let mut placeholder = TableCell::new(String::new(), false);
        placeholder.bbox = Some(crate::geometry::Rect {
            x: 160.0,
            y: 700.0,
            width: 60.0,
            height: 12.0,
        });

        let mut row = TableRow::new(false);
        row.add_cell(populated);
        row.add_cell(placeholder);

        let mut table = Table::new();
        table.add_row(row);
        table.bbox = Some(crate::geometry::Rect {
            x: 100.0,
            y: 700.0,
            width: 120.0,
            height: 12.0,
        });
        table
    }

    /// The loss half. A span whose origin lands in an empty lattice square is
    /// rendered by no cell, so suppressing it from prose deletes it from the
    /// document. The origin test said it belonged to the table; the cell's own
    /// ink says otherwise, and the ink is what gets rendered.
    #[test]
    fn test_span_no_cell_renders_is_left_to_prose() {
        let table = table_with_a_placeholder_cell();
        let orphan = OrderedTextSpan::new(span_at("footnote", 165.0, 703.0, 40.0), 0);

        assert_eq!(
            span_in_table(&orphan, std::slice::from_ref(&table)),
            None,
            "a span sitting in an empty lattice square was suppressed from prose \
             and is rendered by nobody, so it is lost from every surface"
        );
    }

    /// The counter-case, and the reason the predicate cannot simply answer
    /// `None`: a span the cell really does render must stay out of prose, or it
    /// appears twice.
    #[test]
    fn test_span_a_cell_renders_is_claimed_by_it() {
        let table = table_with_a_placeholder_cell();
        let owned = OrderedTextSpan::new(span_at("Region", 102.0, 701.0, 34.0), 0);

        assert_eq!(
            span_in_table(&owned, std::slice::from_ref(&table)),
            Some(0),
            "a span the cell renders was also emitted into prose, so it appears twice"
        );
    }

    /// A tagged table answers from marked content, which is exact — and it
    /// answers both ways, so an unclaimed span is not swept up by geometry.
    #[test]
    fn marked_content_decides_a_tagged_table_both_ways() {
        let mut cell = TableCell::new("Region".to_string(), false);
        cell.mcids = vec![7];
        cell.bbox = Some(crate::geometry::Rect {
            x: 100.0,
            y: 700.0,
            width: 60.0,
            height: 12.0,
        });
        let mut row = TableRow::new(false);
        row.add_cell(cell);
        let mut table = Table::new();
        table.add_row(row);
        table.bbox = Some(crate::geometry::Rect {
            x: 100.0,
            y: 700.0,
            width: 120.0,
            height: 12.0,
        });

        let mut inside = span_at("Region", 102.0, 701.0, 34.0);
        inside.mcid = Some(7);
        assert_eq!(
            span_in_table(&OrderedTextSpan::new(inside, 0), std::slice::from_ref(&table)),
            Some(0)
        );

        let mut other = span_at("caption", 102.0, 701.0, 34.0);
        other.mcid = Some(9);
        assert_eq!(
            span_in_table(&OrderedTextSpan::new(other, 0), std::slice::from_ref(&table)),
            None,
            "a span the table's marked content does not claim must reach prose, \
             even though it sits inside the table's bbox"
        );
    }

    /// A table carrying neither marked content nor cell spans still falls back
    /// to the geometric rule, which is all there is for it.
    #[test]
    fn test_bare_table_still_uses_the_geometric_rule() {
        let mut table = Table::new();
        table.add_row(TableRow::new(false));
        table.bbox = Some(crate::geometry::Rect {
            x: 100.0,
            y: 700.0,
            width: 120.0,
            height: 12.0,
        });
        let inside = OrderedTextSpan::new(span_at("Region", 102.0, 701.0, 34.0), 0);
        assert_eq!(span_in_table(&inside, std::slice::from_ref(&table)), Some(0));
    }

    // ========================================================================
    // Separator geometry for runs in a rotated writing frame
    // ========================================================================

    /// Build a span in a 90°-rotated writing frame on a `/Rotate 90` page.
    ///
    /// The arguments are the *raw* `bbox` the extractor stores, which for such
    /// a run is transposed: `w` is the cross-axis extent (the font size) and
    /// `h` is the advance along the writing axis. `page_bbox()` is what puts
    /// those back in the displayed frame.
    fn rotated_span(
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        fs: f32,
        text: &str,
    ) -> crate::layout::TextSpan {
        crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, h),
            font_size: fs,
            rotation_degrees: 90.0,
            page_rotation_applied: 90,
            ..Default::default()
        }
    }

    /// The fusing pair: a chart's month/year axis labels drawn with
    /// `Tm [0 18 -18 0]` on two text lines a `1.2 Td` step apart.
    fn nov_and_07() -> (crate::layout::TextSpan, crate::layout::TextSpan) {
        (
            rotated_span(483.0, 80.0, 18.0, 34.0, 18.0, "Nov"),
            rotated_span(490.0, 72.4, 18.0, 20.0, 18.0, "07"),
        )
    }

    /// The premise every assertion below rests on: for a rotated run the
    /// stored `bbox` is transposed, and only the displayed-frame box shows
    /// the two labels on separate lines.
    ///
    /// The content stream sets `0 18 -18 0 … Tm` and steps the year line by
    /// `1.2 Td` at 18 pt — exactly the 21.6 pt this asserts. Pinning it here
    /// means a change to `page_bbox` cannot silently invalidate the tests that
    /// follow.
    #[test]
    fn test_rotated_label_pair_is_two_lines_apart_in_the_displayed_frame() {
        let (nov, year) = nov_and_07();
        // Raw boxes: the advance sits in `height`, so the line separation is
        // invisible — 7.6 pt, less than the 9 pt half-em line threshold.
        assert!(
            (nov.bbox.y - year.bbox.y - 7.6).abs() < 0.05,
            "raw boxes are {:.2} pt apart in y, expected 7.6",
            nov.bbox.y - year.bbox.y
        );
        // Displayed boxes: the advance moves to `width` and the real line
        // step appears.
        let (pn, py) = (nov.page_bbox(), year.page_bbox());
        assert!(
            (pn.y - py.y - 21.60).abs() < 0.05,
            "displayed boxes are {:.2} pt apart in y, expected the 1.2 em Td step of 21.60",
            pn.y - py.y
        );
        assert!(
            (pn.width - 34.0).abs() < 0.05 && (pn.height - 18.0).abs() < 0.05,
            "the advance belongs in width for a displayed rotated run, got {pn:?}"
        );
    }

    /// Two labels on separate lines of a rotated axis are stacked, and the
    /// cell and paragraph renderers must separate them.
    ///
    /// Measured against the raw `bbox` the y difference is 7.6 pt against a
    /// 9 pt threshold, so the test reported "same line" and the two ran
    /// together as `Nov07` — a string no consumer can split back apart.
    #[test]
    fn test_rotated_axis_label_stacks_above_the_year_beneath_it() {
        let (nov, year) = nov_and_07();
        assert!(
            spans_are_stacked(&nov, &year),
            "the month and the year sit on two text lines 21.6 pt apart"
        );
    }

    /// The counter-case, and the reason the rule cannot simply widen its
    /// threshold: two labels genuinely on the *same* rotated line stay
    /// unstacked. Both `07`s below share the year line at 18 pt.
    #[test]
    fn two_labels_on_one_rotated_line_are_not_stacked() {
        let first = rotated_span(490.0, 72.4, 18.0, 20.0, 18.0, "07");
        let second = rotated_span(552.0, 72.4, 18.0, 20.0, 18.0, "08");
        assert!(!spans_are_stacked(&first, &second), "both years sit on one line of the axis");
    }

    /// Along the writing axis, two labels on one rotated line that are far
    /// apart must read as separated — the `07`/`08` pair above is 42 pt apart
    /// in the displayed frame and must not fuse into `0708`.
    #[test]
    fn test_gap_along_the_rotated_writing_axis_separates() {
        let first = rotated_span(490.0, 72.4, 18.0, 20.0, 18.0, "07");
        let second = rotated_span(552.0, 72.4, 18.0, 20.0, 18.0, "08");
        assert!(
            has_horizontal_gap(&first, &second),
            "42 pt between two year labels is a gap on any axis"
        );
    }

    /// Adjacent glyphs of one rotated word must still join. Splitting a
    /// rotated run into letters is the failure mode on the other side of this
    /// fix, so it gets its own assertion: two halves of `Harbourside` set
    /// back to back on the same rotated line, advance touching.
    #[test]
    fn adjacent_glyphs_of_a_rotated_word_do_not_separate() {
        // One displayed line is a shared `y + height` in the raw frame, with
        // the advance carried in raw `x` — the arrangement a rotated axis's
        // labels have. `Harbourside` stands for a rotated axis title, split
        // here near its midpoint.
        let first = rotated_span(104.0, 138.0, 28.0, 200.0, 28.0, "Harbour");
        // Next run begins exactly where the previous advance ended: displayed
        // x 104 + 200, same displayed y of 338.
        let second = rotated_span(304.0, 198.0, 28.0, 140.0, 28.0, "side");
        assert_eq!(
            first.page_bbox().y,
            second.page_bbox().y,
            "fixture must put both halves on one displayed line"
        );
        assert!(
            (second.page_bbox().x - (first.page_bbox().x + first.page_bbox().width)).abs() < 0.05,
            "fixture must make the second half continue the first's advance"
        );
        assert!(
            !has_horizontal_gap(&first, &second),
            "a continuing rotated run has no gap along its own axis"
        );
        assert!(
            !spans_are_stacked(&first, &second),
            "a continuing rotated run stays on its line"
        );
    }

    /// The unrotated control, at the identical numbers. `page_bbox()` is the
    /// identity at rotation 0, so upright pages cannot move — this is the
    /// guard that keeps the blast radius to rotated runs only.
    #[test]
    fn test_unrotated_pair_at_the_same_numbers_is_unchanged() {
        let nov = crate::layout::TextSpan {
            text: "Nov".to_string(),
            bbox: crate::geometry::Rect::new(483.0, 80.0, 18.0, 34.0),
            font_size: 18.0,
            ..Default::default()
        };
        let year = crate::layout::TextSpan {
            text: "07".to_string(),
            bbox: crate::geometry::Rect::new(490.0, 72.4, 18.0, 20.0),
            font_size: 18.0,
            ..Default::default()
        };
        assert_eq!(nov.page_bbox().x, nov.bbox.x, "rotation 0 must be identity");
        assert_eq!(nov.page_bbox().width, nov.bbox.width);
        // Upright, these overlap in x and sit 7.6 pt apart in y at 18 pt:
        // one line, no gap. That verdict is the status quo and must hold.
        assert!(!spans_are_stacked(&nov, &year));
        assert!(!has_horizontal_gap(&nov, &year));
    }

    // ========================================================================
    // · hyphenated wrap markers
    // ========================================================================

    /// [`hyphenated_wrap_len`] with no in-document attestation, which is the
    /// state every pre-existing case below was written against.
    fn wrap(line: &str, next: &str) -> Option<WrapClose> {
        hyphenated_wrap_len(line, next, &std::collections::HashSet::new(), false)
    }

    /// The lowercase tail is what says a wrap happened; the marker alone does
    /// not. Every case below is one `dehyphenate_line_breaks` already decides
    /// for the text surface, asserted here so the two cannot drift apart.
    #[test]
    fn test_hyphen_before_a_lowercase_tail_is_a_wrap() {
        assert_eq!(wrap("named after Ken-", "nedy, who"), Some(WrapClose::StripMarker(1)));
        // Trailing spaces before the break are part of the line, not the marker.
        assert_eq!(wrap("named after Ken-  ", "nedy"), Some(WrapClose::StripMarker(3)));
    }

    #[test]
    fn test_hyphen_before_a_capital_is_a_compound_and_is_kept() {
        assert_eq!(wrap("procedure, co-", "Worker relations"), None);
    }

    /// U+00AD is only ever a wrap, so it closes before either case — the one
    /// place the two markers legitimately differ.
    #[test]
    fn test_soft_hyphen_closes_before_either_case() {
        assert_eq!(wrap("Cross\u{00AD}", "sectional"), Some(WrapClose::StripMarker(2)));
        assert_eq!(wrap("Cross\u{00AD}", "Sectional"), Some(WrapClose::StripMarker(2)));
    }

    /// The reported case, and the one that decides the whole design: a compound
    /// hyphenated at its own hyphen carries **two** marks — the content hyphen
    /// and the wrap marker after it. Only the marker goes.
    ///
    /// The three possible answers were argued out in the issue:
    /// `Cross-sectional` is what poppler and the rest of the panel produce and
    /// what a reader means; `Cross-` + break + `sectional` is faithful to the
    /// layout but unhelpful; `Crosssectional` is *"not a word in any
    /// language"*. Only the first removes exactly the marker.
    #[test]
    fn test_content_hyphen_before_the_marker_survives_the_wrap() {
        // Two bytes for U+00AD, and nothing more — the hyphen stays.
        let line = "…information. Cross-\u{00AD}";
        let Some(WrapClose::StripMarker(len)) = wrap(line, "sectional") else {
            panic!("the wrap must close by stripping the marker");
        };
        assert_eq!(len, '\u{00AD}'.len_utf8(), "only the marker may be removed");
        assert!(
            line[..line.len() - len].ends_with("Cross-"),
            "the content hyphen must survive: {:?}",
            &line[..line.len() - len]
        );
        // The other document the issue names, same shape.
        assert_eq!(
            wrap("…analyses. Receiver-\u{00AD}", "operating"),
            Some(WrapClose::StripMarker('\u{00AD}'.len_utf8()))
        );
    }

    /// The marker still needs a word before it. A stray hyphen with no letter
    /// ahead of it is not a compound, so a marker after it closes nothing.
    #[test]
    fn test_marker_after_a_bare_hyphen_is_not_a_wrap() {
        assert_eq!(wrap("see -\u{00AD}", "note"), None);
    }

    /// Everything that is not a wrap: a hyphen with no word before it, a line
    /// that does not end on a marker at all, and an em dash.
    #[test]
    fn test_marker_with_no_word_before_it_is_not_a_wrap() {
        assert_eq!(wrap("see -", "note"), None);
        assert_eq!(wrap("no marker here", "continues"), None);
        assert_eq!(wrap("a dash\u{2014}", "then more"), None);
        assert_eq!(wrap("Ken-", ""), None);
    }

    // ------------------------------------------------------------------
    // The lexical-hyphen guard. Every case below is a shape where a hyphen
    // that belongs to the word was deleted.
    // ------------------------------------------------------------------

    /// **The document's own spelling is NOT used, and this records why.**
    ///
    /// Every reviewer proposed the same oracle: if the
    /// page writes the compound unbroken elsewhere, keep the hyphen. It is the
    /// right idea and it cannot be implemented from the converter, because the
    /// text reaching it has already been through span assembly, which joins
    /// some wraps itself. The oracle then reads the release's own output as
    /// evidence.
    ///
    /// A paper that breaks `singular` twice is the proof. Its spans are `sin-`,
    /// `gular values of`, `sin-`, `gular` — it never draws `sin-gular` — yet
    /// assembly merges both pairs, so the oracle finds it attested twice and
    /// turns a correct `singular` into `sin-gular`. A threshold cannot fix a
    /// witness that manufactures its own testimony.
    /// A span one line tall with an `x-y` token in it.
    fn line_span(text: &str) -> crate::layout::TextSpan {
        crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(0.0, 0.0, 200.0, 10.0),
            font_size: 10.0,
            ..Default::default()
        }
    }

    /// A run of `text` at `(x, y)`, 10 points tall.
    fn run_at(text: &str, x: f32, y: f32) -> crate::layout::TextSpan {
        crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, 200.0, 10.0),
            font_size: 10.0,
            ..Default::default()
        }
    }

    fn divides(lines: &[crate::layout::TextSpan]) -> bool {
        document_vocabulary(std::iter::once(lines)).contains(DIVIDES_WORDS_AT_A_HYPHEN)
    }

    /// A word broken at a line-end hyphen that the document also draws whole
    /// inside a line shows the document divides words with U+002D.
    #[test]
    fn test_a_word_broken_at_a_hyphen_and_drawn_whole_shows_division_at_a_hyphen() {
        let lines = [
            run_at("held at a fixed tempera-", 72.0, 700.0),
            run_at("ture for an hour; the temperature log", 72.0, 686.0),
        ];
        assert!(divides(&lines));
    }

    /// A compound broken at its hyphen, whose joined spelling the document
    /// never draws, is no such evidence; nor is a joined word the document
    /// also draws hyphenated.
    #[test]
    fn test_a_compound_broken_at_its_hyphen_is_no_evidence_of_division() {
        let lines = [
            run_at("keeps every panel fully self-", 72.0, 700.0),
            run_at("contained, so each one can be moved", 72.0, 686.0),
        ];
        assert!(!divides(&lines));
        let lines = [
            run_at("a co-op runs the co-op shop and the", 72.0, 700.0),
            run_at("the co-", 72.0, 686.0),
            run_at("op store sells the coop eggs too", 72.0, 672.0),
        ];
        assert!(!divides(&lines));
    }

    /// A hyphen drawn as a run of its own ends the word of the run before it.
    #[test]
    fn test_a_hyphen_drawn_as_its_own_run_ends_the_word_before_it() {
        let mut hyphen = run_at("-", 300.0, 700.0);
        hyphen.bbox = crate::geometry::Rect::new(300.0, 700.0, 3.0, 10.0);
        let lines = [
            run_at("held at a fixed tempera", 72.0, 700.0),
            hyphen,
            run_at("ture for an hour; the temperature log", 72.0, 686.0),
        ];
        assert!(divides(&lines));
    }

    /// A producer that draws each word as its own run still shows the word
    /// whole: a run of one word between two others on its line.
    #[test]
    fn test_a_word_drawn_as_its_own_run_inside_a_line_counts_as_drawn_whole() {
        let word = |t: &str, x: f32, y: f32| {
            let mut r = run_at(t, x, y);
            r.bbox = crate::geometry::Rect::new(x, y, 40.0, 10.0);
            r
        };
        let lines = [
            word("fixed", 72.0, 700.0),
            word("tempera-", 120.0, 700.0),
            word("ture", 72.0, 686.0),
            word("the", 72.0, 600.0),
            word("temperature", 120.0, 600.0),
            word("log", 170.0, 600.0),
        ];
        assert!(divides(&lines));
        // The word at a line's edge may be half of a wrap, and is not taken.
        let edge = [
            word("fixed", 72.0, 700.0),
            word("tempera-", 120.0, 700.0),
            word("ture", 72.0, 686.0),
            word("the", 72.0, 600.0),
            word("temperature", 120.0, 600.0),
        ];
        assert!(!divides(&edge));
    }

    /// A page built so every line-end hyphen sees every run stops when the
    /// page's budget is spent, and reports no division it has not found.
    #[test]
    fn test_a_page_that_puts_every_run_under_every_hyphen_is_bounded() {
        // Every hyphen's window, a line of 10,000 points below it, holds all
        // the runs beneath: 8,000 × 8,000 pairs without the budget.
        let mut lines: Vec<crate::layout::TextSpan> = (0..MAX_SEAM_PAGE_RUNS)
            .map(|k| {
                let mut r = run_at("ab-", k as f32, 10_000.0);
                r.font_size = 10_000.0;
                r
            })
            .collect();
        lines.extend((0..MAX_SEAM_PAGE_RUNS).map(|k| run_at("cd", k as f32, 600.0)));
        let started = std::time::Instant::now();
        assert!(!divides(&lines));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
    }

    /// One run of megabytes under many hyphens, a run of megabytes of spaces
    /// under them, and a head of megabytes are read only as far as the
    /// longest half of a word.
    #[test]
    fn test_a_run_of_megabytes_under_many_hyphens_is_read_only_a_word_deep() {
        let huge = "a".repeat(4 << 20);
        let mut lines: Vec<crate::layout::TextSpan> =
            (0..1000).map(|k| run_at("ab-", k as f32, 700.0)).collect();
        lines.push(run_at(&huge, 0.0, 686.0));
        lines.push(run_at(&format!("{huge}-"), 0.0, 400.0));
        lines.push(run_at("cd", 0.0, 386.0));
        lines.push(run_at(&" ".repeat(4 << 20), 300.0, 686.0));
        let started = std::time::Instant::now();
        assert!(!divides(&lines));
        // Read a word deep it takes about two seconds in a debug build; read
        // through, a run of megabytes under a thousand hyphens takes minutes.
        // The bound sits between the two, with room for a loaded machine.
        assert!(started.elapsed() < std::time::Duration::from_secs(30));
    }

    /// A candidate division comes back from its key as it went in, and two
    /// different ones never share a key, however their bytes line up.
    #[test]
    fn test_a_division_candidate_is_held_in_one_key() {
        let cases = [
            ("", ""),
            ("", "tail"),
            ("head", ""),
            ("ab", "cd"),
            ("abc", "d"),
            ("a", "bcd"),
            ("\u{4}\0\0\0", "x"),
            ("wort", "\u{fc}ber"),
        ];
        let mut keys = std::collections::HashSet::new();
        for (head, tail) in cases {
            let key = division_key(head, tail);
            assert_eq!(division_of_key(&key), (head, tail));
            assert!(keys.insert(key), "{head:?} {tail:?} shares a key");
        }
    }

    /// A hyphenated word drawn once on each of two pages is drawn again, as
    /// it is when one page draws it twice; drawn once it is not. The pages are
    /// read apart and added in page order.
    #[test]
    fn test_a_hyphenated_word_drawn_on_two_pages_is_drawn_again() {
        let again = format!("{COMPOUND_DRAWN_AGAIN_PREFIX}well-known");
        let page = || vec![run_at("one well-known two", 0.0, 700.0)];
        let mut once = DocumentVocabulary::default();
        once.add_page(&page());
        let once = once.finish();
        assert!(once.contains("well-known") && !once.contains(&again), "{once:?}");

        let mut two_pages = DocumentVocabulary::default();
        two_pages.add_page(&page());
        two_pages.add_read_page(PageVocabulary::of(&page()));
        assert!(two_pages.finish().contains(&again));

        let mut one_page = DocumentVocabulary::default();
        one_page.add_page(&[
            run_at("one well-known two", 0.0, 700.0),
            run_at("three well-known four", 0.0, 600.0),
        ]);
        assert!(one_page.finish().contains(&again));
    }

    /// A document of many pages, each offering many candidate divisions,
    /// keeps no more of them than the document-wide bound.
    #[test]
    fn test_a_documents_candidate_divisions_stay_within_their_bound() {
        // Letters only: a division's halves are alphabetic.
        let word = |mut n: usize| {
            let mut w = String::new();
            for _ in 0..4 {
                w.push(char::from(b'a' + (n % 26) as u8));
                n /= 26;
            }
            w
        };
        let mut vocabulary = DocumentVocabulary::default();
        for page in 0..64 {
            let mut lines: Vec<crate::layout::TextSpan> = Vec::new();
            for k in 0..200 {
                let y = 700.0 - 30.0 * (k % 20) as f32;
                lines.push(run_at(&format!("{}-", word(page * 1000 + k)), 0.0, y));
                lines.push(run_at(&word(500_000 + page * 1000 + k), 0.0, y - 14.0));
            }
            vocabulary.add_page(&lines);
        }
        // The pages offer more distinct pairs than the bound: it is reached
        // and not passed.
        assert_eq!(vocabulary.divisions.len(), MAX_VOCABULARY_DIVISIONS);
        assert!(vocabulary.division_bytes <= MAX_VOCABULARY_DIVISION_BYTES);
    }

    /// A run of spaces between the two lines does not hide the division.
    #[test]
    fn test_a_run_of_spaces_after_the_hyphen_does_not_hide_the_division() {
        let lines = [
            run_at("held at a fixed tempera-", 72.0, 700.0),
            run_at(" ", 280.0, 700.0),
            run_at("ture for an hour; the temperature log", 72.0, 686.0),
        ];
        assert!(divides(&lines));
    }

    /// Drawing order does not hide the division: the other column's line,
    /// drawn between the two halves, is passed over.
    #[test]
    fn test_a_division_is_found_when_another_column_is_drawn_between_its_halves() {
        let lines = [
            run_at("held at a fixed tempera-", 72.0, 700.0),
            run_at("Results were stable across", 320.0, 700.0),
            run_at("ture for an hour; the temperature log", 72.0, 686.0),
        ];
        assert!(divides(&lines));
    }

    /// The halves must be a line apart: a run beside the hyphen, or above
    /// it, is not where a wrapped word continues; nor is a capital, which
    /// opens a name.
    #[test]
    fn test_division_evidence_needs_the_next_line_down() {
        let whole = run_at("the temperature log was kept by hand", 72.0, 600.0);
        let beside = [
            run_at("held at a fixed tempera-", 72.0, 700.0),
            run_at("ture for an hour", 300.0, 700.0),
            whole.clone(),
        ];
        assert!(!divides(&beside));
        let above = [
            run_at("held at a fixed tempera-", 72.0, 700.0),
            run_at("ture for an hour", 72.0, 714.0),
            whole.clone(),
        ];
        assert!(!divides(&above));
        let capital = [
            run_at("held at a fixed tempera-", 72.0, 700.0),
            run_at("Ture for an hour", 72.0, 686.0),
            whole,
        ];
        assert!(!divides(&capital));
    }

    fn drawn_mid_line(spans: &[crate::layout::TextSpan]) -> std::collections::HashSet<String> {
        let mut words = std::collections::HashSet::new();
        hyphenated_words_drawn_mid_line(spans, &mut words);
        words
    }

    /// A run with a width for each character: its words' glyphs 6 pt each,
    /// each space `space` points wide and the one after word `wide` (counted
    /// from 0) `wide_pt` points.
    fn spaced_run(text: &str, space: f32, wide: usize, wide_pt: f32) -> crate::layout::TextSpan {
        let mut words = 0;
        let mut was_space = false;
        let char_widths = text
            .chars()
            .map(|c| {
                if c == ' ' {
                    let w = if words == wide && !was_space {
                        wide_pt
                    } else {
                        space
                    };
                    if !was_space {
                        words += 1;
                    }
                    was_space = true;
                    w
                } else {
                    was_space = false;
                    6.0
                }
            })
            .collect();
        crate::layout::TextSpan {
            char_widths,
            ..run_at(text, 54.0, 700.0)
        }
    }

    /// A word between two word spaces of one run is drawn whole there, even
    /// with the spaces widened to justify the line; a word just past a gap
    /// wider than an em begins the line of the next column the run was
    /// joined across, and is not taken for a word drawn whole. The word
    /// before the gap ends its column's line, and is.
    #[test]
    fn test_a_word_past_a_gutter_in_a_run_is_not_a_word_drawn_whole() {
        let key = |w: &str| format!("{STANDALONE_WORD_PREFIX}{w}");
        let justified = drawn_mid_line(&[spaced_run("the linen ing the cart", 8.0, 1, 8.0)]);
        assert!(justified.contains(&key("ing")), "word spaces: {justified:?}");
        let gutter = drawn_mid_line(&[spaced_run("the linen ing the cart", 2.5, 1, 15.0)]);
        assert!(!gutter.contains(&key("ing")), "past the gutter: {gutter:?}");
        assert!(gutter.contains(&key("linen")), "before the gutter: {gutter:?}");
        assert!(gutter.contains(&key("the")), "the line's other words stay: {gutter:?}");
        let no_widths = drawn_mid_line(&[run_at("the linen ing the cart", 54.0, 700.0)]);
        assert!(no_widths.contains(&key("ing")), "no widths, no gaps read: {no_widths:?}");
    }

    /// The head of the next column is a seam: higher than the line that broke
    /// and right of where it began. The next line of the same column is not,
    /// and neither is a run further down the page.
    #[test]
    fn test_column_seam_is_the_head_of_the_next_column() {
        let at = |x: f32, y: f32| crate::layout::TextSpan {
            text: "words".to_string(),
            bbox: crate::geometry::Rect::new(x, y, 210.0, 10.0),
            font_size: 10.0,
            ..Default::default()
        };
        let foot = at(72.0, 100.0);
        let head = at(320.0, 700.0);
        let page = [at(72.0, 700.0), foot.clone(), head.clone(), at(320.0, 90.0)];
        assert!(column_seam(&foot, &head, 10.0, &page));
        assert!(!column_seam(&foot, &at(72.0, 86.0), 10.0, &page), "the next line below");
        assert!(!column_seam(&foot, &at(72.0, 700.0), 10.0, &page), "the top of the same column");
        assert!(!column_seam(&foot, &at(320.0, 90.0), 10.0, &page), "lower on the page");
        // A run above it in its column: `next` is not the column's head.
        let mid = at(320.0, 500.0);
        assert!(!column_seam(&foot, &mid, 10.0, &page));
        // A run below `prev` in its column: `prev` is not the column's foot.
        let not_foot = [at(72.0, 60.0)];
        assert!(!column_seam(&foot, &head, 10.0, &not_foot));
        // Past the run cap the page is not scanned and the seam stays open.
        let crowded: Vec<_> = (0..=MAX_SEAM_PAGE_RUNS)
            .map(|_| at(1000.0, 400.0))
            .collect();
        assert!(!column_seam(&foot, &head, 10.0, &crowded));
    }

    /// A compound the document draws with its hyphen mid-line keeps the
    /// hyphen where it wraps: the document's own spelling is the oracle.
    #[test]
    fn test_a_compound_drawn_mid_line_keeps_its_hyphen_at_a_wrap() {
        let words = drawn_mid_line(&[
            line_span("For the sub-extremal grid, we space cells"),
            line_span("the out-of-scope case"),
        ]);
        assert_eq!(
            hyphenated_wrap_len("evolving the sub-", "extremal Q0 = 0.999", &words, false),
            Some(WrapClose::KeepHyphen)
        );
        assert_eq!(
            hyphenated_wrap_len("those are out-", "of-scope.", &words, false),
            Some(WrapClose::KeepHyphen)
        );
    }

    /// A wrap inside a web address keeps the address's hyphen, in plain text
    /// as in Markdown; a compound the document draws as two parts of a longer
    /// one keeps its hyphen where it wraps.
    #[test]
    fn test_a_wrap_in_an_address_or_a_drawn_longer_compound_keeps_its_hyphen() {
        let text = crate::converters::whitespace::cleanup_plain_text_with_words(
            "see https://www.example.org/guidance-regulatory-\ninformation-notes for more",
            false,
            None,
        );
        assert!(text.contains("guidance-regulatory-information-notes"), "{text}");
        let words = drawn_mid_line(&[line_span(
            "the call (store-garden-state) returns the parts of the value",
        )]);
        assert!(matches!(
            hyphenated_wrap_len("(fetch-garden-", "state)) of the store", &words, false),
            Some(WrapClose::KeepHyphen)
        ));
        let text = crate::converters::whitespace::cleanup_plain_text_with_words(
            "(fetch-garden-\nstate)) of the store",
            false,
            Some(&words),
        );
        assert!(text.contains("(fetch-garden-state))"), "{text}");
        // A syllable break with no such evidence still closes.
        assert!(matches!(
            hyphenated_wrap_len("the con-", "trollers of the line", &words, false),
            Some(WrapClose::StripMarker(_))
        ));
    }

    /// A word broken at a line-end hyphen whose two halves the document also
    /// sets as words of their own is still one word: the halves being words
    /// is no evidence the hyphen is the compound's (`every-` / `one` is
    /// `everyone`). Only the compound drawn with its hyphen mid-line is.
    #[test]
    fn test_a_wrap_between_two_words_of_the_document_is_joined() {
        let words = drawn_mid_line(&[
            line_span("every reader has one copy and one more on every shelf"),
            line_span("the out-of-scope case"),
        ]);
        assert!(matches!(
            hyphenated_wrap_len("for every-", "one of them", &words, false),
            Some(WrapClose::StripMarker(_))
        ));
        let text = crate::converters::whitespace::cleanup_plain_text_with_words(
            "for every-\none of them",
            false,
            Some(&words),
        );
        assert_eq!(text.trim(), "for everyone of them");
    }

    /// After a wrap hyphen, a run a fifth smaller or more continues no word;
    /// one in the line's own size, a blank run or an OCR layer's estimate
    /// does.
    #[test]
    fn test_a_wrap_run_of_another_size_is_told() {
        let run = |text: &str, fs: f32, mode: u8| TextSpan {
            text: text.to_string(),
            font_size: fs,
            render_mode: mode,
            ..Default::default()
        };
        let none: [&TextSpan; 0] = [];
        let line = run("close at hand-", 10.0, 0);
        assert!(wrap_run_of_another_size(&line, &run("index", 7.2, 0), none));
        assert!(!wrap_run_of_another_size(&line, &run("ful of tools", 10.0, 0), none));
        assert!(!wrap_run_of_another_size(&line, &run(" ", 12.0, 0), none));
        assert!(!wrap_run_of_another_size(&run("hand-", 10.0, 3), &run("ful", 7.0, 3), none));
        // A line that ends on no hyphen is not judged.
        let unbroken = run("close at hand", 10.0, 0);
        assert!(!wrap_run_of_another_size(&unbroken, &run("index", 7.2, 0), none));
        // A lone number in the margin: the next run with ink is measured.
        let at = |text: &str, x: f32, fs: f32| TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 700.0, 4.0 * text.len() as f32, fs),
            font_size: fs,
            ..Default::default()
        };
        let broken = at("every combi-", 110.0, 11.0);
        let number = at("1", 50.0, 7.0);
        assert!(!wrap_run_of_another_size(&broken, &number, [&at("nation", 72.0, 11.0)]));
        assert!(wrap_run_of_another_size(&broken, &number, [&at("a small note", 72.0, 7.0)]));
        // A marker inside the column is measured itself.
        let marker = at("1", 72.0, 6.0);
        assert!(wrap_run_of_another_size(&broken, &marker, [&at("a note", 76.5, 7.0)]));
    }

    /// A space the next run is drawn over: a short run with a real width
    /// table, the next run starting inside its space. A fallback width table
    /// (one advance for every glyph) or a run starting after the space is no
    /// such case.
    #[test]
    fn test_a_trailing_space_drawn_over_is_told() {
        let run = |text: &str, x: f32, w: f32, widths: Vec<f32>| TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 700.0, w, 10.0),
            font_size: 10.0,
            char_widths: widths,
            // The runs before the space in one subset, those after in another.
            font_name: if text.ends_with(' ') {
                "AAAAAA+Face"
            } else {
                "BBBBBB+Face"
            }
            .to_string(),
            ..Default::default()
        };
        let value = run("5k ", 110.0, 13.34, vec![5.56, 5.0, 2.78]);
        assert!(trailing_space_drawn_over(&value, &run("W", 120.56, 9.4, vec![9.4])));
        assert!(!trailing_space_drawn_over(&value, &run("W", 123.34, 9.4, vec![9.4])));
        let fallback = run("I ", 110.0, 11.0, vec![5.5, 5.5]);
        assert!(!trailing_space_drawn_over(&fallback, &run("am", 112.0, 11.0, vec![5.5, 5.5])));
        // A space widened by word spacing reaches over the next word, which
        // starts a word space past the last inked glyph: the space stands.
        let widened = run("to ", 100.0, 12.8, vec![2.78, 5.56, 4.46]);
        assert!(!trailing_space_drawn_over(
            &widened,
            &run("the", 110.5, 15.0, vec![2.78, 5.56, 5.56])
        ));
        // Drawn against the ink, the next run still takes the space back.
        assert!(trailing_space_drawn_over(
            &widened,
            &run("the", 108.5, 15.0, vec![2.78, 5.56, 5.56])
        ));
        // In the same font, an overdrawn space is that font's word boundary.
        let mut same = run("the", 108.5, 15.0, vec![2.78, 5.56, 5.56]);
        same.font_name = widened.font_name.clone();
        assert!(!trailing_space_drawn_over(&widened, &same));
        // Drawn into the previous word's letters in the same font.
        let mut into = run("the", 106.5, 15.0, vec![2.78, 5.56, 5.56]);
        into.font_name = widened.font_name.clone();
        // Drawn text keeps it: a label set against the next word.
        assert!(!trailing_space_drawn_over(&widened, &into));
        // An invisible text layer's pieces (render mode 3) are one word.
        let mut ocr_prev = widened.clone();
        ocr_prev.render_mode = 3;
        let mut ocr_next = into.clone();
        ocr_next.render_mode = 3;
        assert!(trailing_space_drawn_over(&ocr_prev, &ocr_next));
        // Drawn back over the space only, just past the last letter's ink:
        // the space the layer wrote stands, as a scanner's layer that starts
        // each word a little early over the space before it is read.
        let mut over_space = same.clone();
        over_space.render_mode = 3;
        assert!(!trailing_space_drawn_over(&ocr_prev, &over_space));
        // A word space or more past the ink, it is the next word.
        let mut next_word = run("the", 110.5, 15.0, vec![2.78, 5.56, 5.56]);
        next_word.font_name = widened.font_name.clone();
        next_word.render_mode = 3;
        assert!(!trailing_space_drawn_over(&ocr_prev, &next_word));
        // A rule of underscores after the word keeps the space.
        let mut rule = ocr_next.clone();
        rule.text = "__".to_string();
        assert!(!trailing_space_drawn_over(&ocr_prev, &rule));
        // Another face (a roman word, then an italic one) keeps the space too.
        let mut italic = run("the", 108.5, 15.0, vec![2.78, 5.56, 5.56]);
        italic.font_name = "Times-Italic".to_string();
        let mut roman = widened.clone();
        roman.font_name = "Times-Roman".to_string();
        assert!(!trailing_space_drawn_over(&roman, &italic));
    }

    /// A blank run under a run of ink on its line lies under it; one past
    /// the run's end, or on another line, does not.
    #[test]
    fn test_a_blank_run_under_a_run_of_ink_lies_under_it() {
        let run = |text: &str, x: f32, y: f32, w: f32, fs: f32| TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, fs),
            font_size: fs,
            ..Default::default()
        };
        let ink = run("a step that our plan takes with little e", 97.8, 269.1, 312.7, 10.0);
        assert!(blank_run_lies_under(&ink, &run(" ", 204.1, 267.5, 2.2, 9.0), None));
        assert!(!blank_run_lies_under(&ink, &run(" ", 410.5, 269.1, 2.5, 10.0), None));
        assert!(!blank_run_lies_under(&ink, &run(" ", 204.1, 255.0, 2.2, 10.0), None));
        assert!(!blank_run_lies_under(&ink, &run("ff", 204.1, 269.1, 6.0, 10.0), None));
    }

    /// A blank run drawn over a line's last glyph, with nothing after it on
    /// the line, is the word space at the line's end: it does not lie under
    /// the run. One whose next run goes on from the ink's end does.
    #[test]
    fn test_a_blank_run_over_the_last_glyph_does_not_lie_under_it() {
        let run = |text: &str, x: f32, w: f32| TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, 278.8, w, 9.5),
            font_size: 9.5,
            ..Default::default()
        };
        let line = run("a task of a member on its own or in a", 107.3, 284.0);
        let blank = run(" ", 388.5, 2.4);
        assert!(!blank_run_lies_under(&line, &blank, None));
        // The next line's first run, under the line: still the word space.
        let mut below = run("(group of tasks", 123.9, 60.0);
        below.bbox.y = 268.1;
        assert!(!blank_run_lies_under(&line, &blank, Some(&below)));
        // A run going on from the ink's end on its baseline: the blank lies
        // under the word it splits (`relev` + ` ` + `ant`).
        let on = run("ant", 391.2, 11.0);
        assert!(blank_run_lies_under(&line, &blank, Some(&on)));
        // A second blank right after the ink is the word space itself: the
        // first lies under the word (one space, not two).
        let space = run(" ", 391.3, 2.4);
        assert!(blank_run_lies_under(&line, &blank, Some(&space)));
        // The next word a gap past the ink's end (a seventh of an em): the
        // blank before it is the space between the two words.
        let next_word = run("ant", 392.6, 11.0);
        assert!(!blank_run_lies_under(&line, &blank, Some(&next_word)));
        // Ink of the run itself after the blank.
        assert!(blank_run_lies_under(&line, &run(" ", 200.0, 2.4), None));
    }

    /// A sign after a smaller run is measured in its own size when the
    /// smaller run can be its script; a sign many times larger (a brace
    /// drawn across lines) is measured in the smaller run.
    #[test]
    fn test_a_brace_across_lines_is_measured_in_the_smaller_run() {
        let run = |text: &str, y: f32, fs: f32| TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(100.0, y, 10.0, fs),
            font_size: fs,
            ..Default::default()
        };
        // A brace drawn across lines, its baseline 18 pt over the word's.
        assert_eq!(sign_size_after(&run("form.", 566.9, 9.0), &run("}", 585.2, 108.0)), 9.0);
        // A display formula's large delimiter on its line after a subscript.
        assert_eq!(sign_size_after(&run("i", 698.0, 7.0), &run(")", 700.0, 24.0)), 24.0);
        // A subscript whose box stands 8 pt under a 36 pt delimiter's
        // baseline, drawn 2 pt higher than its box (a snap moved it): on the
        // baselines it was drawn on, one line.
        let mut snapped = run("i", 697.0, 7.0);
        snapped.snap_shift = 2.0;
        assert_eq!(sign_size_after(&snapped, &run(")", 705.0, 36.0)), 36.0);
        // A closing parenthesis after a script, a little larger.
        assert_eq!(sign_size_after(&run("n", 703.0, 7.0), &run(")", 700.0, 10.0)), 10.0);
    }

    /// Words joined by a slash are prose, not an address: a syllable break in
    /// the last of them closes like any other, in plain text and in Markdown.
    /// A host before the slash, a scheme or a root slash still marks one.
    #[test]
    fn test_a_wrap_in_words_joined_by_a_slash_is_closed() {
        let text = crate::converters::whitespace::cleanup_plain_text_with_words(
            "the paired input/out-\nput of the sample",
            false,
            None,
        );
        assert!(text.contains("input/output of"), "{text}");
        let words = drawn_mid_line(&[line_span("a plain line of text")]);
        assert!(matches!(
            hyphenated_wrap_len("a handheld/desk-", "top unit", &words, false),
            Some(WrapClose::StripMarker(_))
        ));
        assert!(!word_is_an_address("input/out"));
        assert!(!word_is_an_address("(input/out"));
        assert!(word_is_an_address("example.org/guidance"));
        assert!(word_is_an_address("/usr/local/share"));
        assert!(word_is_an_address("https://example"));
        assert!(word_is_an_address("src/main_loop"));
        assert!(word_is_an_address("docs/v2"));
        assert!(word_is_an_address("a/b/c"));
        assert!(!word_is_an_address("e.g./two"));
        assert!(!word_is_an_address("U.S./east"));
    }

    /// One mid-line sighting of a hyphenated spelling does not outweigh the
    /// document drawing the word whole: a printer's slip must not turn every
    /// wrap of a common word into the slip.
    /// The wrap's own hyphen is the last: one inside the head stays.
    #[test]
    fn test_a_compound_with_a_hyphen_of_its_own_is_divided_at_its_wrap() {
        let attested: std::collections::HashSet<String> = [
            "well-in-formation".to_string(),
            "well-information".to_string(),
        ]
        .into_iter()
        .collect();
        assert!(!compound_attested_at_wrap("the well-in", "formation here", &attested));
    }

    #[test]
    fn test_a_compound_drawn_mid_line_gives_way_to_the_word_drawn_whole() {
        let words = drawn_mid_line(&[
            line_span("the official under-standing or testimony"),
            line_span("all the information held here today"),
        ]);
        assert!(matches!(
            hyphenated_wrap_len("for the in-", "formation requested", &words, false),
            Some(WrapClose::StripMarker(_))
        ));
        let text = crate::converters::whitespace::cleanup_plain_text_with_words(
            "for the in-\nformation requested",
            false,
            Some(&words),
        );
        assert_eq!(text.trim(), "for the information requested");
    }

    /// **The oracle cannot vouch for itself.** Span assembly joins some
    /// wraps, so a span may hold `sin-gular` that the page broke across two
    /// lines (the page draws only `sin-` and `gular`). Such a
    /// span is two lines tall and is no evidence; a hyphen at a span's edge is
    /// none either.
    #[test]
    fn test_a_span_two_lines_tall_attests_nothing() {
        let joined = crate::layout::TextSpan {
            bbox: crate::geometry::Rect::new(0.0, 0.0, 200.0, 22.0),
            ..line_span("the smallest sin-gular value")
        };
        let words = drawn_mid_line(&[joined, line_span("a broken sin-"), line_span("-gular")]);
        assert!(
            words.iter().all(|w| w.starts_with(STANDALONE_WORD_PREFIX)),
            "no hyphenated word is attested: {words:?}"
        );
        assert_eq!(
            hyphenated_wrap_len("the smallest sin-", "gular value", &words, false),
            Some(WrapClose::StripMarker(1))
        );
    }

    /// One character before the hyphen is never a hyphenation point.
    ///
    /// §14.8.2.2.3's break is offered *inside* a word, and there is no inside
    /// after one glyph. The sweep found `G-equivariant`, `m-charges` and
    /// `N-effects` all corrupted this way; the first two are the subject terms
    /// of their own papers.
    #[test]
    fn test_single_letter_before_the_hyphen_keeps_it() {
        for (head, tail) in [
            ("the monoid of G-", "equivariant functions"),
            ("little 𝛼-fractional 𝑚-", "charges ch𝑚"),
            ("the N-", "effects of fertilization"),
        ] {
            assert_eq!(wrap(head, tail), Some(WrapClose::KeepHyphen), "{head:?} + {tail:?}");
        }
    }

    /// A digit before the hyphen, same reasoning.
    #[test]
    fn test_digit_before_the_hyphen_keeps_it() {
        assert_eq!(
            wrap("both with a two- and a 3-", "axis spectrometer"),
            Some(WrapClose::KeepHyphen)
        );
    }

    /// A URL's hyphens are address, not typography.
    ///
    /// A file whose whole content is one URL had a hyphen deleted from its
    /// path, so the link no longer resolved.
    #[test]
    fn test_url_keeps_every_hyphen() {
        assert_eq!(
            wrap("https://example.com/garden/tool-shed-", "catalogue"),
            Some(WrapClose::KeepHyphen)
        );
        assert_eq!(wrap("see www.harbour-", "gazette.example/news"), Some(WrapClose::KeepHyphen));
    }

    /// **The control.** A genuine line-break hyphenation must still close, or
    /// the guard has simply disabled the feature the release added.
    ///
    /// `origi-` is not a word and appears nowhere unbroken, so nothing in the
    /// guard fires and the marker goes — which is the case the feature
    /// exists for.
    #[test]
    fn test_real_wrap_still_closes_with_the_guard_in_place() {
        let attested = drawn_mid_line(&[
            line_span("the sub-extremal grid and the well-known data-driven method"),
            line_span("another sub-extremal data-driven well-known line"),
        ]);
        for (head, tail) in [
            ("the origi-", "nal document"),
            ("in-", "formation about"),
            ("classifica-", "tion of the"),
            ("Na-", "tional Library"),
        ] {
            assert_eq!(
                hyphenated_wrap_len(head, tail, &attested, false),
                Some(WrapClose::StripMarker(1)),
                "{head:?} + {tail:?} is a real hyphenation and must close"
            );
        }
    }

    /// A content hyphen inside a line never reaches this predicate, because
    /// the line does not end there — asserted so a future caller cannot pass
    /// one in and have it silently deleted.
    #[test]
    fn test_content_hyphen_mid_line_is_not_a_wrap() {
        assert_eq!(wrap("a state-of-the-art review", "of every"), None);
    }
}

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
mod page_seam_tests {
    use super::*;
    use std::collections::HashSet;

    /// A page's body runs, one per entry, top down: text, left edge, size.
    fn body(lines: &[(&str, f32, f32)]) -> Vec<TextSpan> {
        lines
            .iter()
            .enumerate()
            .map(|(n, &(text, x, size))| TextSpan {
                text: text.to_string(),
                // A run's width is its drawn extent: about half an em a
                // character, so a label is narrow and a line of text wide.
                bbox: crate::geometry::Rect::new(
                    x,
                    700.0 - 14.0 * n as f32,
                    0.5 * size * text.chars().count() as f32,
                    size,
                ),
                font_size: size,
                ..Default::default()
            })
            .collect()
    }

    /// Body text at 10 pt from the left margin, each line a full measure.
    fn prose(lines: &[&str]) -> Vec<TextSpan> {
        let mut spans = body(&lines.iter().map(|&l| (l, 72.0, 10.0)).collect::<Vec<_>>());
        for s in &mut spans {
            s.bbox.width = 300.0;
        }
        spans
    }

    fn joined(
        pages: &[&str],
        bodies: Vec<Vec<TextSpan>>,
        running: &[&str],
        words: &[&str],
        surface: PageSurface,
    ) -> Vec<String> {
        let mut pages: Vec<String> = pages.iter().map(|p| p.to_string()).collect();
        let words: HashSet<String> = words.iter().map(|w| w.to_string()).collect();
        let running: HashSet<String> = running.iter().map(|w| w.to_string()).collect();
        let seam = |k: usize| PageSeam {
            running: std::sync::OnceLock::from(running.clone()),
            hyphens_declared: false,
            spans: std::sync::Arc::new(bodies[k].clone()),
        };
        close_hyphen_across_pages(&mut pages, seam, &words, surface);
        pages
    }

    /// The word moves back to the page it began on, past the footer under
    /// it and the header over its continuation.
    #[test]
    fn test_a_word_broken_at_a_page_break_joins_past_its_running_lines() {
        let pages = joined(
            &[
                "The rule of govern-\n\nQuarterly Review 1\n",
                "Quarterly Review 2\n\nment holds for all.\n",
            ],
            vec![
                prose(&["An opening line.", "The rule of govern-"]),
                prose(&["ment holds for all.", "A second line."]),
            ],
            &["Quarterly", "Review", "1", "2"],
            &[],
            PageSurface::Markdown,
        );
        assert_eq!(pages[0], "The rule of government\n\nQuarterly Review 1\n");
        assert_eq!(pages[1], "Quarterly Review 2\n\nholds for all.\n");
    }

    /// A running header that never changes is not flagged by the artifact
    /// pass; repeating at the head of the page before, it is passed over.
    #[test]
    fn test_an_unchanging_running_header_does_not_stop_the_join() {
        let pages = joined(
            &[
                "Field Notes\n\nThe rule of govern-\n",
                "Field Notes\n\nment holds for all.\n",
            ],
            vec![
                prose(&["An opening line.", "The rule of govern-"]),
                prose(&["ment holds for all.", "A second line."]),
            ],
            &[],
            &[],
            PageSurface::Text,
        );
        assert_eq!(pages[0], "Field Notes\n\nThe rule of government\n");
        assert_eq!(pages[1], "Field Notes\n\nholds for all.\n");
    }

    /// A heading opening the next page continues nothing.
    #[test]
    fn test_a_page_opening_on_a_heading_keeps_the_hyphen() {
        let bodies = || {
            vec![
                prose(&["An opening line.", "The rule of govern-"]),
                prose(&["Ment holds for all.", "A second line."]),
            ]
        };
        let before = [
            "The rule of govern-\n",
            "## results\n\nment holds for all.\n",
        ];
        assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Markdown), before);
        let before = ["The rule of govern-\n", "Ment holds for all.\n"];
        assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Text), before);
    }

    /// A compound the document draws whole keeps its hyphen across the break.
    #[test]
    fn test_a_compound_split_at_a_page_break_keeps_its_hyphen() {
        let pages = joined(
            &["a well-\n", "known result\n"],
            vec![
                prose(&["An opening line.", "a well-"]),
                prose(&["known result", "More."]),
            ],
            &[],
            &["well-known"],
            PageSurface::Text,
        );
        assert_eq!(pages, ["a well-known\n", "result\n"]);
    }

    /// A title word whose initial is a run of its own is one word; runs a
    /// word gap apart, or on another line, are not.
    #[test]
    fn test_runs_form_one_word_only_without_a_word_gap() {
        let run = |text: &str, x: f32, y: f32, w: f32| crate::layout::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, 64.0),
            font_size: 64.0,
            ..Default::default()
        };
        assert!(runs_form_one_word(
            &run("T", 170.5, 512.4, 42.2),
            &run("he", 205.7, 512.4, 67.7)
        ));
        assert!(!runs_form_one_word(
            &run("The", 100.0, 512.4, 100.0),
            &run("Advantage", 216.0, 512.4, 280.0)
        ));
        assert!(!runs_form_one_word(
            &run("T", 170.5, 512.4, 42.2),
            &run("he", 205.7, 453.4, 67.7)
        ));
    }

    /// A label of several levels says more than a list's numbering; a
    /// single marker in any of its forms does not.
    #[test]
    fn test_only_a_label_of_several_levels_is_a_multi_level_number() {
        for label in ["1.1", "2.3.4", "A.1", "1.2."] {
            assert!(is_multi_level_number(label), "{label}");
        }
        for label in [
            "1.", "(a)", "[1]", "1", "a", "1:", "xviii.", "A)", "-", "\u{2022}",
        ] {
            assert!(!is_multi_level_number(label), "{label}");
        }
    }

    /// A value split from its label by a paragraph break joins it, unless
    /// the converter knows the value stands apart from the line above.
    #[test]
    fn test_a_value_known_to_stand_apart_is_not_joined_to_its_label() {
        let text = "Grand Total\n\n$750.00\n";
        assert_eq!(merge_key_value_pairs(text), "Grand Total $750.00\n");
        assert_eq!(merge_key_value_pairs_except(text, |l| l.starts_with("$750")), text);
    }

    /// In HTML the seam is between paragraphs.
    #[test]
    fn test_an_html_paragraph_split_at_a_page_break_joins() {
        let pages = joined(
            &[
                "<p>The rule of govern-</p>\n<p>Folio 7</p>\n",
                "<p>ment held.</p>\n<p>Next point.</p>\n",
            ],
            vec![
                prose(&["An opening line.", "The rule of govern-"]),
                prose(&["ment held.", "Next point."]),
            ],
            &["Folio", "7"],
            &[],
            PageSurface::Html,
        );
        assert_eq!(pages[0], "<p>The rule of government</p>\n<p>Folio 7</p>\n");
        assert_eq!(pages[1], "<p>held.</p>\n<p>Next point.</p>\n");
    }

    /// A text in a script without word spaces continues the same way: the
    /// test is the layout, not the words.
    #[test]
    fn test_the_continuation_is_judged_by_layout_in_any_script() {
        let pages = joined(
            &["Правило управле-\n", "ния действует.\n"],
            vec![
                prose(&["Первая строка.", "Правило управле-"]),
                prose(&["ния действует.", "Вторая строка."]),
            ],
            &[],
            &[],
            PageSurface::Text,
        );
        assert_eq!(pages, ["Правило управления\n", "действует.\n"]);
    }

    /// A page that opens on a figure's labels — lined up with one another
    /// but each an em or two wide, or placed where no line of text starts —
    /// is no continuation, and neither is a number before a dash.
    #[test]
    fn test_a_figure_label_or_a_number_is_not_a_continuation() {
        let foot = || prose(&["An opening line.", "the maximum a poste-"]);
        let before = ["the maximum a poste-\n", "a\n"];
        let labels = body(&[("a", 62.0, 10.0), ("b", 62.0, 10.0), ("c", 62.0, 10.0)]);
        assert_eq!(joined(&before, vec![foot(), labels], &[], &[], PageSurface::Text), before);
        let mut placed = prose(&["The text goes on.", "And on."]);
        placed.push(body(&[("a a 50 2.0", 240.0, 10.0)]).remove(0));
        let before = ["the maximum a poste-\n", "a a 50 2.0\n"];
        assert_eq!(joined(&before, vec![foot(), placed], &[], &[], PageSurface::Text), before);
        let before = ["Gain error at 20-\n", "at the start of the range\n"];
        let bodies = vec![
            prose(&["An opening line.", "Gain error at 20-"]),
            prose(&["at the start of the range", "More."]),
        ];
        assert_eq!(joined(&before, bodies, &[], &[], PageSurface::Text), before);
    }

    /// A scanned page's recognised text sets each line at its own rounded
    /// size; the continuation is still a line of the column.
    #[test]
    fn test_a_continuation_at_another_size_still_joins() {
        let mut next = prose(&["ment held for all.", "A second line."]);
        next[0].font_size = 9.0;
        let pages = joined(
            &["The rule of govern-\n", "ment held for all.\n"],
            vec![prose(&["An opening line.", "The rule of govern-"]), next],
            &[],
            &[],
            PageSurface::Text,
        );
        assert_eq!(pages, ["The rule of government\n", "held for all.\n"]);
    }

    /// A table row or a list item on either side is no paragraph to join.
    #[test]
    fn test_a_table_row_at_the_page_foot_is_not_joined() {
        let bodies = || {
            vec![
                prose(&["An opening line.", "| a | b- |"]),
                prose(&["c is next", "More."]),
            ]
        };
        let before = ["| a | b- |\n", "c is next\n"];
        assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Markdown), before);
        let before = ["text of govern-\n", "- ment item\n"];
        assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Markdown), before);
    }

    fn ordered(text: &str, x: f32, y: f32, w: f32, size: f32, rise: f32) -> OrderedTextSpan {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, w, size),
                font_size: size,
                snap_shift: 0.0,
                drawn_parts: Vec::new(),
                text_rise: rise,
                ..Default::default()
            },
            0,
        )
    }

    /// A title the outline lists is read over the runs that spell it, a whole
    /// line of them; a line that goes on past it is not the title.
    #[test]
    fn test_an_outline_title_is_matched_over_split_runs() {
        let titles = vec![("6.5electricalcharacteristics".to_string(), 2u8, f32::NAN)];
        let owned = [
            ordered("6.5 ", 72.0, 700.0, 18.0, 11.0, 0.0),
            ordered("Electrical Characteristics", 92.0, 700.0, 120.0, 11.0, 0.0),
            ordered("body text follows on the next line", 72.0, 680.0, 150.0, 9.0, 0.0),
        ];
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        assert_eq!(
            outline_heading_levels(&spans, Some(&titles), None, &[]),
            vec![Some(2), Some(2), None]
        );
        // The same words with a page number after them on the line are a
        // contents entry, not the heading.
        let entry = [
            ordered("6.5 Electrical Characteristics", 72.0, 700.0, 140.0, 11.0, 0.0),
            ordered("10", 230.0, 700.0, 10.0, 11.0, 0.0),
        ];
        let spans: Vec<&OrderedTextSpan> = entry.iter().collect();
        assert_eq!(outline_heading_levels(&spans, Some(&titles), None, &[]), vec![None, None]);
        // And no titles, no levels.
        assert_eq!(outline_heading_levels(&spans, None, None, &[]), vec![None, None]);
    }

    /// Two outline entries that spell the same title, at different levels,
    /// name one span range: the first entry's level is the heading's, and the
    /// answer does not depend on the order candidates are visited in.
    #[test]
    fn test_two_outline_entries_for_one_span_range_resolve_to_the_first() {
        let owned = [
            ordered("Overview", 72.0, 700.0, 60.0, 11.0, 0.0),
            ordered("body text follows on the next line", 72.0, 680.0, 150.0, 9.0, 0.0),
        ];
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        let titles = vec![
            ("overview".to_string(), 1u8, f32::NAN),
            ("overview".to_string(), 3u8, f32::NAN),
        ];
        for _ in 0..20 {
            assert_eq!(
                outline_heading_levels(&spans, Some(&titles), None, &[]),
                vec![Some(1), None]
            );
        }
        let swapped = vec![titles[1].clone(), titles[0].clone()];
        assert_eq!(outline_heading_levels(&spans, Some(&swapped), None, &[]), vec![Some(3), None]);
    }

    /// One copy of a title is the heading: the one nearest the view's top, not
    /// a copy in the margin, not a cell of a table.
    #[test]
    fn test_one_copy_of_an_outline_title_is_the_heading() {
        let mut owned = [
            ordered("Results", 72.0, 770.0, 40.0, 9.0, 0.0),
            ordered("Results", 72.0, 700.0, 40.0, 9.0, 0.0),
            ordered("Results", 72.0, 500.0, 40.0, 9.0, 0.0),
        ];
        for s in owned.iter_mut() {
            s.span.font_weight = crate::layout::FontWeight::Bold;
        }
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        let extent = Some((0.0, 792.0));
        let none_given = vec![("results".to_string(), 1u8, f32::NAN)];
        // The margin copy is no heading; of the others the highest is.
        assert_eq!(
            outline_heading_levels(&spans, Some(&none_given), extent, &[]),
            vec![None, Some(1), None]
        );
        // With a view top, the copy nearest it.
        let at_500 = vec![("results".to_string(), 1u8, 505.0)];
        assert_eq!(
            outline_heading_levels(&spans, Some(&at_500), extent, &[]),
            vec![None, None, Some(1)]
        );
        // A cell of a table is none.
        assert_eq!(
            outline_heading_levels(&spans, Some(&none_given), extent, &[false, true, false]),
            vec![None, None, Some(1)]
        );
    }

    /// A paragraph the outline names, set as body text, is no heading; the
    /// same line set bold is one.
    #[test]
    fn test_an_outline_names_a_body_paragraph_and_it_stays_a_paragraph() {
        let titles = vec![("thegatesopenatdusk.".to_string(), 1u8, f32::NAN)];
        let mut owned = [
            ordered("The keeper walks along the lock", 72.0, 720.0, 300.0, 10.0, 0.0),
            ordered("The gates open at dusk.", 72.0, 700.0, 120.0, 10.0, 0.0),
            ordered("and the river bends past the mill", 72.0, 680.0, 300.0, 10.0, 0.0),
        ];
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        assert_eq!(outline_heading_levels(&spans, Some(&titles), None, &[]), vec![None; 3]);
        owned[1].span.font_weight = crate::layout::FontWeight::Bold;
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        assert_eq!(
            outline_heading_levels(&spans, Some(&titles), None, &[]),
            vec![None, Some(1), None]
        );
        // A numbered title at the body's size in the body's face is one.
        let numbered = vec![("1.introduction".to_string(), 1u8, f32::NAN)];
        let owned = [
            ordered("The keeper walks along the lock", 72.0, 720.0, 300.0, 10.0, 0.0),
            ordered("1. Introduction", 72.0, 700.0, 80.0, 10.0, 0.0),
            ordered("and the river bends past the mill", 72.0, 680.0, 300.0, 10.0, 0.0),
        ];
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        assert_eq!(
            outline_heading_levels(&spans, Some(&numbered), None, &[]),
            vec![None, Some(1), None]
        );
    }

    /// Raised and lowered runs: by baseline, by declared text rise, and not by
    /// a smaller run on its base's own baseline.
    #[test]
    fn test_raised_and_lowered_runs_are_scripts() {
        let owned = [
            ordered("word", 72.0, 700.0, 40.0, 11.0, 0.0),
            ordered("1", 112.0, 705.0, 4.0, 7.0, 0.0),
            ordered("word", 72.0, 600.0, 40.0, 11.0, 0.0),
            ordered("2", 112.0, 597.0, 4.0, 7.0, 0.0),
            ordered("word", 72.0, 500.0, 40.0, 11.0, 0.0),
            ordered("unit", 112.0, 500.0, 18.0, 7.0, 0.0),
            ordered("word", 72.0, 400.0, 40.0, 11.0, 0.0),
            ordered("3", 112.0, 400.0, 4.0, 7.0, 0.5),
        ];
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        assert_eq!(script_levels(&spans), vec![0, 1, 0, -1, 0, 0, 0, 1]);
    }

    /// A page whose most common size is the document's body keeps that body as
    /// its heading base whether or not a smaller note shares the page: the 12 pt
    /// ceiling is for a page with no body of its own.
    #[test]
    fn test_the_documents_body_is_the_heading_base_on_a_page_with_a_note() {
        let run = |size: f32, y: f32| {
            OrderedTextSpan::new(
                TextSpan {
                    text: "words".to_string(),
                    bbox: crate::geometry::Rect::new(72.0, y, 40.0, size),
                    font_size: size,
                    ..Default::default()
                },
                0,
            )
        };
        let mut owned: Vec<OrderedTextSpan> =
            (0..6).map(|k| run(14.0, 600.0 - 18.0 * k as f32)).collect();
        owned.push(run(18.0, 700.0));
        owned.push(run(10.0, 60.0));
        let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
        // Without the document's body the page measures itself and is capped.
        assert_eq!(heading_base(&spans, true, None).size, 12.0);
        // With it, the page's most common size is the body.
        assert_eq!(heading_base(&spans, true, Some(14.0)).size, 14.0);
        // A page whose most common size is smaller than the body keeps its own.
        let labels: Vec<OrderedTextSpan> =
            (0..6).map(|k| run(9.5, 600.0 - 12.0 * k as f32)).collect();
        let spans: Vec<&OrderedTextSpan> = labels.iter().collect();
        assert_eq!(heading_base(&spans, true, Some(14.0)).size, 9.5);
        // And a page of display lines in a document of 14 pt text (a slide, a
        // poster) keeps its own measure: the document's body does not turn
        // each of its large lines into a heading.
        let mut slide: Vec<OrderedTextSpan> =
            (0..8).map(|k| run(20.0, 600.0 - 24.0 * k as f32)).collect();
        slide.push(run(14.0, 100.0));
        let spans: Vec<&OrderedTextSpan> = slide.iter().collect();
        assert_eq!(
            heading_base(&spans, true, Some(14.0)).size,
            heading_base(&spans, true, None).size
        );
    }
}

#[cfg(test)]
mod chrome_paragraph_tests {
    use super::*;
    use crate::model::{ArtifactType, PaginationSubtype};

    fn run(text: &str, x: f32, y: f32, chrome: bool) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            font_size: 10.0,
            bbox: crate::geometry::Rect::new(x, y, 60.0, 10.0),
            artifact_type: chrome.then_some(ArtifactType::Pagination(PaginationSubtype::Header)),
            ..TextSpan::default()
        }
    }

    #[test]
    fn test_chrome_and_content_part_between_lines_and_never_within_one() {
        let head = run("Running head", 72.0, 760.0, true);
        let body = run("Body under it", 72.0, 748.0, false);
        let next_head = run("Second head line", 72.0, 748.0, true);
        let beside = run("label", 20.0, 760.0, false);
        assert!(chrome_meets_content(&body, &head), "chrome, then body on the next line");
        assert!(!chrome_meets_content(&next_head, &head), "two lines of one running element");
        assert!(!chrome_meets_content(&head, &beside), "one line, chrome beside content");
        assert!(!chrome_meets_content(&body, &run("Body above", 72.0, 762.0, false)));
        // A repeated cell and the row's values a few points off its baseline.
        let cell = run("Band name", 72.0, 500.0, true);
        let values = run("2440 | 17", 200.0, 506.0, false);
        assert!(!chrome_meets_content(&values, &cell), "one row of a table");
        // White space between two lines of chrome parts nothing.
        let blank = run(" ", 72.0, 738.0, false);
        assert!(!chrome_meets_content(&blank, &head));
        assert!(!chrome_meets_content(&next_head, &blank));
        // A running line inferred from repetition parts nothing.
        let mut inferred = run("Repeated terms line", 72.0, 748.0, false);
        inferred.artifact_type = Some(ArtifactType::InferredRunningLine);
        assert!(!chrome_meets_content(&inferred, &run("Body above", 72.0, 762.0, false)));
    }

    #[cfg(test)]
    mod line_separation_tests {
        use super::*;

        /// A word turned 48° clockwise (text matrix 2.10 −2.35 2.35 2.10, 3.15 pt
        /// glyphs): its first letter is one run, the rest a second run starting
        /// where the letter's advance ends. Both runs share one baseline, so they
        /// are on one line however long each run is; the hull of a longer run
        /// reaches further down the page, which is no line step.
        #[test]
        fn test_two_runs_on_one_slanted_baseline_are_one_line() {
            let run = |text: &str, x: f32, y: f32, width: f32| TextSpan {
                text: text.to_string(),
                font_size: 3.15,
                bbox: crate::geometry::Rect::new(x, y, width, 3.15),
                rotation_degrees: -48.26,
                ..TextSpan::default()
            };
            let letter = run("k", 363.86, 492.6, 2.1);
            let rest = run("aremotil us", 365.2, 491.16, 18.48);
            let step = line_separation_y(&letter, &rest);
            assert!(step < 0.5 * 3.15, "a line step of {step} between runs on one baseline");
        }

        /// An axis's tick labels each turned 45°, set side by side along the
        /// axis: their baselines are parallel and a label apart, but the page
        /// sets them on one row, and they stay on it.
        #[test]
        fn test_slanted_tick_labels_side_by_side_stay_on_one_row() {
            let tick = |text: &str, x: f32| TextSpan {
                text: text.to_string(),
                font_size: 7.0,
                bbox: crate::geometry::Rect::new(x, 100.0, 18.0, 7.0),
                rotation_degrees: 45.0,
                ..TextSpan::default()
            };
            let step = line_separation_y(&tick("0.0025", 130.0), &tick("0.0050", 160.0));
            assert!(step < 0.5 * 7.0, "a line step of {step} between ticks on one row");
        }
    }
}
