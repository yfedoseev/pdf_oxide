//! HTML output converter.
//!
//! Converts ordered text spans to HTML format with support for:
//! - **Layout Mode**: CSS absolute positioning to preserve spatial document layout
//! - **Semantic Mode**: HTML5 semantic elements (h1-h3, p, strong, em)
//! - **Style Preservation**: Font weight, italics, and color attributes
//! - **Proper Escaping**: XSS-safe HTML output

use crate::error::Result;
use crate::layout::FontWeight;
use crate::pipeline::{OrderedTextSpan, StructRole, TextPipelineConfig};
use crate::structure::table_extractor::Table;
use crate::text::HyphenationHandler;

use super::OutputConverter;

/// HTML output converter.
///
/// Converts ordered text spans to semantic HTML with proper structure and optional layout preservation.
pub struct HtmlOutputConverter {
    /// Line spacing threshold ratio for paragraph detection.
    paragraph_gap_ratio: f32,
    /// The language and direction marks runs carry, by the number their note
    /// holds. The note in the text is only that number: nothing a document
    /// states travels in the text.
    language_marks: std::sync::Mutex<Vec<(Option<String>, bool)>>,
}

/// The length of the inline closing tags (`</strong>`, `</em>`, `</a>`)
/// that end `content`.
/// Is `number` a section number (`1`, `2.1`, `A.3.`) set as its own run on
/// the line of the title `title`, in the title's size, and close before it?
///
/// A page number in a running head shares the title's line too, but far from
/// it; the number of a section stands about a space or two before its title.
fn numbers_the_title(number: &OrderedTextSpan, title: &OrderedTextSpan, same_weight: bool) -> bool {
    let text = number.span.text.trim().trim_end_matches('.');
    let mut parts = text.split('.');
    let first = parts.next().unwrap_or("");
    // Digits of any script, up to three to a part (`2.1`, `٢.١`, `२.१`).
    let digits = |p: &str| {
        !p.is_empty()
            && p.chars().count() <= 3
            && p.chars()
                .all(|c| crate::text::numerals::digit_value(c).is_some())
    };
    let first_ok = digits(first)
        || (first.chars().count() == 1
            && first.chars().all(char::is_uppercase)
            && text.contains('.'));
    let rest_ok = parts.all(digits);
    if !first_ok || !rest_ok || text.split('.').count() > 5 {
        return false;
    }
    let size = number.span.font_size.max(title.span.font_size).max(1.0);
    let gap = title.span.bbox.x - (number.span.bbox.x + number.span.bbox.width);
    same_weight
        && (number.span.font_size - title.span.font_size).abs() <= size * 0.08
        && super::line_separation_y(&number.span, &title.span) < size * 0.5
        && (-0.1 * size..=2.5 * size).contains(&gap)
}

fn trailing_inline_close_len(content: &str) -> usize {
    let mut rest = content;
    'peel: loop {
        for tag in ["</strong>", "</em>", "</a>", "</u>", "</s>", "</mark>"] {
            if let Some(stripped) = rest.strip_suffix(tag) {
                rest = stripped;
                continue 'peel;
            }
        }
        return content.len() - rest.len();
    }
}

/// One alphanumeric character plus terminal punctuation — `"a."`, `"b."`,
/// `"1."`, `"A)"`, or an abbreviated name like `"R."`.
///
/// Such a span is a figure panel label, a list marker or an abbreviation; it
/// is never a section heading, even when typeset larger or bolder than body
/// text. `is_ordered_list_marker` does not cover it: that requires a space
/// after the punctuation, and a standalone label span has nothing following.
fn is_lone_enumerator(trimmed: &str) -> bool {
    let unpunctuated = trimmed.trim_end_matches(['.', ')', ':', ']']);
    unpunctuated.len() < trimmed.len()
        && unpunctuated.chars().count() == 1
        && unpunctuated
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric)
}

/// Whether `line` ends a sentence: it closes on a terminal mark of any script
/// and that mark does not belong to a lone initial (`E.` in `Hankiewicz, E.`),
/// which only abbreviates a name and leaves the sentence running.
fn ends_a_sentence(line: &str) -> bool {
    let Some(last) = line.chars().last() else {
        return false;
    };
    let terminal = matches!(
        last,
        '.' | '!'
            | '?'
            | ':'
            | ';'
            | ')'
            | ']'
            | '"'
            | '\u{201D}'
            | '\u{3002}'
            | '\u{FF01}'
            | '\u{FF1F}'
            | '\u{FF1A}'
            | '\u{FF1B}'
            | '\u{FF0E}'
            | '\u{0964}'
            | '\u{0965}'
            | '\u{06D4}'
            | '\u{061F}'
            | '\u{0589}'
            | '\u{1362}'
    );
    if !terminal {
        return false;
    }
    if last != '.' {
        return true;
    }
    let token = line.split_whitespace().next_back().unwrap_or("");
    let mut letters = token.trim_end_matches('.').chars();
    !(matches!((letters.next(), letters.next()), (Some(c), None) if c.is_alphabetic()))
}

/// `html` as the text it shows, its tags removed.
fn without_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {},
        }
    }
    out
}

#[cfg(test)]
thread_local! {
    /// How many times this thread judged a run as a heading.
    pub(crate) static HEADINGS_JUDGED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `html` without its tags, the italic ones (`<em>`, `</em>`) left in place.
#[cfg(test)]
fn without_tags_but_italics(html: &str) -> String {
    StripsTags::new().of(html).to_string()
}

/// [`without_tags_but_italics`] of a growing string: the text stripped so far
/// is kept, and only what was appended since is read. The paragraph a page
/// builds grows line by line, and stripping it whole at every line made a
/// long paragraph cost O(lines × length). Reset wherever the string is cut.
struct StripsTags {
    done: usize,
    out: String,
    tag: String,
    in_tag: bool,
}

impl StripsTags {
    fn new() -> Self {
        Self {
            done: 0,
            out: String::new(),
            tag: String::new(),
            in_tag: false,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    #[cfg(test)]
    fn new_unchecked() -> Self {
        Self::new()
    }

    /// Strip `html` from where the last strip stopped.
    fn strip(&mut self, html: &str) {
        crate::work::add(crate::work::Work::ParagraphChars, html.len() - self.done);
        for c in html[self.done..].chars() {
            match c {
                '<' => {
                    self.in_tag = true;
                    self.tag.clear();
                    self.tag.push(c);
                },
                '>' if self.in_tag => {
                    self.in_tag = false;
                    self.tag.push(c);
                    if self.tag == "<em>" || self.tag == "</em>" {
                        self.out.push_str(&self.tag);
                    }
                },
                _ if self.in_tag => self.tag.push(c),
                _ => self.out.push(c),
            }
        }
        self.done = html.len();
    }

    /// `without_tags_but_italics(html)`, for `html` the string last given
    /// with text appended, or after a [`Self::reset`].
    fn of(&mut self, html: &str) -> &str {
        if html.len() < self.done || !html.is_char_boundary(self.done) {
            self.reset();
        }
        self.strip(html);
        // A reset missed where the string is cut shows here in the tests.
        #[cfg(test)]
        {
            let mut whole = Self::new_unchecked();
            whole.strip(html);
            assert_eq!(self.out, whole.out, "the kept strip of {html:?}");
        }
        &self.out
    }
}

/// The style a run is set in: weight, slant and fixed or proportional spacing.
/// Two font names for one style (a subset prefix, a second font object) are one
/// face. A name that spells the slant out (`…Ital`, `…Oblique`) counts when the
/// font's flags do not say it.
fn face_of(o: &OrderedTextSpan) -> (bool, bool, bool) {
    let name = o.span.font_name.to_ascii_lowercase();
    let slanted = o.span.is_italic || name.contains("ital") || name.contains("obli");
    (o.span.font_weight.is_bold(), slanted, o.span.is_monospace)
}

/// Whether the line before `spans[at]` is set wholly in one face and the line
/// `spans[at]` opens is set wholly in another: a heading and the text under it.
fn face_changes_between_whole_lines(spans: &[&OrderedTextSpan], at: usize) -> bool {
    let blank = |o: &OrderedTextSpan| o.span.text.trim().is_empty();
    let is_text = |o: &&OrderedTextSpan| !blank(o) && !super::span_is_bullet(&o.span);
    let same_line = |a: &OrderedTextSpan, b: &OrderedTextSpan| {
        super::line_separation_y(&a.span, &b.span) < a.span.font_size.max(b.span.font_size) * 0.5
    };
    let Some(prev) = spans[..at].iter().rev().find(|o| is_text(o)) else {
        return false;
    };
    let current = spans[at];
    let before_is_one_face = spans[..at]
        .iter()
        .rev()
        .filter(|o| !blank(o))
        .take_while(|o| same_line(o, prev))
        .filter(|o| is_text(o))
        .all(|o| face_of(o) == face_of(prev));
    let after_is_one_face = spans[at..]
        .iter()
        .filter(|o| !blank(o))
        .take_while(|o| same_line(o, current))
        .filter(|o| is_text(o))
        .all(|o| face_of(o) == face_of(current));
    before_is_one_face && after_is_one_face && face_of(prev) != face_of(current)
}

impl HtmlOutputConverter {
    /// Create a new HTML converter with default settings.
    pub fn new() -> Self {
        Self {
            paragraph_gap_ratio: 1.5,
            language_marks: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// `html` followed by the images no run was found to precede.
    fn with_unplaced_images(mut html: String, config: &TextPipelineConfig) -> String {
        let unplaced = super::unplaced_images(config);
        if unplaced.is_empty() {
            return html;
        }
        html.push_str("\n<div class=\"page-images\">\n");
        for image in unplaced {
            html.push_str(&image.rendered);
        }
        html.push_str("</div>\n");
        html
    }

    /// Check if a span should be rendered as bold.
    fn is_bold(&self, span: &OrderedTextSpan) -> bool {
        matches!(
            span.span.font_weight,
            FontWeight::Bold | FontWeight::Black | FontWeight::ExtraBold | FontWeight::SemiBold
        )
    }

    /// Whether every run on the baseline of `sorted[at]` is set in a
    /// monospace face: the line is code, not prose with a code word in it.
    fn line_is_all_monospace(sorted: &[&OrderedTextSpan], at: usize) -> bool {
        let this = &sorted[at].span;
        let em = this.font_size.max(1.0);
        let near = |o: &OrderedTextSpan| (o.span.bbox.y - this.bbox.y).abs() <= 0.5 * em;
        let ink = |o: &OrderedTextSpan| !o.span.text.trim().is_empty();
        let before = sorted[..at]
            .iter()
            .rev()
            .take_while(|o| near(o) || !ink(o))
            .filter(|o| ink(o));
        let after = sorted[at + 1..]
            .iter()
            .take_while(|o| near(o) || !ink(o))
            .filter(|o| ink(o));
        // A `Code` element (ISO 32000-1 §14.8.4.4) is code in whatever face.
        let code = |o: &OrderedTextSpan| o.span.is_monospace || o.preformatted;
        code(sorted[at]) && before.chain(after).all(|o| code(o))
    }

    /// Check if a span is italic.
    fn is_italic(&self, span: &OrderedTextSpan) -> bool {
        // A run of whitespace alone is not emphasised on its own.
        span.span.is_italic && span.span.text.chars().any(|c| !c.is_whitespace())
    }

    /// Detect paragraph breaks between spans based on vertical spacing.
    fn is_paragraph_break(
        &self,
        current: &OrderedTextSpan,
        previous: &OrderedTextSpan,
        rhythm: &super::PageRhythm,
    ) -> bool {
        if super::chrome_meets_content(&current.span, &previous.span) {
            return true;
        }
        // A tagged document's structure decides where it says anything
        // (§14.8.5.4.2).
        if let Some(decided) = super::tagged_paragraph_break(current, previous) {
            return decided;
        }
        let line_height = current.span.font_size.max(previous.span.font_size);
        let gap = super::line_separation_y(&previous.span, &current.span);
        gap > rhythm.gap_limit(line_height, self.paragraph_gap_ratio)
            || rhythm.indent_opens(&current.span, &previous.span)
            || rhythm.short_title_before_number(&current.span, &previous.span)
            || self.opens_with_its_own_marker(current, previous)
    }

    /// Whether `current` opens a paragraph by its own marker, whatever the gap
    /// above it: the part of [`Self::is_paragraph_break`] a caller that has
    /// judged the vertical gap itself still has to ask.
    fn opens_with_its_own_marker(
        &self,
        current: &OrderedTextSpan,
        previous: &OrderedTextSpan,
    ) -> bool {
        let gap = super::line_separation_y(&previous.span, &current.span);
        // An item that opens with its own marker (`a)`, `iv)`, `1.`) on a line
        // of its own begins a paragraph, as in markdown. A marker closed by a
        // full stop is also how a wrapped line opens on an initial
        // (`J. Smith`), so there the line before must have ended a sentence.
        let text = current.span.text.trim_start();
        gap >= current.span.font_size * 0.5
            && super::is_ordered_list_marker(text).is_some()
            && (!text
                .split_whitespace()
                .next()
                .is_some_and(|m| m.ends_with('.'))
                || ends_a_sentence(previous.span.text.trim_end()))
    }

    /// Detect if span should be a heading based on font size and content heuristics.
    ///
    /// A span is only promoted to a heading if it meets ALL of these criteria:
    /// - Font size is significantly larger than the base (median) font size
    /// - Text is short enough to be a heading (2-120 characters, ≤12 words)
    /// - Text does not look like non-heading content (addresses, currency, pure numbers, etc.)
    fn heading_level(&self, span: &OrderedTextSpan, base_font_size: f32) -> Option<u8> {
        // A tagged heading from the structure tree is authoritative — honor its
        // level directly rather than re-deriving one from font ratios (which
        // bucketed a true H1 into <h2>). Mirrors markdown.rs.
        if let Some(StructRole::Heading(level)) = span.struct_role {
            return Some(level.clamp(1, 6));
        }

        let size_ratio = span.span.font_size / base_font_size;
        // Bold, not a semibold cut: a heading set only a few percent over the
        // body stands out by weight, and a semibold part title a point over
        // a regulations volume's 8 pt body is a bold paragraph, its wrapped
        // last line torn off when the rest was made a heading.
        // The markdown converter's ladder, so the two formats agree on
        // heading levels for untagged documents. Asked first: most runs are
        // body text, and the tests of the text below only refuse.
        let level = super::heading_level_for_ratio(
            size_ratio,
            super::is_heading_weight(span.span.font_weight),
        )?;

        let text = span.span.text.trim();

        // Headings must be short but non-trivial: the same length rule as
        // Markdown's, counted in characters so every script is held to the
        // same bound.
        let large = span.span.font_size >= 1.4 * base_font_size;
        if !super::markdown::MarkdownOutputConverter::is_valid_heading_text(text)
            && !(large
                && super::markdown::MarkdownOutputConverter::is_valid_large_heading_text(text))
            && !Self::is_a_numbered_title(text)
        {
            return None;
        }
        // Reject content that looks like non-heading data
        if Self::looks_like_non_heading(text) {
            return None;
        }

        Some(level)
    }

    /// Is `text` a section number of one part and a full stop (`1.`, `12.`),
    /// then a title that is itself fit to be a heading (`1. Introduction`)?
    /// The value-shaped lines the shared check refuses for their leading digit
    /// (`4.2 days`, `3.6 MHz`) have no full stop after a single number, and
    /// their next word is a unit, not a capitalised title. A layout
    /// heuristic: the specification has no sections.
    fn is_a_numbered_title(text: &str) -> bool {
        super::markdown::MarkdownOutputConverter::is_a_numbered_title(text)
    }

    /// Strip a leading list marker (bullet glyph or ordered marker like `1.`,
    /// `a)`) from a list-item span so the marker isn't duplicated inside the
    /// `<li>` body (the `<ol>`/`<ul>` element supplies it).
    fn strip_list_marker(text: &str) -> String {
        let t = text.trim_start();
        // Only a numeric marker is the list's own number; a letter or roman
        // one is text the `<ol>` would not reproduce.
        if let Some(len) = super::numeric_marker_len(t) {
            return t[len..].to_string();
        }
        if super::starts_with_bullet(t) {
            let mut chars = t.chars();
            chars.next();
            return chars.as_str().trim_start().to_string();
        }
        text.to_string()
    }

    /// Check if text looks like non-heading content that should not be promoted
    /// to a heading tag regardless of font size.
    fn looks_like_non_heading(text: &str) -> bool {
        let trimmed = text.trim();

        // A lone enumerator is a label or list marker, never a heading.
        if is_lone_enumerator(trimmed) {
            return true;
        }

        // A run that reads as a piece of a sentence rather than a title: one
        // opening lowercase and closing on a full stop. Shared with the
        // markdown predicate so the two formats agree.
        if super::reads_as_a_sentence_fragment(trimmed) {
            return true;
        }

        // Currency amounts: $1,234.56 or 1,234.56$ or similar
        if trimmed.contains('$')
            || trimmed.contains('\u{20AC}') // euro
            || trimmed.contains('\u{00A3}')
        // pound
        {
            // If the text is mostly a currency value, reject it
            let non_currency: String = trimmed
                .chars()
                .filter(|c| {
                    !c.is_ascii_digit()
                        && *c != '.'
                        && *c != ','
                        && *c != '$'
                        && *c != ' '
                        && *c != '\u{20AC}'
                        && *c != '\u{00A3}'
                })
                .collect();
            if non_currency.len() <= 2 {
                return true;
            }
        }

        // Pure numbers or numbers with punctuation (e.g., "14", "3.5", "1,234")
        {
            let stripped: String = trimmed
                .chars()
                .filter(|c| !c.is_ascii_digit() && *c != '.' && *c != ',' && *c != ' ' && *c != '-')
                .collect();
            if stripped.is_empty() && !trimmed.is_empty() {
                return true;
            }
        }

        // Short "label + number" pattern common in forms (e.g. "Box 14",
        // "Ligne 23", "Feld 3", "Casilla 5"). Language-agnostic: two tokens
        // where the first is a short alphabetic word and the second is purely
        // numeric.
        {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() == 2
                && parts[0].chars().count() <= 10
                && parts[0].chars().all(|c| c.is_alphabetic())
                && parts[1]
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.' || c == '-')
            {
                return true;
            }
        }

        // Street-address pattern: starts with a number followed by multiple
        // alphabetic words (e.g. "123 Main Street", "10 Rue de Rivoli",
        // "45 Calle Mayor"). Language-agnostic — matches Western-style
        // addresses where the street number precedes the street name.
        if let Some(first_char) = trimmed.chars().next() {
            if first_char.is_ascii_digit() {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if (3..=8).contains(&parts.len()) && trimmed.chars().count() < 80 {
                    let first_is_number = parts[0].chars().all(|c| c.is_ascii_digit() || c == '-');
                    let alpha_word_count = parts
                        .iter()
                        .skip(1)
                        .filter(|w| w.chars().any(|c| c.is_alphabetic()))
                        .count();
                    if first_is_number && alpha_word_count >= 2 {
                        return true;
                    }
                }
            }
        }

        false
    }

    /// Escape HTML special characters to prevent XSS.
    fn escape_html(text: &str) -> String {
        // U+E000 and U+E001 delimit the language notes (see `with_language`);
        // the same characters in a document's text are written as character
        // references, which a note cannot be mistaken for.
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
            .replace(LANG_MARK_OPEN, "&#xE000;")
            .replace(LANG_MARK_CLOSE, "&#xE001;")
    }

    /// Escape a span's text for HTML without applying any emphasis tags.
    ///
    /// Runs the same `push_span_text` boundary split the extractor uses before
    /// escaping. Used where emphasis must not be wrapped — e.g. heading text,
    /// which would otherwise come out as `<h2><strong>…</strong></h2>`.
    fn escaped_span_text(&self, span: &OrderedTextSpan, text: &str) -> String {
        // A check box or radio button reads as one, in the state it is in.
        // Its field's accessible name labels it (§12.7.3.1, §14.9.3).
        let label = span
            .field_name
            .as_deref()
            .map(|n| format!(" aria-label=\"{}\"", Self::escape_html(n)))
            .unwrap_or_default();
        if let Some(on) = span.check_box {
            let checked = if on { " checked" } else { "" };
            return format!("<input type=\"checkbox\" disabled{checked}{label}>");
        }
        if span.field_name.is_some() {
            let text = Self::escape_html(text.trim());
            return format!("<output{label}>{text}</output>");
        }
        // Apply the same column-spanning-decimal / char_widths-boundary
        // split that the text extractor's `push_span_text` uses.  For
        // sailing-score PDFs (issue 487 nougat_018) the producer emits two
        // adjacent score cells as a single Tj like "1.10" with cw=[w].
        // Without this step, markdown / HTML keep them glued as `1.10`
        // instead of splitting into the two GT tokens `1` and `10`.
        let mut processed = String::new();
        let synthetic = crate::layout::TextSpan {
            text: text.to_string(),
            ..span.span.clone()
        };
        crate::document::PdfDocument::push_span_text(&mut processed, &synthetic);
        self.with_language(span, Self::escape_html(&processed))
    }

    /// Note the language and direction the structure tree gives a run, for
    /// [`hoist_language_marks`] to put on the run's block element. The note is
    /// a pair of private-use characters around a number that indexes
    /// `language_marks`; the tag itself is never put in the text, and one that
    /// is not a language tag is not noted at all.
    fn with_language(&self, span: &OrderedTextSpan, html: String) -> String {
        let lang = span
            .lang
            .as_deref()
            .filter(|l| crate::structure::is_valid_language_tag(l))
            .map(str::to_string);
        if (lang.is_none() && !span.rtl) || html.trim().is_empty() {
            return html;
        }
        let mark = (lang, span.rtl);
        let index = {
            let mut marks = self
                .language_marks
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match marks.iter().position(|m| *m == mark) {
                Some(i) => i,
                None => {
                    marks.push(mark);
                    marks.len() - 1
                },
            }
        };
        let lead = &html[..html.len() - html.trim_start().len()];
        format!("{lead}{LANG_MARK_OPEN}{index}{LANG_MARK_CLOSE}{}", html.trim_start())
    }

    /// Format a span as styled HTML.
    ///
    /// Applies bold (<strong>) and italic (<em>) tags as needed, and wraps the
    /// span in an `<a href>` when it falls within a /Link annotation.
    fn format_span_with_styles(&self, span: &OrderedTextSpan, text: &str) -> String {
        let mut result = self.escaped_span_text(span, text);

        // §14.8.2.4.3, Table 332: a small-caps font's run is FontVariant
        // SmallCaps; an all-caps font draws every letter as a capital, which
        // needs saying only where the codes have a lowercase letter. The text
        // is as the codes map it either way.
        if let Some(style) = caps_style(span.span.caps, text) {
            let inner = result.trim();
            if !inner.is_empty() {
                let lead = &result[..result.len() - result.trim_start().len()];
                let trail = &result[result.trim_end().len()..];
                result = format!("{lead}<span style=\"{style}\">{inner}</span>{trail}");
            }
        }

        // Apply italic tag if needed
        if self.is_italic(span) {
            result = format!("<em>{}</em>", result);
        }

        // Apply bold tag if needed
        if self.is_bold(span) {
            result = format!("<strong>{}</strong>", result);
        }

        // A text markup annotation over the run (§12.5.6.10): underline,
        // strikeout or highlight, the whitespace at the edges outside.
        if let Some(decoration) = span.decoration {
            let tag = match decoration {
                crate::pipeline::TextDecoration::Underline => "u",
                crate::pipeline::TextDecoration::StrikeOut => "s",
                crate::pipeline::TextDecoration::Highlight => "mark",
            };
            if !result.trim().is_empty() {
                let inner = result.trim();
                let lead = &result[..result.len() - result.trim_start().len()];
                let trail = &result[result.trim_end().len()..];
                result = format!("{lead}<{tag}>{inner}</{tag}>{trail}");
            }
        }

        // §14.8.5.4.3, Table 344: a declared overline (an underline or a line
        // through became the run's decoration above).
        if span.layout.decoration == crate::structure::layout_attributes::TextDecoration::Overline
            && !result.trim().is_empty()
        {
            let inner = result.trim();
            let lead = &result[..result.len() - result.trim_start().len()];
            let trail = &result[result.trim_end().len()..];
            result =
                format!("{lead}<span style=\"text-decoration: overline\">{inner}</span>{trail}");
        }

        self.wrap_link(span, result)
    }

    /// Wrap `html` in an anchor when the span carries a safe hyperlink target.
    /// Unsafe schemes (javascript:, data:, …) are dropped to prevent XSS;
    /// the anchor text is still emitted. `rel` hardens the external link.
    fn wrap_link(&self, span: &OrderedTextSpan, html: String) -> String {
        let Some(uri) = span.link_uri.as_deref() else {
            return html;
        };
        // HTML writes the page anchors, so it also follows a link to a
        // page of the same document.
        if !(super::is_safe_link_uri(uri) || super::is_page_anchor(uri)) {
            return html;
        }
        // The whitespace at the edges stays outside the anchor.
        let inner = html.trim();
        let lead = &html[..html.len() - html.trim_start().len()];
        let trail = &html[html.trim_end().len()..];
        format!(
            "{lead}<a href=\"{}\" rel=\"noopener noreferrer\">{inner}</a>{trail}",
            Self::escape_html(uri),
        )
    }

    /// Format a color as CSS hex notation.
    fn format_color(&self, span: &OrderedTextSpan) -> Option<String> {
        let color = &span.span.color;
        // The document's black carries no colour, so the page's default
        // applies — and CMYK black converts to the 000K process corner, not
        // to (0, 0, 0), so the test is `is_document_black`, not exact zero.
        if crate::color::is_document_black(color.r, color.g, color.b) {
            return None;
        }
        // Convert from 0.0-1.0 range to 0-255
        let r = (color.r * 255.0) as u8;
        let g = (color.g * 255.0) as u8;
        let b = (color.b * 255.0) as u8;
        Some(format!("#{:02x}{:02x}{:02x}", r, g, b))
    }
}

impl Default for HtmlOutputConverter {
    fn default() -> Self {
        Self::new()
    }
}

/// Consecutive anchors naming one target and separated only by whitespace
/// are one anchor.
///
/// A heading whose first line stayed a bold paragraph and whose wrapped
/// end became the heading: `<p><strong>2.3 Optimization … for</strong></p>`
/// then `<h4>decisions</h4>`. A paragraph that is one whole bold run,
/// followed by a heading of at most three words that opens lowercase and so
/// continues it, is that heading's first line. The markdown surface joins
/// the same pair.
fn join_bold_line_into_wrapped_heading(html: &str) -> String {
    let lines: Vec<&str> = html.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let bold = lines[i]
            .strip_prefix("<p><strong>")
            .and_then(|t| t.strip_suffix("</strong></p>"))
            .filter(|t| {
                !t.contains('<')
                    && crate::text::script_class::display_columns(t)
                        <= super::markdown::HEADING_WRAP_MAX_COLUMNS
            });
        let heading = lines.get(i + 1).and_then(|next| {
            let level = next
                .strip_prefix("<h")?
                .chars()
                .next()
                .filter(|c| ('1'..='6').contains(c))?;
            let close = format!("</h{level}>");
            let text = next.get(4..)?.strip_suffix(close.as_str())?;
            Some((level, text))
        });
        if let (Some(first), Some((level, text))) = (bold, heading) {
            let first = first.trim();
            // Lowercase continues a title; so does a capitals line under a
            // title in capitals (`PART 1—RULES OF PRACTICE IN` /
            // `PATENT CASES`).
            let caps =
                |t: &str| t.chars().any(char::is_uppercase) && !t.chars().any(char::is_lowercase);
            if !text.contains('<')
                && crate::text::script_class::display_columns(text)
                    <= super::markdown::HEADING_TAIL_MAX_COLUMNS
                && (text.trim_start().starts_with(char::is_lowercase) || caps(first) && caps(text))
                && !first.ends_with(['.', '?', '!', ':'])
            {
                out.push(format!("<h{level}>{first} {}</h{level}>", text.trim()));
                i += 2;
                continue;
            }
        }
        out.push(lines[i].to_string());
        i += 1;
    }
    out.join("\n")
}

/// The marker geometry of a list item (left edge, baseline, font size) and
/// whether its marker is a drawn bullet, written in front of its `<li>` so
/// the list can be nested when it is flushed ([`nest_list_items`]).
fn item_marker_tag(marker: (f32, f32, f32, bool, f32, bool)) -> String {
    format!(
        "\u{1}{},{},{},{},{},{}\u{2}",
        marker.0,
        marker.1,
        marker.2,
        u8::from(marker.3),
        marker.4,
        u8::from(marker.5)
    )
}

/// A flushed list's items (each `item_marker_tag` then `<li …>…</li>\n`) as
/// the element's body: an item whose marker is nested under its predecessor's
/// opens a nested `kind` list inside it, the way the markdown converter
/// indents it (depths from [`list_marker_depths`](super::list_marker_depths)).
/// A nested list whose first item's marker is a drawn bullet is a `<ul>`
/// whatever the outer list is: its items are not numbered.
/// A list whose markers all stand at one position is the items one after
/// another.
fn nest_list_items(kind: &str, body: &str) -> String {
    // Per item: its marker, whether the marker is a drawn bullet, whether it
    // is a number, and the item's html.
    let mut items: Vec<(super::ListMarker, bool, bool, &str)> = Vec::new();
    for piece in body.split('\u{1}').filter(|p| !p.is_empty()) {
        let Some((tag, html)) = piece.split_once('\u{2}') else {
            return body.replace(['\u{1}', '\u{2}'], "");
        };
        let mut nums = tag.split(',').map(|n| n.parse::<f32>());
        let (Some(Ok(x)), Some(Ok(y)), Some(Ok(size))) = (nums.next(), nums.next(), nums.next())
        else {
            return body.to_string();
        };
        let bullet = nums.next().is_some_and(|b| b == Ok(1.0));
        let bottom = nums.next().and_then(|n| n.ok()).unwrap_or(y);
        let ordered = nums.next().is_some_and(|b| b == Ok(1.0));
        let marker = super::ListMarker {
            x,
            y,
            size,
            bottom,
            width: 2,
        };
        items.push((marker, bullet, ordered, html));
    }
    let markers: Vec<super::ListMarker> = items.iter().map(|(m, ..)| *m).collect();
    let depths: Vec<usize> = super::list_marker_depths(&markers)
        .into_iter()
        .map(|(d, _)| d)
        .collect();
    let mut out = String::new();
    let mut depth = 0usize;
    // The element of each open nested list, innermost last.
    let mut nested: Vec<&str> = Vec::new();
    for (i, (_, bullet, ordered, html)) in items.iter().enumerate() {
        let want = depths[i];
        let html = html.trim_end_matches('\n');
        let Some(open) = html.strip_suffix("</li>") else {
            out.push_str(html);
            out.push('\n');
            continue;
        };
        if i > 0 && want > depth {
            // A nested list takes its kind from its own first item.
            let inner = if *bullet {
                "ul"
            } else if *ordered {
                "ol"
            } else {
                kind
            };
            out.push_str(&format!("\n<{inner}>\n"));
            nested.push(inner);
            depth += 1;
        } else if i > 0 {
            out.push_str("</li>\n");
            while depth > want {
                out.push_str(&format!("</{}>\n</li>\n", nested.pop().unwrap_or(kind)));
                depth -= 1;
            }
        }
        out.push_str(open);
    }
    out.push_str("</li>\n");
    while depth > 0 {
        out.push_str(&format!("</{}>\n</li>\n", nested.pop().unwrap_or(kind)));
        depth -= 1;
    }
    out
}

/// An item's opening tag, with the number it prints where that breaks the
/// list's count (HTML `<li value>`): an `<ol>` numbers its items in turn, and
/// a contents page that skips from `16.` to `17-19.` or prints `17.` after an
/// item that took no number would otherwise show a number the page does not.
fn li_open(value: Option<u32>) -> String {
    match value {
        Some(n) => format!("<li value=\"{n}\">"),
        None => "<li>".to_string(),
    }
}

/// Two runs on one line in different faces with a visible gap between
/// them: a title in bold and its author in light (`Becoming` + `Michelle
/// Obama`), set a narrow word space apart. The face change is the word
/// boundary the gap alone, under the kerning threshold, does not show; the
/// text assembler spaces them too.
fn face_change_gap(
    prev: &crate::layout::TextSpan,
    span: &crate::layout::TextSpan,
    em: f32,
) -> bool {
    let gap = span.bbox.x - (prev.bbox.x + prev.bbox.width);
    !super::same_face_of(prev, span)
        && (prev.rotation_degrees - span.rotation_degrees).abs() < 0.5
        && gap >= em * 0.1
        && gap <= em * 3.0
}

/// A link over text that wraps supplies one `/QuadPoints` quadrilateral per
/// line (§12.5.6.5), and each line is its own run, so the converter wrote one
/// `<a>` per run: `<a href=u>Lantern</a> <a href=u>Guild</a>`. The
/// Markdown converter joins such links per line; this joins them across the
/// whole output, so a link wrapping a line is one anchor holding both its
/// lines' words. The whitespace between the runs stays as the anchor
/// text's.
/// The spans with artifacts left out, when the caller asked for that
/// (`include_artifacts = false`, §14.8.2.2); `None` when every span stays.
fn without_artifacts(
    spans: &[OrderedTextSpan],
    config: &TextPipelineConfig,
) -> Option<Vec<OrderedTextSpan>> {
    if config.output.include_artifacts || spans.iter().all(|s| s.span.artifact_type.is_none()) {
        return None;
    }
    Some(
        spans
            .iter()
            .filter(|s| s.span.artifact_type.is_none())
            .cloned()
            .collect(),
    )
}

/// Join the decorations of neighbouring runs under one markup annotation, and
/// the emphasis of neighbouring italic runs under one `<em>`.
///
/// Each run is wrapped on its own, so a passage the annotation covers reads
/// `<mark>a</mark><mark>b</mark>` or `<mark>a</mark> <mark>b</mark>`, and an
/// italic line set in several runs `<em>Man</em><em>ager</em>`. The
/// page's own text is escaped, so a tag here is always one this writer made.
fn coalesce_adjacent_decorations(html: &str) -> String {
    let mut out = html.to_string();
    for tag in ["u", "s", "mark", "em", "q"] {
        out = out
            .replace(&format!("</{tag}><{tag}>"), "")
            .replace(&format!("</{tag}> <{tag}>"), " ");
    }
    out
}

fn coalesce_adjacent_anchors(html: &str) -> String {
    const OPEN: &str = "<a href=\"";
    const CLOSE: &str = "</a>";
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(i) = rest.find(OPEN) {
        // Everything up to and including this opening tag.
        let Some(tag_end) = rest[i..].find('>') else {
            break;
        };
        let open_tag = &rest[i..i + tag_end + 1];
        let Some(href_end) = open_tag[OPEN.len()..].find('"') else {
            break;
        };
        let href = &open_tag[OPEN.len()..OPEN.len() + href_end];
        out.push_str(&rest[..i + tag_end + 1]);
        rest = &rest[i + tag_end + 1..];
        // The anchor's body, then any run of `</a> <a href="same">` pairs.
        while let Some(close_at) = rest.find(CLOSE) {
            let after = &rest[close_at + CLOSE.len()..];
            let gap_len = after.len() - after.trim_start().len();
            let next = &after[gap_len..];
            if next.starts_with(OPEN) && next[OPEN.len()..].starts_with(href) && {
                let end = OPEN.len() + href.len();
                next[end..].starts_with('"') && next[end..].find('>').is_some()
            } {
                // Keep the body and the whitespace, drop the close/open pair.
                out.push_str(&rest[..close_at]);
                out.push_str(&after[..gap_len]);
                let next_tag_end = next.find('>').unwrap_or(0);
                rest = &next[next_tag_end + 1..];
                continue;
            }
            out.push_str(&rest[..close_at + CLOSE.len()]);
            rest = after;
            break;
        }
    }
    out.push_str(rest);
    out
}

impl OutputConverter for HtmlOutputConverter {
    fn convert(&self, spans: &[OrderedTextSpan], config: &TextPipelineConfig) -> Result<String> {
        let kept = without_artifacts(spans, config);
        let spans = kept.as_deref().unwrap_or(spans);
        // (The layout mode writes absolutely placed runs, not a flow.)
        let planned = if config.output.preserve_layout {
            None
        } else {
            super::plan_images(spans, config)
        };
        let config = planned.as_ref().unwrap_or(config);
        let html = if config.output.preserve_layout {
            self.convert_layout_mode(spans, config)?
        } else {
            self.convert_semantic_mode(spans, &[], config)?
        };
        let html = coalesce_adjacent_decorations(&coalesce_adjacent_anchors(&html));
        Ok(Self::with_unplaced_images(html, config))
    }

    fn convert_with_tables(
        &self,
        spans: &[OrderedTextSpan],
        tables: &[Table],
        config: &TextPipelineConfig,
    ) -> Result<String> {
        let kept = without_artifacts(spans, config);
        let spans = kept.as_deref().unwrap_or(spans);
        let tables = super::tables_without_heading_layouts(spans, tables);
        // (The layout mode writes absolutely placed runs, not a flow.)
        let planned = if config.output.preserve_layout {
            None
        } else {
            super::plan_images(spans, config)
        };
        let config = planned.as_ref().unwrap_or(config);
        let html = if config.output.preserve_layout {
            self.convert_layout_mode(spans, config)?
        } else {
            self.convert_semantic_mode(spans, &tables, config)?
        };
        let html = coalesce_adjacent_decorations(&coalesce_adjacent_anchors(&html));
        Ok(Self::with_unplaced_images(html, config))
    }

    fn name(&self) -> &'static str {
        "HtmlOutputConverter"
    }

    fn mime_type(&self) -> &'static str {
        "text/html"
    }
}

impl HtmlOutputConverter {
    /// Convert to HTML with layout preservation (CSS absolute positioning).
    ///
    /// Each span is placed in a div with inline CSS positioning to preserve
    /// the exact spatial layout from the PDF.
    fn convert_layout_mode(
        &self,
        spans: &[OrderedTextSpan],
        config: &TextPipelineConfig,
    ) -> Result<String> {
        if spans.is_empty() {
            return Ok(String::new());
        }

        // Sort by reading order
        let mut sorted: Vec<_> = spans.iter().collect();
        sorted.sort_by_key(|s| s.reading_order);

        let mut result = String::new();

        // Generate each span with absolute positioning
        for span in sorted {
            let text = self.format_span_with_styles(span, &span.span.text);
            let x = span.span.bbox.x;
            let y = span.span.bbox.y;
            let font_size = span.span.font_size;

            // Build style attribute
            let mut style =
                format!("position:absolute;left:{}pt;top:{}pt;font-size:{}pt;", x, y, font_size);

            // Add color if present
            if let Some(color) = self.format_color(span) {
                style.push_str(&format!("color:{};", color));
            }

            result.push_str(&format!("<div style=\"{}\">{}</div>\n", style, text));
        }

        // Apply hyphenation reconstruction if enabled
        if config.enable_hyphenation_reconstruction {
            let handler =
                HyphenationHandler::new().with_compounds(config.output.hyphenated_words.clone());
            result = handler.process_text(&result);
        }

        Ok(result)
    }

    /// Render the runs of [`super::split_container_segments`]: running text as
    /// usual, a block quotation in a `<blockquote>`, a caption in a
    /// `<div class="caption">` that is not a heading, a table of contents as a
    /// list of its entries.
    fn render_container_segments(
        &self,
        segments: Vec<super::ContainerSegment>,
        config: &TextPipelineConfig,
        page_heading_base: super::HeadingBase,
    ) -> Result<String> {
        use crate::structure::StructContainer;
        // A caption, a contents entry, reference matter (an index, a
        // bibliography entry) and a block quotation (a pull quote tagged
        // `BlockQuote`, ISO 32000-1:2008 §14.8.4.2, Table 333) are not section headings
        // whatever their type size; a heading the tree tags inside one is.
        let mut no_headings = config.clone();
        no_headings.output.detect_headings = false;

        let mut out = String::new();
        for segment in segments {
            let cfg = match segment.container {
                Some(
                    StructContainer::Caption
                    | StructContainer::Toc
                    | StructContainer::Reference
                    | StructContainer::BlockQuote,
                ) => &no_headings,
                _ => config,
            };
            let body = self.convert_semantic_mode_with(
                &segment.spans,
                &segment.tables,
                cfg,
                Some(page_heading_base),
            )?;
            if body.trim().is_empty() {
                continue;
            }
            match segment.container {
                None | Some(StructContainer::Reference) => out.push_str(&body),
                Some(StructContainer::BlockQuote) => {
                    out.push_str(&format!("<blockquote>\n{}</blockquote>\n", body));
                },
                Some(StructContainer::Caption) => {
                    out.push_str(&format!("<div class=\"caption\">\n{}</div>\n", body));
                },
                Some(StructContainer::Toc) => {
                    let entries = toc_html_items(&body);
                    out.push_str(&format!("<ul class=\"toc\">\n{}</ul>\n", entries));
                },
            }
        }
        Ok(out)
    }

    /// Convert to HTML with semantic markup (headings, paragraphs, etc.).
    ///
    /// Detects headings based on font size, creates paragraphs with proper
    /// markup, and applies style tags for bold and italic text.
    fn convert_semantic_mode(
        &self,
        spans: &[OrderedTextSpan],
        tables: &[Table],
        config: &TextPipelineConfig,
    ) -> Result<String> {
        self.convert_semantic_mode_with(spans, tables, config, None)
    }

    /// [`Self::convert_semantic_mode`] with the page's heading base given, for
    /// a run of a page converted on its own.
    fn convert_semantic_mode_with(
        &self,
        spans: &[OrderedTextSpan],
        tables: &[Table],
        config: &TextPipelineConfig,
        heading_override: Option<super::HeadingBase>,
    ) -> Result<String> {
        if spans.is_empty() && tables.is_empty() {
            return Ok(String::new());
        }

        // Block quotations, captions and tables of contents the structure tree
        // declares are rendered as blocks of their own.
        if let Some(segments) = super::split_container_segments(spans, tables) {
            // The page's own statistics, measured once over the whole page
            // rather than per run.
            let page_heading_base = {
                let mut all: Vec<&OrderedTextSpan> = spans.iter().collect();
                all.sort_by_key(|s| s.reading_order);
                super::heading_base(
                    &all,
                    config.output.detect_headings,
                    config.output.document_body_font_size,
                )
            };
            return self.render_container_segments(segments, config, page_heading_base);
        }

        // Sort by reading order
        let mut sorted: Vec<_> = spans.iter().collect();
        sorted.sort_by_key(|s| s.reading_order);
        super::place_captions_beside_their_tables(&mut sorted, tables);
        let sorted = sorted;
        // Which runs are contents entries, asked of an index of the page's
        // baselines built once.
        let contents = super::markdown::ContentsIndex::new(&sorted);
        // The page's lines as their runs set them, for a heading line's wrap.
        let heading_line_extents = super::markdown::MarkdownOutputConverter::line_extents(&sorted);
        // The runs refused as headings for being contents entries: each still
        // opens a block of its own, as the heading would have.
        let entries_refused: std::cell::RefCell<std::collections::HashSet<usize>> =
            Default::default();
        // Which table holds each span, asked of an index of the tables built
        // once for the page's spans.
        let ownership = super::TableOwnership::new(tables);
        let rhythm = super::PageRhythm::of(spans);

        // The hyphenated words the document draws with the hyphen mid-line:
        // a compound broken at its own hyphen keeps the mark where it wraps
        // (see `super::hyphenated_wrap_len`). The document's set covers every
        // page; without one, this page's own spans supply it.
        let attested: std::borrow::Cow<'_, std::collections::HashSet<String>> = match config
            .output
            .hyphenated_words
            .as_deref()
        {
            Some(words) => std::borrow::Cow::Borrowed(words),
            None => {
                let mut words = std::collections::HashSet::new();
                super::hyphenated_words_drawn_mid_line(sorted.iter().map(|s| &s.span), &mut words);
                std::borrow::Cow::Owned(words)
            },
        };

        // Calculate base font size for heading detection (shared with markdown).
        let heading_base = heading_override.unwrap_or_else(|| {
            super::heading_base(
                &sorted,
                config.output.detect_headings,
                config.output.document_body_font_size,
            )
        });
        let base_font_size = heading_base.size;

        // Track which tables have been rendered
        let mut tables_rendered = vec![false; tables.len()];
        // Spans a table claimed, kept so the ones it does not actually render
        // can be recovered below. Without this a claimed-but-unrendered span is
        // dropped outright, and unlike markdown this converter had no second
        // chance at it.
        let mut table_skipped_spans: Vec<Vec<&OrderedTextSpan>> = vec![Vec::new(); tables.len()];

        let mut result = String::new();
        let mut prev_span: Option<&OrderedTextSpan> = None;
        // The run before `prev_span`, for the label test (`are_labels_drawn_across`).
        let mut before_prev: Option<super::RunEnd> = None;
        // Whether the open list has taken a tagged label for the marker its
        // `<ol>` draws (see `list_numbers_its_items`).
        let mut list_took_a_label = false;
        // The block of code being read (lines drawn all in a monospace face),
        // where it starts on the page, the line pitch it is set at, and the
        // baseline and right edge of its last run.
        let mut code_lines: Vec<String> = Vec::new();
        let mut code_left = 0.0f32;
        let mut code_pitch: Option<f32> = None;
        let mut code_last: Option<(f32, f32)> = None;
        let mut in_paragraph = false;
        // The tagged alignment of the paragraph being built (§14.8.5.4.3), from
        // the run that opened it.
        let para_align: std::cell::Cell<ParagraphLayout> =
            std::cell::Cell::new(ParagraphLayout::default());
        // Each cell run's link target, for the table cells' anchors.
        let links = super::run_links(sorted.iter().copied());
        // A tagged table cell's alignment (§14.8.5.4.3: BlockAlign,
        // InlineAlign), by the marked-content id of the cell's text.
        let cell_aligns: CellAligns = sorted
            .iter()
            .filter_map(|s| {
                if s.layout.cell_align.is_none() && s.layout.cell_box.is_none() {
                    return None;
                }
                let (block, inline) = s.layout.cell_align.unwrap_or((
                    crate::structure::layout_attributes::BlockAlign::Before,
                    crate::structure::layout_attributes::InlineAlign::Start,
                ));
                Some((
                    (cell_scope(&s.span.mcid_scope), s.span.mcid?),
                    (block, inline, s.rtl, s.layout.cell_box),
                ))
            })
            .collect();
        let mut current_content = String::new();
        // `current_content` without its tags, kept as it grows.
        let mut content_untagged = StripsTags::new();

        // List state: the open list element ("ul"/"ol") and the in-progress
        // <li> body. Closes a paragraph/list cleanly whenever a non-list span,
        // heading, or table is reached.
        // The list element being built and the number its first item carries.
        // An `<ol>` counts from 1 unless `start` says otherwise, so a list the
        // page numbers from 4 — a section heading `4. Embedded Toric
        // Resolution` — would display the number 1 the page does not show.
        // The third part is the opening tag's further attributes: a
        // declared numbering's `type`, or no markers at all.
        let mut list_kind: Option<(&'static str, u32, &'static str)> = None;
        let mut current_li = String::new();
        // Where the current list item's marker begins: its wrapped lines
        // start there or right of it, under the item's text.
        let mut li_marker_x = f32::NEG_INFINITY;
        // Where a blank run that the next item's first inked run stands on
        // the line of began (left edge, baseline): the item starts there.
        let mut blank_item_start: Option<(f32, f32)> = None;
        let mut li_marker_y = f32::NEG_INFINITY;
        let mut li_marker_size = 0.0f32;
        let mut li_marker_bullet = false;
        // The lowest baseline of the current item's own lines, and whether its
        // marker is a number: what the list is nested by.
        let mut li_marker_bottom = f32::NEG_INFINITY;
        let mut li_marker_ordered = false;
        // Where the current item's text begins, right of its marker.
        let mut li_text_x = f32::NEG_INFINITY;
        // How many lines the current item has.
        let mut li_lines = 0usize;
        // The current item's line pitch and wrap column, once it has wrapped.
        let mut li_pitch: Option<f32> = None;
        let mut li_wrap_x: Option<f32> = None;
        // The number an ordered item prints where it breaks the list's
        // sequence (a contents page's `17.` after `16.` items it skipped),
        // and the number the next item would take by counting.
        let mut li_value: Option<u32> = None;
        // The block of the last run with text, for an item's opening run.
        let mut text_seen_in_block: Option<u32> = None;
        let mut next_number: u32 = 1;
        // Left and right edges of the runs set so far, newest last: the
        // measure a wrapped line fills.
        let mut seen_edges: Vec<(f32, f32, f32)> = Vec::new();
        let mut prev_was_list = false;
        let mut prev_block_id: Option<u32> = None;
        // A heading run can span several glyph-split spans (e.g. "T" + "ea");
        // accumulate them into one <hN> element rather than emitting one per
        // span. (level, accumulated inner HTML)
        // (level, text, tagged): `tagged` when the structure tree named it.
        let mut current_heading: Option<(u8, String, bool)> = None;
        // Where the open heading's first line starts.
        let mut heading_start_x: Option<f32> = None;
        // The open heading's first line's horizontal centre.
        let mut heading_centre_x: Option<f32> = None;
        // Whether the open heading is set in bold.
        let mut heading_bold = false;
        // The section number the open heading begins with, when that number
        // was a run of its own taken in for the title after it.
        let mut heading_number: Option<String> = None;
        // Whether the open heading went on onto its next line by a title's
        // wrap: then its text is held to a wrapped title's length.
        let heading_wrapped = std::cell::Cell::new(false);
        // A heading demoted to a paragraph keeps the bold it was set in.
        let flush_heading = |result: &mut String,
                             h: &mut Option<(u8, String, bool)>,
                             bold: bool,
                             number: &mut Option<String>| {
            let number = number.take();
            let wrapped = heading_wrapped.replace(false);
            if let Some((lvl, buf, tagged)) = h.take() {
                if !buf.trim().is_empty() {
                    // A heading found by its size whose text reads as body copy
                    // is a paragraph — the check markdown's
                    // `demote_body_like_headings` makes on untagged documents,
                    // so the two surfaces agree. A tagged heading is the
                    // document's own (§14.8.4) and stays one, as in markdown.
                    // The buffer is escaped and holds the links' markup; the check
                    // reads the text.
                    let plain = without_tags(buf.trim())
                        .replace("&lt;", "<")
                        .replace("&gt;", ">")
                        .replace("&quot;", "\"")
                        .replace("&#39;", "'")
                        .replace("&amp;", "&");
                    // A number set as its own run before the title is the
                    // section's; the title after it is what reads as a
                    // heading or not.
                    let title = number
                        .as_deref()
                        .and_then(|n| plain.strip_prefix(n))
                        .map_or(plain.as_str(), str::trim_start);
                    if tagged
                        || super::markdown::MarkdownOutputConverter::is_valid_heading_text(title)
                        || lvl <= 2
                            && super::markdown::MarkdownOutputConverter::is_valid_large_heading_text(
                                title,
                            )
                        || Self::is_a_numbered_title(title)
                        || lvl <= 2
                            && wrapped
                            && super::markdown::MarkdownOutputConverter::is_valid_wrapped_title_text(
                                title,
                            )
                    {
                        result.push_str(&format!("<h{}>{}</h{}>\n", lvl, buf.trim(), lvl));
                    } else if bold {
                        result.push_str(&format!("<p><strong>{}</strong></p>\n", buf.trim()));
                    } else {
                        result.push_str(&format!("<p>{}</p>\n", buf.trim()));
                    }
                }
            }
        };
        // The `<li>` elements decided so far. The opening `<ol>`/`<ul>` is NOT
        // written to `result` when the list starts, because a list is only an
        // element once it has an item: `J. Appl. Cryst.` opens with a span
        // reading `J. `, which `is_ordered_list_marker` accepts and
        // `strip_list_marker` reduces to nothing, and the surface emitted
        // `<ol></ol>` and dropped the `J.` outright — 3,122 such elements over
        // 304 of 3,243 corpus documents, and the same count in v0.3.78.
        // §9.4.3 makes a shown glyph a glyph the surface must carry.
        let mut list_body = String::new();
        // Marker spans consumed while no item exists yet. If the list turns out
        // to hold nothing, this is the text the page drew and it returns to the
        // flow rather than being discarded.
        let mut list_orphans = String::new();
        let flush_list = |result: &mut String,
                          kind: &mut Option<(&'static str, u32, &'static str)>,
                          li: &mut String,
                          value: &mut Option<u32>,
                          body: &mut String,
                          orphans: &mut String,
                          content: &mut String,
                          in_p: &mut bool,
                          li_marker: (f32, f32, f32, bool, f32, bool)| {
            if let Some((k, start, attrs)) = *kind {
                if !li.trim().is_empty() {
                    body.push_str(&format!(
                        "{}{}{}</li>\n",
                        item_marker_tag(li_marker),
                        li_open(value.take()),
                        li.trim()
                    ));
                }
                li.clear();
                if !body.is_empty() {
                    if k == "ol" && start != 1 {
                        result.push_str(&format!("<ol{attrs} start=\"{start}\">\n"));
                    } else {
                        result.push_str(&format!("<{k}{attrs}>\n"));
                    }
                    result.push_str(&nest_list_items(k, body));
                    result.push_str(&format!("</{}>\n", k));
                }
                // Marker text no item took is ordinary content and joins
                // the paragraph being built: whether no item was ever
                // made, or the list's last marker (`17.`) labelled
                // nothing before a paragraph began. Dropped, the
                // paragraph read `Countess Rostova …` without its number.
                if !orphans.trim().is_empty() {
                    if !content.is_empty() && !content.ends_with(' ') {
                        content.push(' ');
                    }
                    content.push_str(orphans.trim_end());
                    // The marker's string carried the space the page
                    // draws after it (`1. `); the span that follows abuts
                    // that space, so no gap will ask for it again.
                    if orphans.ends_with(char::is_whitespace) {
                        content.push(' ');
                    }
                    // The deposit is only emitted by a paragraph, and the
                    // list's own opening closed the one that was running.
                    // Without this a document ENDING on an orphan marker
                    // loses it a second way.
                    *in_p = true;
                }
                body.clear();
                orphans.clear();
                *kind = None;
            }
        };
        let close_paragraph = |result: &mut String,
                               content: &mut String,
                               untagged: &mut StripsTags,
                               in_p: &mut bool| {
            // A paragraph with no text — a run of one space between two
            // headings — is not an element.
            if *in_p {
                if !content.trim().is_empty() {
                    result.push_str(&format!(
                        "<p{}>{}</p>\n",
                        paragraph_style(para_align.get()),
                        content.trim()
                    ));
                }
                content.clear();
                untagged.reset();
            }
            *in_p = false;
        };

        let headings_as_body = super::headings_set_as_body_text(&sorted);
        // The page's images, planned for this conversion: each carries the
        // run it is written before (or none).
        let page_images: &[crate::pipeline::PageImage] = config
            .output
            .page_images
            .as_deref()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut image_done = vec![false; page_images.len()];
        // The headings the document's outline names on this page, per span:
        // not inside a table, and not on a tagged page.
        let outline_titles = config.output.outline_headings.as_deref().map(Vec::as_slice);
        let outline_levels = if config.output.detect_headings && outline_titles.is_some() {
            let in_table: Vec<bool> = sorted
                .iter()
                .map(|s| !tables.is_empty() && ownership.owner(s).is_some())
                .collect();
            super::outline_heading_levels(
                &sorted,
                outline_titles,
                config.output.page_extent,
                &in_table,
            )
        } else {
            vec![None; sorted.len()]
        };
        // Single-letter Roman numerals count as section numbers only beside
        // their neighbours on the page; the runs the layout rules made headings.
        let romans = super::markdown::MarkdownOutputConverter::roman_numerals_on_page(&sorted);
        let layout_confirmed: std::cell::RefCell<std::collections::HashSet<usize>> =
            std::cell::RefCell::new(std::collections::HashSet::new());
        // A footnote marker with its definition at the page foot is a link to
        // it (both halves found, as in markdown); a raised or lowered run is a
        // superscript or a subscript.
        let footnote_plan = super::markdown::detect_footnotes(&sorted, heading_base.page_size);
        let scripts = super::script_levels(&sorted);
        // A script attaches to its host with no space, as in the text.
        let attached = super::attached_scripts(&sorted);
        // An id names one element: the first marker of a note takes it, and
        // every marker links to the note.
        let referenced: std::cell::RefCell<std::collections::HashSet<String>> =
            std::cell::RefCell::new(std::collections::HashSet::new());
        // A tagged quotation whose text begins or ends with a quotation mark
        // has its marks drawn: `<q>` would show them twice.
        let painted_quotes: std::collections::HashSet<u32> = {
            let mut first: std::collections::HashMap<u32, &str> = Default::default();
            let mut last: std::collections::HashMap<u32, &str> = Default::default();
            for s in sorted.iter().filter(|s| !s.span.text.trim().is_empty()) {
                if let Some(q) = s.layout.quote {
                    first.entry(q).or_insert(s.span.text.trim());
                    last.insert(q, s.span.text.trim());
                }
            }
            let mark = |c: Option<char>| {
                c.is_some_and(|c| {
                    matches!(
                        c,
                        '"' | '\''
                            | '\u{AB}'
                            | '\u{BB}'
                            | '\u{300C}'
                            | '\u{300D}'
                            | '\u{300E}'
                            | '\u{300F}'
                    ) || matches!(c, '\u{2018}'..='\u{201F}' | '\u{2039}' | '\u{203A}')
                })
            };
            first
                .iter()
                .filter(|(q, t)| {
                    mark(t.chars().next()) || last.get(q).is_some_and(|l| mark(l.chars().last()))
                })
                .map(|(q, _)| *q)
                .collect()
        };
        let style_run = |idx: usize, span: &OrderedTextSpan, text: &str| -> String {
            let formatted = self.format_span_with_styles(span, text);
            let inner = formatted.trim();
            if inner.is_empty() {
                return formatted;
            }
            let lead = &formatted[..formatted.len() - formatted.trim_start().len()];
            let trail = &formatted[formatted.trim_end().len()..];
            if let Some(label) = footnote_plan.inline_markers.get(&idx) {
                let name = label.trim_start_matches("[^").trim_end_matches(']');
                let name = Self::escape_html(name);
                let id = if referenced.borrow_mut().insert(name.clone()) {
                    format!(" id=\"fnref-{name}\"")
                } else {
                    String::new()
                };
                return format!(
                    "{lead}<sup{id}><a href=\"#fn-{name}\">{}</a></sup>{trail}",
                    plain_script_chars(inner)
                );
            }
            // A `Code` element amid prose is inline code.
            if span.preformatted {
                return format!("{lead}<code>{inner}</code>{trail}");
            }
            // An inline quotation (Table 338: Quote), unless the page draws
            // its quotation marks; the runs of one quotation join below.
            if span
                .layout
                .quote
                .is_some_and(|q| !painted_quotes.contains(&q))
            {
                return format!("{lead}<q>{inner}</q>{trail}");
            }
            // The markup lowers or raises the run: a digit the text already
            // writes as a subscript or superscript character goes in as the
            // plain digit, or it is lowered twice (`C<sub>₁</sub>`).
            match scripts.get(idx).copied().unwrap_or(0) {
                1 => format!("{lead}<sup>{}</sup>{trail}", plain_script_chars(inner)),
                -1 => format!("{lead}<sub>{}</sub>{trail}", plain_script_chars(inner)),
                _ => formatted,
            }
        };
        // The page's paragraph styles: a regular-weight run in one, a fifth to
        // two fifths over the base, is body text, as in markdown.
        let paragraph_styles = super::paragraph_styles(&sorted);
        let judge_heading = |s: &OrderedTextSpan, idx: usize| {
            // Page chrome (an artifact, §14.8.2.2) is never a heading.
            if s.span.artifact_type.is_some() {
                return None;
            }
            // The document's outline names the run a heading (§12.3.3); a
            // tagged document's structure tree is authoritative, though.
            if s.struct_role.is_none() {
                if let Some(level) = outline_levels.get(idx).copied().flatten() {
                    return Some(level);
                }
            }
            // A run that a bullet opening its line opens, set in the run
            // itself or as a glyph of its own just before it on the line, is
            // a list item's text, however large it is set: a slide's short
            // item beside a document of smaller body type was made a heading,
            // and its bullet was left in a paragraph of its own. A bullet
            // drawn after other text on its line is a separator, not a
            // marker. The structure tree, where there is one, decides.
            // A list's marker alone, a bullet or a dash that opens its line
            // and marks what follows on it, names no section either.
            if s.struct_role.is_none()
                && ((super::span_starts_with_bullet(&s.span) && opens_its_line(&sorted, idx))
                    || follows_its_bullet(&sorted, idx)
                    || is_a_marker_opening_a_line(&sorted, idx))
            {
                return None;
            }
            // A tagged heading the page sets as body text (see
            // `headings_set_as_body_text`) is body text, not promoted.
            if headings_as_body[idx] {
                return None;
            }
            self.heading_level(s, heading_base.page_size)
                .or_else(|| {
                    self.heading_level(s, base_font_size)
                        .filter(|_| heading_base.admits(s))
                })
                // The structure tree's heading is a heading, as in markdown.
                .filter(|&level| {
                    matches!(s.struct_role, Some(StructRole::Heading(_)))
                        || level < 3
                        || !super::in_paragraph_style(&paragraph_styles, &sorted, idx)
                })
                // A pull quote set large is no section title, nor a byline
                // under its headline.
                // The structure tree's heading is a heading, as in markdown.
                .filter(|&level| {
                    matches!(s.struct_role, Some(StructRole::Heading(_)))
                        || !super::markdown::MarkdownOutputConverter::is_pull_quote(&sorted, idx)
                            && !super::markdown::MarkdownOutputConverter::stands_under_a_headline(
                                &sorted, idx, level,
                            )
                })
                // A dotted section number leading a line that stands alone
                // is a heading at the body's size too, as in markdown.
                .or_else(|| {
                    let level = super::markdown::MarkdownOutputConverter::numbered_heading_level(
                        &s.span.text,
                    )?;
                    (super::markdown::MarkdownOutputConverter::is_valid_heading_text(
                        s.span.text.trim(),
                    ) && !super::markdown::MarkdownOutputConverter::sentence_runs_on(&sorted, idx)
                        && !super::markdown::MarkdownOutputConverter::baseline_runs_on_in_marks(
                            &sorted, idx,
                        )
                        && !super::markdown::MarkdownOutputConverter::page_number_follows(
                            &sorted, idx,
                        ))
                    .then_some(level)
                })
                // A one-level section title set at the body's size, as in
                // markdown.
                // The layout rules decide only for untagged runs: the structure
                // tree is authoritative.
                .or_else(|| {
                    if s.struct_role.is_some() {
                        return None;
                    }
                    let level = super::markdown::MarkdownOutputConverter::same_size_section_level(
                        &sorted, idx, &romans,
                    )
                    .map(|(level, _)| level)
                    .or_else(|| {
                        super::markdown::MarkdownOutputConverter::lone_large_glyph_level(
                            &sorted,
                            idx,
                            base_font_size,
                        )
                    })
                    .or_else(|| {
                        super::markdown::MarkdownOutputConverter::lone_line_over_body_level(
                            &sorted,
                            idx,
                            base_font_size,
                            &paragraph_styles,
                        )
                    })?;
                    // A contents entry is no section title: asked once a level
                    // is found, before the title is confirmed.
                    if contents.line_holds(idx) {
                        return None;
                    }
                    layout_confirmed.borrow_mut().insert(idx);
                    Some(level)
                })
                // A contents entry, however it is set (a part's line set
                // large, its number in a run of its own), points at its
                // section; it is not the title. The structure tree's heading
                // stays a heading.
                .filter(|_| {
                    let keep = matches!(s.struct_role, Some(StructRole::Heading(_)))
                        || !contents.line_holds(idx);
                    if !keep {
                        entries_refused.borrow_mut().insert(idx);
                    }
                    keep
                })
        };
        // Judged once a run: each is asked after by itself, by the runs beside
        // it and by the lines around it, and nothing the answer reads changes.
        let judged: Vec<std::cell::Cell<Option<Option<u8>>>> =
            vec![std::cell::Cell::new(None); sorted.len()];
        let own_heading = |s: &OrderedTextSpan, idx: usize| -> Option<u8> {
            let Some(slot) = judged.get(idx) else {
                return judge_heading(s, idx);
            };
            if let Some(level) = slot.get() {
                return level;
            }
            #[cfg(test)]
            HEADINGS_JUDGED.with(|n| n.set(n.get() + 1));
            let level = judge_heading(s, idx);
            slot.set(Some(level));
            level
        };
        // A run that is a piece of a word (a title's initial set as a run
        // of its own) has its word's level: judged alone, `T` is no
        // heading text and the rest of the word, `he`, is.
        let heading_of = |s: &OrderedTextSpan, idx: usize| {
            own_heading(s, idx).or_else(|| {
                let next = sorted
                    .get(idx + 1)
                    .filter(|n| super::runs_form_one_word(&s.span, &n.span))
                    .and_then(|n| own_heading(n, idx + 1));
                next.or_else(|| {
                    idx.checked_sub(1)
                        .and_then(|p| sorted.get(p).map(|o| (p, o)))
                        .filter(|(_, o)| super::runs_form_one_word(&o.span, &s.span))
                        .and_then(|(p, o)| own_heading(o, p))
                })
            })
        };
        for (span_idx, span) in sorted.iter().enumerate() {
            let span = *span;
            let text_raw = span.span.text.as_str();

            // A blank run lying within the run of ink before it parts nothing.
            if prev_span.is_some_and(|p| {
                super::blank_run_lies_under(
                    &p.span,
                    &span.span,
                    sorted.get(span_idx + 1).map(|n| &n.span),
                )
            }) && page_images
                .iter()
                .all(|im| im.anchor != Some(span.reading_order))
            {
                continue;
            }

            // The page's images set at this place in the reading order: what
            // is open is closed, and each image is a block of its own.
            if !page_images.is_empty() {
                let mut closed = false;
                for (k, image) in page_images.iter().enumerate() {
                    if image_done[k] || image.anchor != Some(span.reading_order) {
                        continue;
                    }
                    image_done[k] = true;
                    if !closed {
                        if !code_lines.is_empty() {
                            result.push_str(&format!(
                                "<pre><code>{}</code></pre>\n",
                                code_lines.join("\n")
                            ));
                            code_lines.clear();
                            code_pitch = None;
                            code_last = None;
                        }
                        flush_heading(
                            &mut result,
                            &mut current_heading,
                            heading_bold,
                            &mut heading_number,
                        );
                        flush_list(
                            &mut result,
                            &mut list_kind,
                            &mut current_li,
                            &mut li_value,
                            &mut list_body,
                            &mut list_orphans,
                            &mut current_content,
                            &mut in_paragraph,
                            (
                                li_marker_x,
                                li_marker_y,
                                li_marker_size,
                                li_marker_bullet,
                                li_marker_bottom,
                                li_marker_ordered,
                            ),
                        );
                        prev_was_list = false;
                        close_paragraph(
                            &mut result,
                            &mut current_content,
                            &mut content_untagged,
                            &mut in_paragraph,
                        );
                        before_prev = None;
                        prev_span = None;
                        closed = true;
                    }
                    result.push_str(&format!("<p>{}</p>\n", image.rendered.trim()));
                }
            }

            // A confirmed footnote's definition is written once, after the
            // page, not where the page foot reads.
            if footnote_plan.definition_spans.contains(&span_idx) {
                continue;
            }

            // A line drawn all in a monospace face is a line of code, and a
            // block of such lines is `<pre><code>` (HTML 5 §4.5.1); a
            // monospace word inside a line of prose is not.
            let in_table = !tables.is_empty() && ownership.owner(span).is_some();
            let is_code = !in_table
                && !text_raw.trim().is_empty()
                && span.struct_role.is_none_or(|r| !matches!(r, StructRole::Heading(_)))
                // A title set large in a monospace face is still a title, as
                // in markdown, where a heading wins over a fence.
                && heading_of(span, span_idx).is_none()
                && Self::line_is_all_monospace(&sorted, span_idx);
            if is_code {
                if code_lines.is_empty() {
                    flush_heading(
                        &mut result,
                        &mut current_heading,
                        heading_bold,
                        &mut heading_number,
                    );
                    flush_list(
                        &mut result,
                        &mut list_kind,
                        &mut current_li,
                        &mut li_value,
                        &mut list_body,
                        &mut list_orphans,
                        &mut current_content,
                        &mut in_paragraph,
                        (
                            li_marker_x,
                            li_marker_y,
                            li_marker_size,
                            li_marker_bullet,
                            li_marker_bottom,
                            li_marker_ordered,
                        ),
                    );
                    prev_was_list = false;
                    close_paragraph(
                        &mut result,
                        &mut current_content,
                        &mut content_untagged,
                        &mut in_paragraph,
                    );
                }
                let chars = text_raw.chars().count().max(1) as f32;
                let cw = (span.span.bbox.width / chars).max(0.1);
                let em = span.span.font_size.max(1.0);
                let new_line =
                    code_last.is_none_or(|(y, _)| (y - span.span.bbox.y).abs() > 0.5 * em);
                if new_line {
                    if code_lines.is_empty() {
                        code_left = span.span.bbox.x;
                    } else if let Some((y, _)) = code_last {
                        // A gap of whole line pitches is that many blank lines.
                        let drop = y - span.span.bbox.y;
                        if drop > 0.0 {
                            code_pitch = Some(code_pitch.map_or(drop, |p| p.min(drop)));
                        }
                        let pitch = code_pitch.unwrap_or(drop);
                        if pitch > 0.0 && drop >= 1.7 * pitch {
                            let blanks = ((drop / pitch).round() - 1.0).clamp(0.0, 4.0) as usize;
                            code_lines.extend(std::iter::repeat_n(String::new(), blanks));
                        }
                    }
                    let indent = ((span.span.bbox.x - code_left) / cw)
                        .round()
                        .clamp(0.0, 80.0);
                    code_lines.push(format!(
                        "{}{}",
                        " ".repeat(indent as usize),
                        Self::escape_html(text_raw.trim_start())
                    ));
                } else if let (Some(line), Some((_, right))) = (code_lines.last_mut(), code_last) {
                    // Whole characters of gap; a visible gap narrower than one
                    // is still a space between two words, and so is a run set
                    // back over the one before it (a tick drawn over an axis
                    // title, a row drawn right to left), as Markdown reads it.
                    let columns = (span.span.bbox.x - right) / cw;
                    let gap = if columns > 0.3 {
                        columns.round().clamp(1.0, 80.0) as usize
                    } else if columns < -0.3
                        || prev_span
                            .is_some_and(|p| super::ordered_spans_have_gap(before_prev, p, span))
                    {
                        1
                    } else {
                        0
                    };
                    line.push_str(&" ".repeat(gap));
                    line.push_str(&Self::escape_html(text_raw));
                }
                code_last = Some((span.span.bbox.y, span.span.bbox.x + span.span.bbox.width));
                before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                prev_span = Some(span);
                prev_block_id = span.block_id;
                continue;
            }
            if !code_lines.is_empty() {
                result.push_str(&format!("<pre><code>{}</code></pre>\n", code_lines.join("\n")));
                code_lines.clear();
                code_pitch = None;
                code_last = None;
            }

            // Check if span is in a table region
            if !tables.is_empty() {
                if let Some(table_idx) = ownership.owner(span) {
                    if !tables_rendered[table_idx] {
                        flush_heading(
                            &mut result,
                            &mut current_heading,
                            heading_bold,
                            &mut heading_number,
                        );
                        flush_list(
                            &mut result,
                            &mut list_kind,
                            &mut current_li,
                            &mut li_value,
                            &mut list_body,
                            &mut list_orphans,
                            &mut current_content,
                            &mut in_paragraph,
                            (
                                li_marker_x,
                                li_marker_y,
                                li_marker_size,
                                li_marker_bullet,
                                li_marker_bottom,
                                li_marker_ordered,
                            ),
                        );
                        prev_was_list = false;
                        close_paragraph(
                            &mut result,
                            &mut current_content,
                            &mut content_untagged,
                            &mut in_paragraph,
                        );

                        // Render the table
                        result.push_str(&Self::render_table_html_aligned(
                            &tables[table_idx],
                            &cell_aligns,
                            &links,
                        ));
                        tables_rendered[table_idx] = true;
                        before_prev = None;
                        prev_span = None;
                    }
                    table_skipped_spans[table_idx].push(span);
                    continue;
                }
            }

            // Heading (tagged role or font heuristic) takes priority over lists
            // and paragraphs.
            // With detection off, only a heading the structure tree itself tags
            // (ISO 32000-1 §14.8.4.3) is one: the switch is for the font-size
            // heuristic.
            let tagged_heading = matches!(span.struct_role, Some(StructRole::Heading(_)));
            if config.output.detect_headings || tagged_heading {
                // A section number set as its own run (`2.1` + `Variational
                // form`) fails the heading test alone; it opens the heading
                // its title begins.
                let numbered = || {
                    if !config.output.detect_headings {
                        return None;
                    }
                    let next = sorted.get(span_idx + 1)?;
                    numbers_the_title(span, next, self.is_bold(span) == self.is_bold(next))
                        .then(|| heading_of(next, span_idx + 1))
                        .flatten()
                };
                let own_level = if config.output.detect_headings {
                    heading_of(span, span_idx)
                } else {
                    own_heading(span, span_idx)
                };
                if let Some(level) = own_level.or_else(numbered) {
                    flush_list(
                        &mut result,
                        &mut list_kind,
                        &mut current_li,
                        &mut li_value,
                        &mut list_body,
                        &mut list_orphans,
                        &mut current_content,
                        &mut in_paragraph,
                        (
                            li_marker_x,
                            li_marker_y,
                            li_marker_size,
                            li_marker_bullet,
                            li_marker_bottom,
                            li_marker_ordered,
                        ),
                    );
                    prev_was_list = false;
                    close_paragraph(
                        &mut result,
                        &mut current_content,
                        &mut content_untagged,
                        &mut in_paragraph,
                    );

                    // Heading text is emitted without emphasis wrapping — a bold
                    // heading must be <h2>…</h2>, not <h2><strong>…</strong></h2>.
                    // Keep the span's own whitespace. A producer that sets each
                    // word as its own span routinely puts the separator inside
                    // the span ("To ", "get this ", "file "), leaving gaps of a
                    // few hundredths of a point between them — far under the
                    // 0.15 em bar `has_horizontal_gap` applies. Trimming here
                    // destroyed the one unambiguous separator the file gives us
                    // and then asked geometry to reinvent it, which produced
                    // "Toget thisfileintothe communityof peers". The paragraph
                    // branch below already gets this right. `flush_heading`
                    // trims the accumulated buffer, so no stray whitespace
                    // reaches the emitted <hN>.
                    let text = self.wrap_link(span, self.escaped_span_text(span, &span.span.text));
                    // A new structure element is a new heading, even at the
                    // same level: two tagged <H2>s are two headings.
                    // On one line it is still one heading, as markdown
                    // writes it: `Form` and `1040` are two elements side by
                    // side in a filing's title.
                    // The structure's split is a tagged heading's: runs the
                    // layout made a heading out of other elements (a display
                    // title tagged a paragraph a line) join as on an
                    // untagged page.
                    let tagged_heading =
                        |s: &OrderedTextSpan| matches!(s.struct_role, Some(StructRole::Heading(_)));
                    let same_block = span.block_id.is_none()
                        || prev_block_id.is_none()
                        || span.block_id == prev_block_id
                        || !tagged_heading(span)
                            && prev_span.is_some_and(|p| !tagged_heading(p))
                            && current_heading.as_ref().is_some_and(|(lvl, buf, _)| {
                                *lvl == 1
                                    &&
super::markdown::MarkdownOutputConverter::continues_heading_line(
                                    &sorted[..span_idx],
                                    &span.span,
                                    buf,
                                    &heading_line_extents,
                                )
                            })
                        || prev_span.is_some_and(|prev| {
                            super::line_separation_y(&prev.span, &span.span)
                                < span.span.font_size * 0.5
                        });
                    // A heading that wraps keeps its size: a smaller line under
                    // it (a 10 pt part title under a 12 pt subchapter title)
                    // is a heading of its own.
                    // An OCR layer's sizes are estimates (`Tr` 3, ISO 32000-1
                    // §9.3.6): its title lines vary by a fifth and are one
                    // title.
                    // Rotated runs (a slide set sideways) join as they did:
                    // their boxes' lines are not page lines.
                    let same_size_or_line = prev_span.is_some_and(|prev| {
                        prev.span.rotation_degrees.abs() > 0.5
                            || span.span.rotation_degrees.abs() > 0.5
                            || matches!(prev.span.render_mode, 3 | 7)
                                && matches!(span.span.render_mode, 3 | 7)
                            || (prev.span.font_size - span.span.font_size).abs()
                                <= prev.span.font_size.max(span.span.font_size) * 0.08
                            || super::line_separation_y(&prev.span, &span.span)
                                < span.span.font_size * 0.5
                    });
                    // A section number taken in for its title opens a heading
                    // of its own; it never continues the one before.
                    // A heading line that closes a sentence (or a question)
                    // ends that heading: the next line at its size is a title
                    // of its own, as in markdown (`continues_heading_line`).
                    let closes_a_sentence =
                        prev_span.is_some_and(|prev| {
                            super::line_separation_y(&prev.span, &span.span)
                                >= span.span.font_size * 0.5
                        }) && current_heading.as_ref().is_some_and(|(_, buf, _)| {
                            // An initial (`William D.`) closes no sentence.
                            let last = buf.split_whitespace().last().unwrap_or("");
                            let initial = last.chars().count() == 2
                                && last.starts_with(char::is_uppercase)
                                && last.ends_with('.');
                            !initial
                                && buf.trim_end().ends_with([
                                    '.', '?', '!', '\u{2026}', '\u{037E}', '\u{061F}', '\u{0964}',
                                    '\u{3002}', '\u{FF1F}', '\u{FF01}',
                                ])
                        });
                    let same_level = own_level.is_some()
                        && same_block
                        && same_size_or_line
                        && !closes_a_sentence
                        && matches!(current_heading, Some((lvl, _, _)) if lvl == level);
                    if same_level {
                        // Continuation of the same heading run — join with the
                        // previous span using the same gap rule as paragraphs so
                        // a glyph split ("T"+"ea") rejoins as "Tea".
                        let need_space = prev_span.is_some_and(|prev| {
                            let y_diff = super::line_separation_y(&prev.span, &span.span);
                            let same_line = y_diff < span.span.font_size * 0.5;
                            (!same_line && y_diff > 0.0)
                                || (same_line
                                    && (super::has_horizontal_gap(&prev.span, &span.span)
                                        || super::font_change_word_gap(&prev.span, &span.span)))
                        });
                        // Bold only if every run of it is.
                        heading_bold &= self.is_bold(span);
                        // A first- or second-level title going on onto its next
                        // line at its size (a display title wrapped over several
                        // lines) is confirmed by that wrap: its text may run
                        // longer than a body line's length allows, as in
                        // markdown.
                        let new_line = prev_span.is_some_and(|prev| {
                            super::line_separation_y(&prev.span, &span.span)
                                >= span.span.font_size * 0.5
                        });
                        if let Some((lvl, ref mut buf, _)) = current_heading {
                            if new_line
                                && lvl <= 2
                                && super::markdown::MarkdownOutputConverter::continues_heading_line(
                                    &sorted[..span_idx],
                                    &span.span,
                                    buf,
                                    &heading_line_extents,
                                )
                            {
                                heading_wrapped.set(true);
                            }
                            let already_spaced = buf.ends_with(' ')
                                || span.span.text.starts_with(char::is_whitespace);
                            if !buf.is_empty() && need_space && !already_spaced {
                                buf.push(' ');
                            }
                            buf.push_str(&text);
                        }
                    } else {
                        flush_heading(
                            &mut result,
                            &mut current_heading,
                            heading_bold,
                            &mut heading_number,
                        );
                        let tagged = matches!(span.struct_role, Some(StructRole::Heading(_)))
                            || span.struct_role.is_none()
                                && (outline_levels[span_idx].is_some()
                                    || layout_confirmed.borrow().contains(&span_idx));
                        current_heading = Some((level, text, tagged));
                        if own_level.is_none() {
                            heading_number = Some(span.span.text.trim().to_string());
                        }
                        heading_start_x = Some(span.span.bbox.x);
                        heading_centre_x = Some(span.span.bbox.x + span.span.bbox.width / 2.0);
                        heading_bold = self.is_bold(span);
                    }
                    before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                    prev_span = Some(span);
                    prev_block_id = span.block_id;
                    continue;
                }
            }

            // A run of punctuation alone, in another weight than the heading's,
            // with body text after it on its baseline, opens that body text:
            // the label's emphasis ends where its weight ends (a regular
            // full-width colon after a bold label). A punctuation run in the
            // heading's own weight (a bold comma in a bold author line) stays
            // in the heading.
            let punctuation_opens_body = current_heading.is_some()
                && !text_raw.trim().is_empty()
                && !text_raw.chars().any(char::is_alphanumeric)
                && self.is_bold(span) != heading_bold
                && sorted
                    .iter()
                    .enumerate()
                    .skip(span_idx + 1)
                    .find(|(_, n)| !n.span.text.trim().is_empty())
                    .is_some_and(|(next_idx, next)| {
                        super::line_separation_y(&span.span, &next.span) < 0.2 * span.span.font_size
                            && super::is_text_after_a_run_in_label(
                                &sorted,
                                next_idx,
                                base_font_size,
                            )
                    });
            // The rest of a heading's own line, in its size, is the heading's:
            // a value set beside its label (`Report Number :` then
            // `R14956064-EP2`) fails the heading test alone, and Markdown,
            // which judges a heading by its whole line, keeps it there.
            // Body text after an untagged label is not the heading's: the
            // line is a run-in label (taken below), as markdown reads it.
            // A run set on right after a hyphen (`4321-` then `1,`) is the
            // same word going on, not text after a label.
            if let (Some((_, buf, tagged)), Some(prev)) = (current_heading.as_mut(), prev_span) {
                let em = prev.span.font_size.max(span.span.font_size);
                let same_line =
                    super::line_separation_y(&prev.span, &span.span) < span.span.font_size * 0.5;
                let gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                let run_in_text = !*tagged
                    && !(prev.span.text.trim_end().ends_with('-') && gap < 0.1 * em)
                    && heading_of(span, span_idx).is_none()
                    && (super::is_text_after_a_run_in_label(&sorted, span_idx, base_font_size)
                        || punctuation_opens_body)
                    && super::line_separation_y(&prev.span, &span.span) < 0.2 * span.span.font_size;
                if !text_raw.trim().is_empty()
                    && !run_in_text
                    && same_line
                    && (prev.span.font_size - span.span.font_size).abs() < 0.5
                    && gap > -0.5
                    && gap <= em * 3.0
                {
                    let text = self.wrap_link(span, self.escaped_span_text(span, text_raw));
                    // Along one line a space is where the runs stand apart, as
                    // in the heading's own runs: a word drawn in two abutting
                    // runs (`How` + `’s the plan`) is one word.
                    let need_space = super::has_horizontal_gap(&prev.span, &span.span)
                        || super::font_change_word_gap(&prev.span, &span.span);
                    if need_space && !buf.ends_with(' ') && !text.starts_with(' ') {
                        buf.push(' ');
                    }
                    buf.push_str(&text);
                    heading_bold &= self.is_bold(span);
                    before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                    prev_span = Some(span);
                    prev_block_id = span.block_id;
                    continue;
                }
            }

            // A heading's wrapped line set in the heading's own face, size and
            // weight, directly under it, is the heading's: `APPLICABILITY`
            // under `PART 1—RULES OF GENERAL`, one word, fails the heading
            // test alone and was left a bold paragraph after the heading.
            //
            // Only the short wrap a heading test refuses for its length
            // (three words at most), under the heading's own start: a whole
            // line of a long title would make the title too long to stay a
            // heading, and an item number at the far margin under a column
            // head (`Yes No` / `1`) is not its wrap.
            if let (Some((_, buf, _)), Some(prev)) = (current_heading.as_mut(), prev_span) {
                let em = prev.span.font_size.max(span.span.font_size);
                let drop = prev.span.bbox.y - span.span.bbox.y;
                // Under its start, or centred under it as a centred title wraps
                // (a centred part title's last word on a line of its own).
                let centre = span.span.bbox.x + span.span.bbox.width / 2.0;
                let under_start = heading_start_x
                    .is_some_and(|x| (span.span.bbox.x - x).abs() <= em * 2.0)
                    || heading_centre_x.is_some_and(|c| (centre - c).abs() <= em * 2.0);
                if !text_raw.trim().is_empty()
                    && super::same_face_of(&prev.span, &span.span)
                    && (prev.span.font_size - span.span.font_size).abs() < 0.5
                    && prev.span.font_weight == span.span.font_weight
                    && drop >= em * 0.6
                    && drop <= em * 1.6
                    && under_start
                    && crate::text::script_class::display_columns(text_raw)
                        <= super::markdown::HEADING_TAIL_MAX_COLUMNS
                {
                    let text = self.wrap_link(span, self.escaped_span_text(span, text_raw));
                    if !buf.ends_with(' ')
                        && !text.starts_with(' ')
                        && !super::ends_with_word_hyphen(buf)
                    {
                        buf.push(' ');
                    }
                    buf.push_str(&text);
                    before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                    prev_span = Some(span);
                    prev_block_id = span.block_id;
                    continue;
                }
            }

            // A heading line is one typographic unit: body text of the page's
            // own size on the heading's baseline goes on its line, and the
            // line is a run-in label before body text, not a heading. A note
            // mark raised beside the title is smaller and off the baseline.
            if let (Some((_, _, false)), Some(prev)) = (current_heading.as_ref(), prev_span) {
                if !text_raw.trim().is_empty()
                    && heading_of(span, span_idx).is_none()
                    && (super::is_text_after_a_run_in_label(&sorted, span_idx, base_font_size)
                        || punctuation_opens_body)
                    && super::line_separation_y(&prev.span, &span.span) < 0.2 * span.span.font_size
                {
                    if let Some((_, label, _)) = current_heading.take() {
                        current_content.clear();
                        content_untagged.reset();
                        // The space the file draws after the label stays: the
                        // next run may start inside it, which no gap test sees.
                        current_content.push_str(&if heading_bold {
                            let trail = &label[label.trim_end().len()..];
                            format!("<strong>{}</strong>{trail}", label.trim())
                        } else {
                            label
                        });
                        in_paragraph = true;
                        para_align.set(ParagraphLayout::default());
                    }
                }
            }

            // A run as large as a display heading on the heading's baseline is
            // the rest of the title, which the stream drew in another run
            // (a small-caps title's capitals and its smaller letters): it
            // goes on the heading's line. Body text there was taken above.
            if let (Some((_, _, false)), Some(prev)) = (current_heading.as_ref(), prev_span) {
                if !text_raw.trim().is_empty()
                    && heading_of(span, span_idx).is_none()
                    && span.span.font_size > 1.25 * base_font_size.max(1.0)
                    && super::line_separation_y(&prev.span, &span.span) < 0.2 * span.span.font_size
                    && {
                        // Set on from the heading's last run, not a run
                        // across the page on its baseline (a pull quote, a
                        // folio in the margin).
                        let gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                        gap <= span.span.font_size && gap >= -0.5 * span.span.font_size
                    }
                {
                    let need_space = super::has_horizontal_gap(&prev.span, &span.span)
                        || super::font_change_word_gap(&prev.span, &span.span);
                    let text = self.wrap_link(span, self.escaped_span_text(span, text_raw));
                    heading_bold &= self.is_bold(span);
                    if let Some((_, ref mut buf, _)) = current_heading {
                        let already_spaced =
                            buf.ends_with(' ') || span.span.text.starts_with(char::is_whitespace);
                        if !buf.is_empty() && need_space && !already_spaced {
                            buf.push(' ');
                        }
                        buf.push_str(&text);
                    }
                    before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                    prev_span = Some(span);
                    prev_block_id = span.block_id;
                    continue;
                }
            }

            // Any non-heading span ends an open heading run.
            flush_heading(&mut result, &mut current_heading, heading_bold, &mut heading_number);

            // List item? — a structure-tree list role, a bullet glyph, or an
            // ordered marker (`1.`, `a)`) at the start.
            // A letter or roman marker (`A.`, `K.`, `II.`) is not made a list
            // number: an `<ol>` would draw it as `1.`, and the same shape is a
            // name's initial (`K. Kowalczyk`) or a section number (`I.
            // INTRODUCTION`) as often as an item. It stays text, as the
            // markdown surface keeps it, whose lists take digits only.
            // The label of a tagged item (`Lbl`) is the whole marker: its text
            // is read as the start of an item's text, so a bare `1.` is an
            // ordered marker and a lone dash a bullet.
            let is_label = matches!(span.struct_role, Some(StructRole::ListItemLabel));
            // An item with no `Lbl` may draw its number as the first run of
            // its body: that run is read as a label too.
            // The first run with text in its block: white space drawn
            // before the item's number opens nothing.
            let opens_tagged_body = matches!(
                span.struct_role,
                Some(StructRole::ListItem) | Some(StructRole::ListItemBody)
            ) && text_seen_in_block
                .is_none_or(|b| Some(b) != span.block_id);
            if !text_raw.trim().is_empty() {
                text_seen_in_block = span.block_id;
            }
            let label_probe = format!("{} x", text_raw.trim());
            // An item with a label and no text of its own (`2.` alone on its
            // line) between items of a list is an item still, not the tail of
            // the item before.
            let bare_label = prev_was_list
                && !text_raw.trim().is_empty()
                && super::is_ordered_list_marker(text_raw.trim_start()).is_none()
                && super::is_ordered_list_marker(&label_probe).is_some()
                && prev_span.is_some_and(|prev| {
                    super::line_separation_y(&prev.span, &span.span) >= span.span.font_size * 0.5
                });
            let marker_text: &str = if is_label || opens_tagged_body || bare_label {
                &label_probe
            } else {
                text_raw
            };
            // A list's declared `/ListNumbering` (§14.8.5.5) decides over the
            // label text: in an ordered list the label is the marker the
            // `<ol>` draws; in a bullet list, or one that declares no
            // numbering, a number-like label is the item's text.
            let declared = span.list_numbering;
            let declared_ordered = declared.is_some_and(|n| n.is_ordered());
            let ordered = super::is_ordered_list_marker(marker_text.trim_start())
                .filter(|_| super::numeric_marker_len(marker_text).is_some())
                .filter(|_| declared.is_none() || declared_ordered);
            // A tagged item with no `Lbl` may open with its dash as a run of
            // its own: that run is the item's label all the same.
            let opens_tagged_item = matches!(span.struct_role, Some(StructRole::ListItem))
                && prev_span.is_none_or(|p| {
                    p.struct_role != span.struct_role
                        || (p.block_id != span.block_id && !super::in_one_item(p, span))
                });
            let label_is_dash = ((is_label || opens_tagged_item)
                && super::is_dash_marker(text_raw))
                || super::body_opens_with_a_dash_marker(&sorted, span_idx);
            let is_marker = super::span_starts_with_bullet(&span.span)
                || ordered.is_some()
                || label_is_dash
                || (is_label && declared_ordered);
            // A label whose text is no single marker (`1.1`, a sub-item's
            // full number) says more than the `<ol>` would draw: it is kept
            // as the item's text.
            let label_says_more = is_label && super::is_multi_level_number(text_raw);
            // A number drawn at the start of an item's body, in a list that
            // declares an ordered numbering, is the page's own: the list
            // keeps the drawn numbers as its items' text and draws none of
            // its own. An item continued from the page before then gets no
            // invented number, and a number drawn twice cannot happen.
            // A list that already numbers its items — an earlier item's
            // label taken as the marker its `<ol>` draws — takes a number
            // drawn in a later item's body as that item's marker too:
            // turned into a list that numbers nothing, it lost the first
            // item's number.
            let list_numbers_its_items = list_took_a_label
                && list_kind
                    .is_some_and(|(kind, _, style)| kind == "ol" && !style.contains("none"));
            let drawn_number = opens_tagged_body
                && declared_ordered
                && !is_label
                && !list_numbers_its_items
                && super::is_ordered_list_marker(marker_text.trim_start()).is_some();
            let label_is_marker = label_is_dash
                || (is_label && (ordered.is_some() || (declared_ordered && !label_says_more)))
                || (opens_tagged_body
                    && !drawn_number
                    && ordered.is_some()
                    && !text_raw.trim().contains(char::is_whitespace));
            // A list marker has to begin a visual line. Without that condition
            // any mid-sentence `X. ` opens a list: `p. 132.` in a citation
            // became `<ol><li>132.</li></ol>` and `p.` was discarded by
            // `strip_list_marker`, and a lone bullet glyph mid-line opened a
            // `<ul>` that flushed empty. The markdown converter has carried this
            // requirement all along (its equivalent block sits inside an
            // `else if !same_line` arm), which is why only HTML shows it.
            // A structure-tree list role stays authoritative wherever it sits.
            let starts_line = prev_span.is_none_or(|prev| {
                super::line_separation_y(&prev.span, &span.span) >= span.span.font_size * 0.5
            });
            // An item's text that wraps onto the next line belongs to the item:
            // a run on the line the list's last run is on, or one line below it
            // with no paragraph break and not set out left of the item's marker.
            // Without this every untagged item ended at its first line and its
            // continuation became a paragraph after the list.
            //
            // A line below is a wrap only where the line above it ran out of
            // room: it reaches the measure the item's column fills, the new
            // line starts under the item's text or its marker, in the same
            // size and weight. A short last line ends the item, and what
            // follows it — an indented paragraph, a run-in heading — is not
            // the item's.
            // A bullet drawn as its own run leaves the item empty until its
            // text, on the bullet's line, arrives.
            // White space drawn between the bullet and its text (a kern the
            // text run carries) does not separate them.
            let after_bullet_run = !starts_line
                && sorted[..span_idx]
                    .iter()
                    .rev()
                    .find(|p| !p.span.text.trim().is_empty())
                    .is_some_and(|p| {
                        // A number drawn right to left as a run of its own (`.١`,
                        // the full stop to its left) is an empty item as well,
                        // its text standing to the left of it on the line.
                        super::span_is_bullet(&p.span)
                            || p.span.text.trim_start().starts_with(['.', ')'])
                                && super::is_ordered_list_marker(p.span.text.trim_start()).is_some()
                                && super::numeric_marker_len(&p.span.text)
                                    .is_some_and(|n| n >= p.span.text.trim_end().len())
                    });
            let continues_item = prev_was_list
                && (!current_li.trim().is_empty() || after_bullet_run)
                && !(is_marker && starts_line)
                && !super::is_list_item_role(span.struct_role)
                && prev_span.is_some_and(|prev| {
                    let em = prev.span.font_size.max(span.span.font_size).max(6.0);
                    // On the item's line, the runs that follow it closely; a
                    // run across a column's gutter (`… copyright(s),` and
                    // `3) Upon termination` side by side) is not the item's.
                    if !starts_line {
                        let gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                        return gap <= em * 2.0;
                    }
                    let drop = prev.span.bbox.y - span.span.bbox.y;
                    let measure = seen_edges
                        .iter()
                        .rev()
                        .take(400)
                        .filter(|(left, _, y)| {
                            (left - li_marker_x).abs() <= em * 4.0
                                && (y - prev.span.bbox.y).abs() <= em * 40.0
                        })
                        .map(|&(_, right, _)| right)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let prev_right = prev.span.bbox.x + prev.span.bbox.width;
                    // Filled: the line ends near the measure, or the next
                    // line's first word would not have fitted after it (a
                    // ragged line breaks where the word does not fit), or it
                    // ends on a word's hyphen.
                    let text = span.span.text.trim_start();
                    let chars = span.span.text.chars().count().max(1) as f32;
                    let first_word = text.split_whitespace().next().unwrap_or("");
                    let first_word_width =
                        span.span.bbox.width * first_word.chars().count() as f32 / chars;
                    let filled = prev_right
                        >= measure - (em * 3.0).max((measure - li_marker_x) * 0.1)
                        || prev_right + em * 0.25 + first_word_width > measure
                        || super::ends_with_word_hyphen(&prev.span.text);
                    let size_ratio = span.span.font_size / prev.span.font_size.max(0.1);
                    // An item's first wrap is at body leading, not across a
                    // paragraph's gap; later wraps keep the item's own pitch.
                    // Body leading runs to half as much again as the size
                    // (a 10 pt face set on 14.5 pt), so the first wrap may lie
                    // that far below; but past the tight leading a line that
                    // ends its sentence is the item's last, and what follows
                    // it begins a paragraph.
                    // A hanging indent (the bullet at the margin, the text set
                    // in from it) names the column the item's lines start in: a
                    // line that begins exactly there is the item's up to twice
                    // the size below, as two-column data sheets set their lists.
                    let under_the_text = li_text_x.is_finite()
                        && li_text_x > li_marker_x + em * 0.5
                        && (span.span.bbox.x - li_text_x).abs() <= em * 0.5;
                    drop >= em * 0.6
                        && (drop <= em * 1.35
                            || (drop <= em * 1.6 && !ends_a_sentence(prev.span.text.trim_end()))
                            || (drop <= em * 2.0
                                && under_the_text
                                && !ends_a_sentence(prev.span.text.trim_end())))
                        && filled
                        // Under the marker or the text; or, from the item's first
                        // line, back at the margin of a paragraph whose first
                        // line was indented and began with the marker (`1)
                        // Prompt Engineering: …`, a run-in head), and from then
                        // on at the column its first wrap set.
                        && (span.span.bbox.x >= li_marker_x - em * 0.5
                            || (li_lines == 1 && span.span.bbox.x >= li_marker_x - em * 3.0)
                            || li_wrap_x.is_some_and(|wx| (span.span.bbox.x - wx).abs() <= em * 0.5))
                        && span.span.bbox.x <= li_text_x.max(li_marker_x) + em
                        // Once the item has wrapped, a line at a wider pitch or
                        // indented past its wrap column starts a paragraph.
                        && li_pitch.is_none_or(|pitch| drop <= pitch * 1.25)
                        && li_wrap_x.is_none_or(|wx| span.span.bbox.x <= wx + em * 0.5)
                        && (0.87..=1.15).contains(&size_ratio)
                        && span.span.font_weight.is_bold() == prev.span.font_weight.is_bold()
                        // A line set wholly in one face, then a line wholly in
                        // another, is a heading and its text, not a wrapped line;
                        // a line that mixes faces (an italic term in roman text)
                        // is not judged by its first or last run.
                        && !face_changes_between_whole_lines(sorted.as_slice(), span_idx)
                        // A line that ends in a leader and its page number is a
                        // whole contents entry; the line below opens another.
                        && !super::ends_with_a_leader(&without_tags(&current_li))
                        // The gap was judged above, against the item's own bound.
                        && !self.opens_with_its_own_marker(span, prev)
                });
            seen_edges.push((
                span.span.bbox.x,
                span.span.bbox.x + span.span.bbox.width,
                span.span.bbox.y,
            ));
            if (is_marker && starts_line)
                || super::is_list_item_role(span.struct_role)
                || continues_item
            {
                // A run of white space draws nothing: it opens no item and
                // says nothing of the list's kind. An item's body that the
                // page opens with a blank run before its drawn `1.` opened
                // the list as a bullet list, and the number, read as the
                // marker such a list draws, was dropped. Between an item's
                // words it is the space it draws; the runs either side are
                // read against each other.
                if text_raw.trim().is_empty() {
                    if !text_raw.is_empty() && !current_li.is_empty() && !current_li.ends_with(' ')
                    {
                        current_li.push(' ');
                    }
                    // The blank run still stands where its line begins: an
                    // item whose first inked run follows it on that line is
                    // set from there, not from its drawn number — read from
                    // the number, the item looked indented under the one
                    // before and was nested in it.
                    blank_item_start = Some((span.span.bbox.x, span.span.bbox.y));
                    continue;
                }
                // Only the run right after the blank one starts from it.
                let blank_start = blank_item_start.take();
                close_paragraph(
                    &mut result,
                    &mut current_content,
                    &mut content_untagged,
                    &mut in_paragraph,
                );

                if list_kind.is_none() {
                    list_took_a_label = false;
                    // The element itself is written by `flush_list`, once an
                    // item exists to put in it.
                    use crate::structure::ListNumbering;
                    list_kind = Some(match (declared, ordered) {
                        (Some(n), _) if n.is_ordered() => (
                            "ol",
                            ordered.unwrap_or(1),
                            match n.html_type() {
                                Some("I") => " type=\"I\"",
                                Some("i") => " type=\"i\"",
                                Some("A") => " type=\"A\"",
                                Some("a") => " type=\"a\"",
                                _ => "",
                            },
                        ),
                        (Some(ListNumbering::None), _) => {
                            ("ul", 1, " style=\"list-style-type: none\"")
                        },
                        (Some(_), _) | (None, None) => ("ul", 1, ""),
                        (None, Some(n)) => ("ol", n, ""),
                    });
                    next_number = ordered.unwrap_or(1);
                }

                // Start a new <li> on a fresh marker, a structure block change,
                // or the first list span; otherwise this is a wrapped body line.
                // A label and its body are separate blocks of one item.
                let label_then_body = prev_span
                    .is_some_and(|p| matches!(p.struct_role, Some(StructRole::ListItemLabel)))
                    && matches!(
                        span.struct_role,
                        Some(StructRole::ListItemBody | StructRole::ListItem)
                    );
                let block_changed = span.block_id.is_some()
                    && prev_block_id.is_some()
                    && span.block_id != prev_block_id
                    && !label_then_body
                    && !prev_span.is_some_and(|p| super::in_one_item(p, span));
                // Inside a tagged item the structure tree says which run is
                // the label. A marker-shaped run in the middle of one — an
                // author's initial `A.` in a reference — is the item's text:
                // taken for a marker, it was stripped and then dropped as the
                // label of an item that never came (`A. G. Palmer` read
                // `G. Palmer`).
                let tagged_mid_item = super::is_list_item_role(span.struct_role)
                    && !matches!(span.struct_role, Some(StructRole::ListItemLabel))
                    && prev_was_list
                    && !block_changed;
                let continuation = continues_item
                    && !(is_marker && starts_line)
                    && !super::is_list_item_role(span.struct_role);
                let is_marker = is_marker && !tagged_mid_item && !continuation;
                let new_item = !continuation && (!prev_was_list || is_marker || block_changed);
                let finished_li_marker = (
                    li_marker_x,
                    li_marker_y,
                    li_marker_size,
                    li_marker_bullet,
                    li_marker_bottom,
                    li_marker_ordered,
                );
                if new_item {
                    li_marker_x = match blank_start {
                        Some((x, y))
                            if (y - span.span.bbox.y).abs() <= span.span.font_size * 0.5 =>
                        {
                            x.min(span.span.bbox.x)
                        },
                        _ => span.span.bbox.x,
                    };
                    li_marker_y = span.span.bbox.y;
                    li_marker_size = span.span.font_size;
                    li_marker_bullet = super::span_starts_with_bullet(&span.span);
                    li_marker_bottom = span.span.bbox.y;
                    li_marker_ordered =
                        super::is_ordered_list_marker(span.span.text.trim_start()).is_some();
                    li_text_x = f32::NEG_INFINITY;
                    li_lines = 1;
                    li_pitch = None;
                    li_wrap_x = None;
                } else if continuation && starts_line {
                    li_lines += 1;
                    li_marker_bottom = li_marker_bottom.min(span.span.bbox.y);
                    if let Some(prev) = prev_span {
                        li_pitch.get_or_insert(prev.span.bbox.y - span.span.bbox.y);
                    }
                    li_wrap_x.get_or_insert(span.span.bbox.x);
                }
                if new_item && !current_li.trim().is_empty() {
                    list_body.push_str(&format!(
                        "{}{}{}</li>\n",
                        item_marker_tag(finished_li_marker),
                        li_open(li_value.take()),
                        current_li.trim()
                    ));
                    current_li.clear();
                }
                if new_item {
                    let number = ordered.filter(|_| is_marker);
                    li_value = number.filter(|&n| n != next_number);
                    next_number = number.unwrap_or(next_number) + 1;
                }

                if label_is_marker && is_label {
                    list_took_a_label = true;
                }
                let body = if label_is_marker {
                    String::new()
                } else if let Some(n) = (opens_tagged_item
                    || (!text_raw.trim_start().starts_with('\u{2212}')
                        && super::opens_a_label_free_item_body(&sorted, span_idx)))
                .then(|| super::leading_dash_marker_len(text_raw))
                .flatten()
                {
                    // The item's dash and its text in one run: the dash is
                    // the marker the `<ul>` draws.
                    text_raw[n..].to_string()
                } else if drawn_number {
                    list_kind = Some(("ol", 1, " style=\"list-style-type: none\""));
                    li_value = None;
                    text_raw.to_string()
                } else if tagged_mid_item || continuation || (is_label && declared.is_some()) {
                    text_raw.to_string()
                } else {
                    Self::strip_list_marker(text_raw)
                };
                // A run that is only whitespace separates the item's words,
                // as it would in a paragraph; it is no marker.
                if text_raw.trim().is_empty() {
                    if !text_raw.is_empty() && !current_li.is_empty() && !current_li.ends_with(' ')
                    {
                        current_li.push(' ');
                    }
                    before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                    prev_span = Some(span);
                    prev_block_id = span.block_id;
                    prev_was_list = true;
                    continue;
                }
                if body.trim().is_empty() {
                    // A marker with nothing after it. Hold its own text: it is
                    // either the label of an item whose body is the next span,
                    // or — for an abbreviated name like `J. ` — not a marker at
                    // all, which only the end of the list can tell.
                    let formatted = self.format_span_with_styles(span, text_raw);
                    if !list_orphans.is_empty() && !list_orphans.ends_with(' ') {
                        list_orphans.push(' ');
                    }
                    list_orphans.push_str(&formatted);
                } else {
                    // An item's runs join as a paragraph's do: close a
                    // soft-hyphen wrap, and add a space only across a line or
                    // where the runs stand apart. Joining every run with a
                    // space wrote `steadily .` and `signifi- cant`.
                    let mut wrap_closed = false;
                    let mut need_space = false;
                    if let Some(prev) = prev_span.filter(|_| !current_li.is_empty()) {
                        let em = prev.span.font_size.max(span.span.font_size).max(6.0);
                        let drop = prev.span.bbox.y - span.span.bbox.y;
                        let seam_gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                        // A soft hyphen (§14.8.2.2.3) closes here. A line an
                        // untagged item wraps onto was a paragraph's before it
                        // joined the item, and its wrap closes as a paragraph's
                        // does, judged on the text before a styled run's
                        // closing tags; a tagged item's hard hyphen is kept as
                        // the text has it.
                        let text_end = current_li.len() - trailing_inline_close_len(&current_li);
                        if drop >= em * 0.6
                            && drop <= em * 1.6
                            && seam_gap < -em
                            && (continuation
                                || current_li[..text_end].trim_end().ends_with('\u{00AD}'))
                        {
                            match super::hyphenated_wrap_len(
                                &current_li[..text_end],
                                &body,
                                &attested,
                                config.output.hyphens_declared,
                            ) {
                                Some(super::WrapClose::StripMarker(marker_len)) => {
                                    current_li.replace_range(text_end - marker_len..text_end, "");
                                    wrap_closed = true;
                                },
                                Some(super::WrapClose::KeepHyphen) => wrap_closed = true,
                                None => {},
                            }
                        }
                        let same_line = !starts_line;
                        // A tagged label (`-`, `1.`) is set apart from the
                        // body it labels however closely it is drawn.
                        let after_label =
                            matches!(prev.struct_role, Some(StructRole::ListItemLabel))
                                && !matches!(span.struct_role, Some(StructRole::ListItemLabel));
                        // A line broken after a word's hyphen joins without a
                        // space, the hyphen kept (`high-` + `gradient`), as in
                        // markdown: a space after it is never right, and
                        // whether to drop it cannot be told.
                        let hyphen_wrap = !same_line && super::ends_with_word_hyphen(&current_li);
                        // Across a line, as in a paragraph: a wrap between two
                        // letters of a script that writes no spaces (Chinese,
                        // Japanese, Thai) joins with nothing.
                        // The text's end is taken again: a closed wrap above
                        // took its marker out of `current_li`.
                        let text_end = current_li.len() - trailing_inline_close_len(&current_li);
                        let line_join_space = current_li
                            .get(..text_end)
                            .and_then(|text| text.chars().last())
                            .zip(body.chars().next())
                            .is_none_or(|(a, b)| super::line_join_needs_space(a, b));
                        // The gap and the change of face are judged along one
                        // line: across a wrap the line join decides, as in a
                        // paragraph. A wrapped line wider than twenty ems
                        // starts back further than the gap test's bound for a
                        // run overlaid on one line, and read as a break of its
                        // own, so a word of Chinese wrapped across two lines
                        // took a space inside it.
                        need_space = !wrap_closed
                            && !hyphen_wrap
                            && ((!same_line && line_join_space)
                                || after_label
                                || text_raw.starts_with(char::is_whitespace)
                                || prev.span.text.ends_with(char::is_whitespace)
                                || (same_line
                                    && (super::has_horizontal_gap(&prev.span, &span.span)
                                        || face_change_gap(&prev.span, &span.span, em))));
                    }
                    let formatted = style_run(span_idx, span, &body);
                    if need_space
                        && !current_li.ends_with(' ')
                        && !formatted.starts_with(char::is_whitespace)
                    {
                        current_li.push(' ');
                    }
                    // A marker span that held no body still drew its marker; if
                    // this item is the one it labelled, the marker is supplied
                    // by the `<ol>`/`<ul>` element and is not repeated.
                    list_orphans.clear();
                    // Where the item's text starts: the first run with text of
                    // its own, not the bullet drawn as a run of its own.
                    if !li_text_x.is_finite()
                        && !super::span_is_bullet(&span.span)
                        && !body.trim().is_empty()
                    {
                        let chars = text_raw.chars().count().max(1) as f32;
                        let marker_chars = chars - body.chars().count() as f32;
                        li_text_x = span.span.bbox.x + span.span.bbox.width * marker_chars / chars;
                    }
                    current_li.push_str(&formatted);
                }
                before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                prev_span = Some(span);
                prev_block_id = span.block_id;
                prev_was_list = true;
                continue;
            }

            // Non-list span: close any open list before paragraph handling.
            flush_list(
                &mut result,
                &mut list_kind,
                &mut current_li,
                &mut li_value,
                &mut list_body,
                &mut list_orphans,
                &mut current_content,
                &mut in_paragraph,
                (
                    li_marker_x,
                    li_marker_y,
                    li_marker_size,
                    li_marker_bullet,
                    li_marker_bottom,
                    li_marker_ordered,
                ),
            );
            prev_was_list = false;
            prev_block_id = span.block_id;

            // Check for paragraph break — unless this run finishes a word the
            // previous line hyphenated, in its column or across a column
            // break: the wrap gate below joins those, and closing the
            // paragraph first would leave it nothing to join.
            let word_continues = prev_span.is_some_and(|prev| {
                let em = prev.span.font_size.max(span.span.font_size).max(6.0);
                let drop = prev.span.bbox.y - span.span.bbox.y;
                let seam_gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                let line_wrap = drop >= em * 0.6 && drop <= em * 1.6 && seam_gap < -em;
                let text_end = current_content.len() - trailing_inline_close_len(&current_content);
                span.span
                    .text
                    .trim_start()
                    .starts_with(super::continues_a_wrapped_word)
                    && (line_wrap
                        || (super::ends_with_word_hyphen(&current_content[..text_end])
                            && super::column_seam(
                                &prev.span,
                                &span.span,
                                em,
                                sorted.iter().map(|s| &s.span),
                            )))
                    && !super::wrap_run_of_another_size(
                        &prev.span,
                        &span.span,
                        sorted[span_idx + 1..].iter().map(|s| &s.span),
                    )
                    && super::hyphenated_wrap_len(
                        &current_content[..text_end],
                        &span.span.text,
                        &attested,
                        config.output.hyphens_declared,
                    )
                    .is_some()
            });
            if let Some(prev) = prev_span {
                // A line that ends in a leader (and the page number after it)
                // is a whole contents entry, and the next line opens another.
                // Read without the markup that does not change how the line
                // is set: a bold entry's number closes a `<strong>` and a
                // linked one an `<a>`, and the number is still the line's
                // end. Italics stay: a line that ends in italic type after
                // a run of dots is a quotation's ellipsis, not an entry.
                let leader_entry_ends = super::line_separation_y(&prev.span, &span.span)
                    >= span.span.font_size * 0.5
                    && super::ends_with_a_leader(content_untagged.of(&current_content))
                    || super::line_separation_y(&prev.span, &span.span)
                        >= span.span.font_size * 0.5
                        && super::opens_a_labelled_entry(
                            &span.span,
                            sorted.get(span_idx + 1).map(|n| &n.span),
                        )
                    // A run that is itself a contents entry, by the leaders or
                    // the page number on its baseline, opens a block of its own
                    // too, as in markdown.
                    || super::line_separation_y(&prev.span, &span.span)
                        >= span.span.font_size * 0.5
                        && (super::markdown::MarkdownOutputConverter::numbered_heading_level(
                            &span.span.text,
                        )
                        .is_some()
                            && super::markdown::MarkdownOutputConverter::baseline_runs_on_in_marks(
                                &sorted, span_idx,
                            )
                            || {
                                // The second line of a refused entry wrapped
                                // goes on with it, as a heading's wrap would.
                                let refused = entries_refused.borrow();
                                refused.contains(&span_idx)
                                    && !span_idx
                                        .checked_sub(1)
                                        .is_some_and(|p| refused.contains(&p))
                            });
                if (self.is_paragraph_break(span, prev, &rhythm) || leader_entry_ends)
                    && !word_continues
                    && in_paragraph
                    && !current_content.is_empty()
                {
                    if !current_content.trim().is_empty() {
                        result.push_str(&format!(
                            "<p{}>{}</p>\n",
                            paragraph_style(para_align.get()),
                            current_content.trim()
                        ));
                    }
                    current_content.clear();
                    content_untagged.reset();
                    in_paragraph = false;
                }
            }

            if !in_paragraph {
                in_paragraph = true;
                para_align.set(ParagraphLayout::of(span));
            }

            // Insert a space when adjacent spans should be separated:
            //   1. Same-line spans with a meaningful horizontal gap
            //      (prevents label+value concatenation like "Subtotal$500.00").
            //   2. Different-line spans within the same paragraph (multi-line
            //      column headers, e.g. "Inpatient" / "Bed" stacked across two
            //      visual lines — issue 487 nougat_026).  Without this, the two
            //      tokens come out as "InpatientBed" because the same_line gate
            //      above skips the space-insertion check whenever y_diff >
            //      0.5 × font_size.
            // Close a soft-hyphen wrap, using the same geometry the text
            // assembler uses. §14.8.2.2.3 makes U+00AD a break offered *inside*
            // a word, and §9.4.2 leaves the glyph positions as the only evidence
            // of where the line ended — evidence that is gone once the HTML is a
            // string, which is why the downstream pass cannot decide this.
            //
            // Two signals must coincide: the baseline drops about one line, and
            // the continuation returns left of where the previous run ended. A
            // re-ordered scan's apparent "drop" is band jitter and fails the
            // first test.
            let mut wrap_closed = false;
            if let Some(prev) = prev_span {
                let em = prev.span.font_size.max(span.span.font_size).max(6.0);
                let drop = prev.span.bbox.y - span.span.bbox.y;
                let seam_gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                // A wrap drops by the leading of the text it continues in: a
                // first line opened by a drop cap carries the initial's size,
                // which says nothing of the line pitch.
                let line_em = prev.span.font_size.min(span.span.font_size).max(6.0);
                let line_wrap =
                    drop >= line_em * 0.6 && drop <= line_em * 1.6 && seam_gap < -line_em;
                let text_end_now =
                    current_content.len() - trailing_inline_close_len(&current_content);
                if (line_wrap
                    || (super::ends_with_word_hyphen(&current_content[..text_end_now])
                        && super::column_seam(
                            &prev.span,
                            &span.span,
                            em,
                            sorted.iter().map(|s| &s.span),
                        )))
                    // A run of another size (a margin note) continues no word.
                    && !super::wrap_run_of_another_size(
                        &prev.span,
                        &span.span,
                        sorted[span_idx + 1..].iter().map(|s| &s.span),
                    )
                {
                    // A line ending in a styled run ends the buffer with its
                    // closing tag (`es-</strong>`); the wrap is judged on the
                    // text before the tags, and the marker comes out from
                    // there, as on an unstyled line.
                    let text_end =
                        current_content.len() - trailing_inline_close_len(&current_content);
                    match super::hyphenated_wrap_len(
                        &current_content[..text_end],
                        &span.span.text,
                        &attested,
                        config.output.hyphens_declared,
                    ) {
                        Some(super::WrapClose::StripMarker(marker_len)) => {
                            current_content.replace_range(text_end - marker_len..text_end, "");
                            content_untagged.reset();
                            wrap_closed = true;
                        },
                        Some(super::WrapClose::KeepHyphen) => {
                            wrap_closed = true;
                        },
                        None => {},
                    }
                }
            }

            // The parts of one ruby join with no space (Table 338).
            let ruby_join = prev_span.is_some_and(|p| super::continues_ruby(p, span));
            if let Some(prev) = prev_span.filter(|_| !ruby_join) {
                let y_diff = super::line_separation_y(&prev.span, &span.span);
                // A run set on from where the last one's advance ends, the
                // two boxes sharing height, is on that run's line however far
                // it is raised (§9.4.4): a script raised more than half its
                // size (`X` + `²` + `Y`, a note's `¹` before `,`) read as a
                // line of its own and took a space on each side.
                // A script is set smaller than its base: a run of the same
                // size that far off the line is another line's (an axis's
                // origin `0` over the first tick label `10`).
                let one_is_a_script = {
                    let (a, b) = (prev.span.font_size, span.span.font_size);
                    a.min(b) < 0.9 * a.max(b)
                };
                let same_line = y_diff < span.span.font_size * 0.5
                    || (one_is_a_script && crate::utils::continues_run(&prev.span, &span.span));
                let need_space_between_lines = !wrap_closed
                    && !same_line
                    && y_diff > 0.0
                    && !current_content.is_empty()
                    && !current_content.ends_with(' ')
                    && !current_content.ends_with('\n')
                    && !span.span.text.starts_with(' ')
                    && (current_content
                        .chars()
                        .last()
                        .zip(span.span.text.chars().next())
                        .is_none_or(|(a, b)| super::line_join_needs_space(a, b))
                        // An unspaced script's line joins with nothing only
                        // where the next line starts back at or before this
                        // one's end, as a wrap does; a label set further
                        // along, a line or more below, is a word of its own.
                        || span.span.bbox.x > prev.span.bbox.right() + 0.5 * span.span.font_size);
                // A declined enumerator now joins the running paragraph
                // instead of becoming a heading. Its glyphs abut what follows,
                // so `has_horizontal_gap` reports no gap and the tokens glue:
                // an abbreviated genus name came out as `R.in` and `R.with`.
                //
                // Deliberately NARROWER than `is_lone_enumerator`: only a
                // single LETTER followed by a period. The broad form also
                // matches `0)`, which occurs inside dense mathematical
                // subscripts (`k∆t,U(·,0),θ`) where the glyphs legitimately
                // abut — forcing a space there wrote `U(·,0) ,θ`, breaking the
                // expression across 49 documents to repair gluing in one.
                // Abbreviations and panel labels are letters; math runs are
                // digits and delimiters.
                let prev_was_enumerator = {
                    let t = prev.span.text.trim();
                    let mut cs = t.chars();
                    matches!((cs.next(), cs.next(), cs.next()),
                             (Some(c), Some('.'), None) if c.is_alphabetic())
                };
                let need_space_same_line = !wrap_closed
                    && same_line
                    && !current_content.is_empty()
                    && !current_content.ends_with(' ')
                    && !span.span.text.starts_with(' ')
                    && (prev_was_enumerator
                        || super::ordered_spans_have_gap(before_prev, prev, span)
                        // A footnote marker sits at the base word's advance
                        // edge, so the gap rule declines it; the base being a
                        // prose word rather than a subscript host is what
                        // separates it from `H2O`.
                        || super::is_reference_marker_boundary(&prev.span, &span.span));
                if (need_space_same_line || need_space_between_lines)
                    && !attached.contains(&span_idx)
                {
                    current_content.push(' ');
                }
            }

            // A run's trailing space the next run is drawn over parts nothing.
            if prev_span.is_some_and(|p| super::trailing_space_drawn_over(&p.span, &span.span))
                && current_content.ends_with(' ')
            {
                current_content.pop();
            }
            let formatted = style_run(span_idx, span, &span.span.text);
            let formatted = super::ruby_markup(&sorted, span_idx, &formatted).unwrap_or(formatted);
            current_content.push_str(&formatted);

            // A ruby annotation is set off its base's line: what follows
            // continues from the base.
            if !super::is_ruby_annotation(span) {
                before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                prev_span = Some(span);
            }
        }

        if !code_lines.is_empty() {
            result.push_str(&format!("<pre><code>{}</code></pre>\n", code_lines.join("\n")));
        }

        // Close any heading / list left open at end of document.
        flush_heading(&mut result, &mut current_heading, heading_bold, &mut heading_number);
        flush_list(
            &mut result,
            &mut list_kind,
            &mut current_li,
            &mut li_value,
            &mut list_body,
            &mut list_orphans,
            &mut current_content,
            &mut in_paragraph,
            (
                li_marker_x,
                li_marker_y,
                li_marker_size,
                li_marker_bullet,
                li_marker_bottom,
                li_marker_ordered,
            ),
        );

        // Recover claimed spans the table did not render.
        //
        // `span_in_table` decides ownership from a span's ORIGIN against a cell
        // box, while the detector assigns a span to a cell by its bbox CENTRE.
        // The two disagree at a boundary, so a span can be claimed here and yet
        // appear in no cell's text — and this converter dropped it outright,
        // where markdown has always had a recovery pass. The result was silent,
        // permanent loss on the HTML surface alone.
        //
        // The comparison mirrors markdown's deliberately, so the two surfaces
        // cannot drift: glyph-sequence for a single-token span, because the
        // cell builder joins its members with a space where the flow assembler
        // joins them with none; literal for a span that carries spaces of its
        // own, because a squashed multi-word sequence can be found running
        // across gaps the table never rendered as one string.
        for (table_idx, skipped) in table_skipped_spans.iter().enumerate() {
            if !tables_rendered[table_idx] || skipped.is_empty() {
                continue;
            }
            // Compare the span against what the cells WILL RENDER, produced
            // by the same span walk `render_cell_html` uses.
            //
            // The cell's own `text` field is not that string. `render_cell_html`
            // walks `cell.spans` whenever it has any, inserting a space where
            // `has_horizontal_gap` finds one and routing each span through
            // `push_span_text`, which can itself split a column-spanning
            // decimal (`1.10` -> `1 10`). Testing against `cell.text` therefore
            // asked whether a *different* string contained the span, and
            // recovered spans the table was about to render anyway: 140
            // duplicated paragraphs over the corpus against 66 before the
            // recovery pass existed.
            //
            // Two other approaches were measured and rejected. Comparing
            // against the *rendered* HTML fails on escaping — `&` and quotes
            // are escaped there and not in the span — which duplicated whole
            // paragraphs across a legal corpus; sharing the span walk gets the
            // same string without the escaping round-trip. And testing
            // membership by span identity fails outright: the detector's cell
            // spans and the ordered spans this converter walks are different
            // objects whose `sequence` values do not correspond, which
            // duplicated 9814 words across eleven documents.
            // Per ROW, not per table. A row is what the reader sees on one
            // line, so a flow span the detector split across that row's cells
            // is the same content; a span whose glyphs are only found by
            // running across the whole table is not.
            let row_glyphs = super::RowGlyphs::new(&tables[table_idx]);
            let mut orphans: Vec<&&OrderedTextSpan> = skipped
                .iter()
                .filter(|s| {
                    let trimmed = s.span.text.trim();
                    if trimmed.is_empty() {
                        return false;
                    }
                    if trimmed.split_whitespace().nth(1).is_some() {
                        // Multi-word: compare glyph sequences, bounded to a
                        // single row.
                        //
                        // Comparing whitespace-normalised text was too strict.
                        // The two sides disagree about where the spaces go,
                        // not about the glyphs: a table of contents renders
                        // `Chapter I— Federal Trade Commission ....` from four
                        // cells while the flow span reads
                        // `Chapter I—Federal Trade Commission ....`, and one
                        // file split `Department` as `D epartm ent` across
                        // cells while another joined `National Park` into
                        // `NationalPark`. Every one of those was recovered and
                        // emitted a second time beside the table.
                        //
                        // Ignoring whitespace outright was the other extreme,
                        // matching a sequence the table never rendered as one
                        // string. The row is what resolves it: cells of one row
                        // ARE adjacent on the page, so matching across them is
                        // right, and matching across the whole table is not.
                        let want: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
                        return !row_glyphs.hold(&want);
                    }
                    // Single token: the only spacing disagreement possible is
                    // the space the cell builder inserts between the members it
                    // joined, so ignore whitespace outright.
                    // Bounded to a row, exactly as the multi-word branch above
                    // is. Testing against the whole table concatenated meant a
                    // short orphan — "5", "of", "A" — was suppressed by any
                    // coincidental occurrence of those glyphs anywhere in the
                    // table, and the span stayed lost. A row is the unit that
                    // is actually adjacent on the page.
                    let glyphs: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
                    !glyphs.is_empty() && !row_glyphs.hold(&glyphs)
                })
                .collect();
            if orphans.is_empty() {
                continue;
            }
            // Reading order, not arrival order: a recovered span belongs where
            // it was read, not appended wherever the loop happened to end.
            orphans.sort_by_key(|s| s.reading_order);
            let mut recovered = String::new();
            for orphan in orphans {
                if !recovered.is_empty() {
                    recovered.push(' ');
                }
                recovered.push_str(&Self::escape_html(orphan.span.text.trim()));
            }
            if !recovered.is_empty() {
                result.push_str(&format!("<p>{recovered}</p>\n"));
            }
        }

        // Render any tables that weren't matched to spans
        for (i, table) in tables.iter().enumerate() {
            if !tables_rendered[i] && !table.is_empty() {
                if in_paragraph && !current_content.trim().is_empty() {
                    result.push_str(&format!(
                        "<p{}>{}</p>\n",
                        paragraph_style(para_align.get()),
                        current_content.trim()
                    ));
                }
                if in_paragraph {
                    current_content.clear();
                    content_untagged.reset();
                    in_paragraph = false;
                }
                result.push_str(&Self::render_table_html_aligned(table, &cell_aligns, &links));
            }
        }

        // Close any open paragraph
        if in_paragraph && !current_content.trim().is_empty() {
            result.push_str(&format!(
                "<p{}>{}</p>\n",
                paragraph_style(para_align.get()),
                current_content.trim()
            ));
        }

        // Apply hyphenation reconstruction if enabled
        if config.enable_hyphenation_reconstruction {
            let handler =
                HyphenationHandler::new().with_compounds(config.output.hyphenated_words.clone());
            result = outside_preformatted(&result, |text| handler.process_text(text));
        }

        // The footnotes confirmed on the page, after its flow, each linked
        // back to its marker.
        if !footnote_plan.definition_items.is_empty() {
            result.push_str("<section class=\"footnotes\">\n");
            for (name, token, text) in &footnote_plan.definition_items {
                let name = Self::escape_html(name);
                // The way back is written only where a marker was.
                let back = if referenced.borrow().contains(&name) {
                    format!(
                        " <a href=\"#fnref-{name}\" aria-label=\"Back to the text\">&#8617;</a>"
                    )
                } else {
                    String::new()
                };
                result.push_str(&format!(
                    "<p id=\"fn-{name}\"><sup>{}</sup> {}{back}</p>\n",
                    Self::escape_html(token),
                    Self::escape_html(text)
                ));
            }
            result.push_str("</section>\n");
        }

        let marks = self
            .language_marks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Ok(mark_rtl_blocks(&hoist_language_marks(
            &join_bold_line_into_wrapped_heading(&result),
            &marks,
        )))
    }

    /// Render the text content of a single table cell as HTML.
    ///
    /// When the cell has `spans`, this walks them in order — mirroring the
    /// `render_table_markdown` path — so that:
    /// - Adjacent spans with a meaningful horizontal gap get a space between them
    ///   (prevents "Label$500.00"-style concatenation).
    /// - Bold spans are wrapped in `<strong>`, italic spans in `<em>`.
    ///
    /// When `spans` is empty the function falls back to `cell.text`.
    #[cfg(test)]
    fn render_cell_html(cell: &crate::structure::table_extractor::TableCell) -> String {
        Self::render_cell_html_linked(cell, &super::RunLinks::default())
    }

    /// [`Self::render_cell_html`] with each run's link target, by its
    /// place ([`super::RunLinks`]): a linked run is an anchor, as in
    /// body text.
    fn render_cell_html_linked(
        cell: &crate::structure::table_extractor::TableCell,
        links: &super::RunLinks,
    ) -> String {
        use crate::layout::FontWeight;

        if cell.spans.is_empty() {
            // Fallback: no span metadata available — use the pre-built text field.
            return Self::escape_html(cell.text.trim());
        }

        let mut out = String::new();

        for (i, span) in cell.spans.iter().enumerate() {
            let is_bold = matches!(
                span.font_weight,
                FontWeight::Bold | FontWeight::Black | FontWeight::ExtraBold | FontWeight::SemiBold
            );
            let is_italic = span.is_italic;

            // Insert a space when adjacent same-row spans have a meaningful
            // horizontal gap (mirrors the body-span logic in convert_semantic_mode
            // and the span-gap logic in render_table_markdown).
            if i > 0 {
                let prev = &cell.spans[i - 1];
                // The word-boundary detector's verdict counts as the markdown
                // cell path counts it: a span it found beginning a new word
                // takes a space even where the runs touch, or a tight-set
                // cell reads `Run60minsWU25mins`.
                let has_gap = super::cell_spans_need_space(prev, span);
                let already_has_space = out.ends_with(' ') || span.text.starts_with(' ');
                if has_gap && !already_has_space {
                    out.push(' ');
                }
            }

            // Apply column-spanning-decimal split (issue 487 nougat_018):
            // sailing-score cells emitted as "1.10" with sparse char_widths
            // split into two tokens "1 10".
            let mut processed = String::new();
            crate::document::PdfDocument::push_span_text(&mut processed, span);
            let escaped = Self::escape_html(&processed);

            let styled = match (is_bold, is_italic) {
                (true, true) => format!("<strong><em>{}</em></strong>", escaped),
                (true, false) => format!("<strong>{}</strong>", escaped),
                (false, true) => format!("<em>{}</em>", escaped),
                (false, false) => escaped,
            };
            // A run inside a link is an anchor, its edge whitespace outside;
            // only a safe target or a page of this document is followed.
            let styled = match links.of(span).map(|u| &**u) {
                Some(uri) if super::is_safe_link_uri(uri) || super::is_page_anchor(uri) => {
                    let inner = styled.trim();
                    let lead = &styled[..styled.len() - styled.trim_start().len()];
                    let trail = &styled[styled.trim_end().len()..];
                    format!(
                        "{lead}<a href=\"{}\" rel=\"noopener noreferrer\">{inner}</a>{trail}",
                        Self::escape_html(uri),
                    )
                },
                _ => styled,
            };
            out.push_str(&styled);
        }

        out
    }

    /// The attributes a cell carries in HTML: its spans and, for a cell read
    /// from a tagged table, its `/ID`, `/Scope` and `/Headers`
    /// (ISO 32000-1:2008 Table 349).
    fn cell_attrs(
        table: &Table,
        row: usize,
        col: usize,
        ids: &std::collections::HashMap<String, String>,
    ) -> String {
        use crate::structure::table_extractor::CellScope;
        let cell = &table.rows[row].cells[col];
        let mut attrs = String::new();
        if cell.colspan > 1 {
            attrs.push_str(&format!(" colspan=\"{}\"", cell.colspan));
        }
        if cell.rowspan > 1 {
            attrs.push_str(&format!(" rowspan=\"{}\"", cell.rowspan));
        }
        if let Some(info) = table
            .tagged
            .as_ref()
            .and_then(|t| t.cells.get(row))
            .and_then(|r| r.get(col))
        {
            if let Some(token) = info.id.as_ref().and_then(|id| ids.get(id)) {
                attrs.push_str(&format!(" id=\"{token}\""));
            }
            // HTML has no scope for "both"; the cell then carries none.
            match info.scope {
                Some(CellScope::Row) => attrs.push_str(" scope=\"row\""),
                Some(CellScope::Column) => attrs.push_str(" scope=\"col\""),
                Some(CellScope::Both) | None => {},
            }
            // `headers` names header cells of this table; one that is not
            // emitted here would dangle.
            let named: Vec<&str> = info
                .headers
                .iter()
                .filter_map(|h| ids.get(h).map(String::as_str))
                .collect();
            if !named.is_empty() {
                attrs.push_str(&format!(" headers=\"{}\"", named.join(" ")));
            }
        }
        attrs
    }

    /// The `id` of each tagged cell as an HTML id token (no whitespace or
    /// markup characters), in a namespace of its own so that it cannot meet
    /// the page anchors or another element's id. Two cell ids that become the
    /// same token keep the first.
    fn cell_id_tokens(table: &Table) -> std::collections::HashMap<String, String> {
        let mut out = std::collections::HashMap::new();
        let mut taken = std::collections::HashSet::new();
        let Some(tagged) = table.tagged.as_ref() else {
            return out;
        };
        for info in tagged.cells.iter().flatten() {
            let Some(id) = &info.id else { continue };
            let token: String = format!(
                "h-{}",
                id.chars()
                    .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-') {
                        c
                    } else {
                        '-'
                    })
                    .collect::<String>()
            );
            if taken.insert(token.clone()) {
                out.insert(id.clone(), token);
            }
        }
        out
    }

    /// Render a Table as an HTML table string.
    #[cfg(test)]
    fn render_table_html(table: &Table) -> String {
        let none = std::collections::HashMap::new();
        Self::render_table_html_aligned(table, &none, &super::RunLinks::default())
    }

    /// The table as HTML, each tagged cell with its `BlockAlign` /
    /// `InlineAlign` (from `cell_aligns`, by marked-content id) as its style.
    fn render_table_html_aligned(
        table: &Table,
        cell_aligns: &CellAligns,
        links: &super::RunLinks,
    ) -> String {
        // The tagged alignment of a cell, from the first of its runs that has one.
        let align_style = |cell: &crate::structure::table_extractor::TableCell| -> String {
            use crate::structure::layout_attributes::{BlockAlign, InlineAlign};
            let Some(&(block, inline, rtl, cell_box)) = cell
                .spans
                .iter()
                .find_map(|s| cell_aligns.get(&(cell_scope(&s.mcid_scope), s.mcid?)))
            else {
                return String::new();
            };
            let mut parts: Vec<String> = Vec::new();
            match inline {
                InlineAlign::Center => parts.push("text-align: center".into()),
                // End is the writing direction's end (Table 344).
                InlineAlign::End if rtl => parts.push("text-align: left".into()),
                InlineAlign::End => parts.push("text-align: right".into()),
                InlineAlign::Start => {},
            }
            match block {
                BlockAlign::Middle => parts.push("vertical-align: middle".into()),
                BlockAlign::After => parts.push("vertical-align: bottom".into()),
                BlockAlign::Before | BlockAlign::Justify => {},
            }
            // The cell's box (Tables 343-344): its border, padding and
            // background.
            if let Some(b) = cell_box {
                parts.extend(cell_box_css(&b, rtl));
            }
            if parts.is_empty() {
                String::new()
            } else {
                format!(" style=\"{}\"", parts.join("; "))
            }
        };
        if table.rows.is_empty() {
            return String::new();
        }
        let ids = Self::cell_id_tokens(table);

        // `/Summary` of a tagged table describes it (Table 349).
        let summary = table
            .tagged
            .as_ref()
            .and_then(|t| t.summary.as_deref())
            .map(|s| format!(" summary=\"{}\"", Self::escape_html(s)))
            .unwrap_or_default();
        let mut html = format!("<table{summary}>\n");

        // Determine header/body sections
        let has_header = table.has_header || table.rows.first().is_some_and(|r| r.is_header);
        let header_end = if has_header {
            table
                .rows
                .iter()
                .position(|r| !r.is_header)
                .unwrap_or(table.rows.len())
        } else {
            0
        };

        // Render header rows
        if header_end > 0 {
            html.push_str("<thead>\n");
            for (r, row) in table.rows[..header_end].iter().enumerate() {
                html.push_str("<tr>");
                for (c, cell) in row.cells.iter().enumerate() {
                    let attrs = Self::cell_attrs(table, r, c, &ids) + &align_style(cell);
                    let text = Self::render_cell_html_linked(cell, links);
                    html.push_str(&format!("<th{}>{}</th>", attrs, text));
                }
                html.push_str("</tr>\n");
            }
            html.push_str("</thead>\n");
        }

        // Render body rows
        let body_rows = &table.rows[header_end..];
        if !body_rows.is_empty() {
            html.push_str("<tbody>\n");
            for (r, row) in body_rows.iter().enumerate() {
                html.push_str("<tr>");
                for (c, cell) in row.cells.iter().enumerate() {
                    let attrs =
                        Self::cell_attrs(table, header_end + r, c, &ids) + &align_style(cell);
                    let text = Self::render_cell_html_linked(cell, links);
                    // A header cell of a tagged table heads its row or column
                    // wherever it sits.
                    let tag = if table.tagged.is_some() && cell.is_header {
                        "th"
                    } else {
                        "td"
                    };
                    html.push_str(&format!("<{tag}{attrs}>{text}</{tag}>"));
                }
                html.push_str("</tr>\n");
            }
            html.push_str("</tbody>\n");
        }

        html.push_str("</table>\n");
        html
    }
}

const LANG_MARK_OPEN: char = '\u{E000}';
const LANG_MARK_CLOSE: char = '\u{E001}';

/// Put the language and direction the runs of a block carry on the block's own
/// element (`<p>`, `<hN>`, `<li>`) as `lang` and `dir="rtl"`, and drop the
/// notes (see [`HtmlOutputConverter::with_language`]). A block whose runs
/// differ takes the mark of the run that covers most of its text. Text with no
/// note is in the document's own language and counts for no mark.
fn hoist_language_marks(html: &str, marks: &[(Option<String>, bool)]) -> String {
    if !html.contains([LANG_MARK_OPEN, LANG_MARK_CLOSE]) {
        return html.to_string();
    }
    let mut out = String::with_capacity(html.len());
    for line in html.split_inclusive('\n') {
        if !line.contains([LANG_MARK_OPEN, LANG_MARK_CLOSE]) {
            out.push_str(line);
            continue;
        }
        // Weigh each mark by the text that follows it up to the next mark or tag.
        let mut weights: Vec<(usize, usize)> = Vec::new();
        let mut plain = String::with_capacity(line.len());
        let mut rest = line;
        let mut current: Option<usize> = None;
        let mut unmarked = 0usize;
        loop {
            let Some(at) = rest.find(LANG_MARK_OPEN) else {
                let n = visible_len(rest);
                match current {
                    Some(m) => bump(&mut weights, m, n),
                    None => unmarked += n,
                }
                plain.push_str(&defuse_stray_delimiters(rest));
                break;
            };
            let n = visible_len(&rest[..at]);
            match current {
                Some(m) => bump(&mut weights, m, n),
                None => unmarked += n,
            }
            plain.push_str(&defuse_stray_delimiters(&rest[..at]));
            let after = &rest[at + LANG_MARK_OPEN.len_utf8()..];
            // A note is the opening delimiter, a number that indexes the
            // table, and the closing one; anything else is not a note.
            let note = after.find(LANG_MARK_CLOSE).and_then(|end| {
                let index = after[..end].parse::<usize>().ok()?;
                (index < marks.len() && after[..end].bytes().all(|b| b.is_ascii_digit()))
                    .then_some((index, end))
            });
            let Some((index, end)) = note else {
                plain.push_str("&#xE000;");
                rest = after;
                continue;
            };
            current = Some(index);
            rest = &after[end + LANG_MARK_CLOSE.len_utf8()..];
        }
        let best = weights.into_iter().max_by_key(|(_, n)| *n);
        let attrs = match best {
            Some((index, n)) if n >= unmarked => {
                let (lang, rtl) = &marks[index];
                let mut a = String::new();
                if let Some(lang) = lang {
                    a.push_str(&format!(" lang=\"{}\"", HtmlOutputConverter::escape_html(lang)));
                }
                if *rtl {
                    a.push_str(" dir=\"rtl\"");
                }
                a
            },
            _ => String::new(),
        };
        // The block element opens the line: `<p>`, `<h1>`..`<h6>` or `<li>`,
        // with attributes of its own (a paragraph's tagged layout) or none.
        let tag_end = ["<p", "<h1", "<h2", "<h3", "<h4", "<h5", "<h6", "<li"]
            .iter()
            .find(|t| {
                plain.starts_with(**t) && matches!(plain.as_bytes().get(t.len()), Some(b'>' | b' '))
            })
            .and_then(|_| plain.find('>'));
        match (tag_end, attrs.is_empty()) {
            (Some(end), false) => {
                out.push_str(&plain[..end]);
                out.push_str(&attrs);
                out.push_str(&plain[end..]);
            },
            _ => out.push_str(&plain),
        }
    }
    out
}

fn bump(weights: &mut Vec<(usize, usize)>, mark: usize, n: usize) {
    match weights.iter_mut().find(|(m, _)| *m == mark) {
        Some((_, w)) => *w += n,
        None => weights.push((mark, n)),
    }
}

/// A delimiter that is not part of a note, written as a character reference.
fn defuse_stray_delimiters(s: &str) -> std::borrow::Cow<'_, str> {
    if s.contains(LANG_MARK_CLOSE) {
        std::borrow::Cow::Owned(s.replace(LANG_MARK_CLOSE, "&#xE001;"))
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

/// The characters of `s` that are text, not tag markup.
fn visible_len(s: &str) -> usize {
    let mut in_tag = false;
    s.chars()
        .filter(|c| match c {
            '<' => {
                in_tag = true;
                false
            },
            '>' => {
                in_tag = false;
                false
            },
            _ => !in_tag && !c.is_whitespace(),
        })
        .count()
}

/// The entries of a table of contents as list items: a top-level paragraph is
/// one item; any other top-level block (a table, a list, a heading) is kept
/// whole inside an item of its own, so the list holds only items.
fn toc_html_items(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body.trim_start();
    while !rest.is_empty() {
        let end = if let Some(after) = rest.strip_prefix('<') {
            let name_end = after
                .find(|c: char| !c.is_ascii_alphanumeric())
                .unwrap_or(after.len());
            let name = &after[..name_end];
            let open = format!("<{name}");
            let close = format!("</{name}>");
            let mut depth = 0usize;
            let mut at = 0usize;
            let mut end = rest.len();
            while at < rest.len() {
                if rest[at..].starts_with(&close) {
                    depth = depth.saturating_sub(1);
                    at += close.len();
                    if depth == 0 {
                        end = at;
                        break;
                    }
                } else if rest[at..].starts_with(&open)
                    && rest[at + open.len()..]
                        .chars()
                        .next()
                        .is_some_and(|c| c == '>' || c.is_whitespace())
                {
                    depth += 1;
                    at += open.len();
                } else {
                    at += rest[at..].chars().next().map_or(1, char::len_utf8);
                }
            }
            end
        } else {
            rest.find('<').unwrap_or(rest.len())
        };
        let block = &rest[..end];
        match super::strip_paragraph_open(block).and_then(|b| b.strip_suffix("</p>")) {
            // The paragraph's language and direction belong to the entry.
            Some(inner) => {
                let open = &block[..block.len() - inner.len() - "</p>".len()];
                let keep: String = ["lang=\"", "dir=\""]
                    .iter()
                    .filter_map(|key| {
                        let at = open.find(key)?;
                        let value_end = open[at + key.len()..].find('"')?;
                        Some(format!(" {}", &open[at..at + key.len() + value_end + 1]))
                    })
                    .collect();
                out.push_str(&format!("<li{keep}>{inner}</li>\n"))
            },
            None if block.trim().is_empty() => {},
            None => out.push_str(&format!("<li>{block}</li>\n")),
        }
        rest = rest[end..].trim_start();
    }
    out
}

/// Give each paragraph, heading and list item whose text is right-to-left
/// its direction.
///
/// A browser lays out a block with no `dir` left-to-right, so a Hebrew or
/// Arabic paragraph collapsed to the left margin and a line-final full stop
/// landed at the wrong end. The block's direction is its first strong
/// character's (UAX #9, rule P2); a left-to-right block is left as it was.
fn mark_rtl_blocks(html: &str) -> String {
    const BLOCKS: [&str; 8] = ["p", "li", "h1", "h2", "h3", "h4", "h5", "h6"];
    if !crate::text::bidi::looks_rtl(html) {
        return html.to_string();
    }
    let mut out = String::with_capacity(html.len() + 64);
    let mut rest = html;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        rest = &rest[open..];
        let tag = BLOCKS
            .iter()
            .find(|t| rest[1..].starts_with(&format!("{t}>")));
        let Some(tag) = tag else {
            out.push('<');
            rest = &rest[1..];
            continue;
        };
        let open_len = tag.len() + 2;
        let close = format!("</{tag}>");
        let body_end = rest.find(&close).unwrap_or(rest.len());
        let body = &rest[open_len..body_end];
        let text: String = {
            let mut t = String::with_capacity(body.len());
            let mut in_tag = false;
            for c in body.chars() {
                match c {
                    '<' => in_tag = true,
                    '>' => in_tag = false,
                    _ if !in_tag => t.push(c),
                    _ => {},
                }
            }
            t
        };
        if crate::text::bidi::paragraph_is_rtl(&text) {
            out.push_str(&format!("<{tag} dir=\"rtl\">"));
        } else {
            out.push_str(&rest[..open_len]);
        }
        rest = &rest[open_len..];
    }
    out.push_str(rest);
    out
}

/// A tagged table cell's `BlockAlign` and `InlineAlign` (§14.8.5.4.3), and
/// whether its text is right to left, by the marked-content id of its text.
type CellAligns = std::collections::HashMap<
    (Option<crate::structure::McidScope>, u32),
    (
        crate::structure::layout_attributes::BlockAlign,
        crate::structure::layout_attributes::InlineAlign,
        bool,
        Option<crate::structure::CellBox>,
    ),
>;

/// A tagged cell's box as CSS (Tables 343-344): each edge's border (style,
/// thickness, colour; `None`, `Hidden` or a zero thickness is no border) and
/// padding, by edge (before, after, start, end: top, bottom, then left and
/// right as the writing direction runs), in shorthand when all four agree;
/// then its background.
pub(crate) fn cell_box_css(b: &crate::structure::CellBox, rtl: bool) -> Vec<String> {
    let rgb = |[r, g, bl]: [f32; 3]| {
        let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        format!("rgb({}, {}, {})", c(r), c(g), c(bl))
    };
    let pt = |v: f32| (v * 100.0).round() / 100.0;
    let edge = |e: usize| -> Option<String> {
        let style = b.border[e]?;
        let width = b.border_thickness[e].unwrap_or(1.0);
        if style == crate::structure::TableBorder::None || width.is_nan() || width <= 0.0 {
            return Some("none".into());
        }
        let colour = b.border_color[e].map_or(String::new(), |c| format!(" {}", rgb(c)));
        Some(format!("{}pt {}{colour}", pt(width), style.css()))
    };
    // CSS sides for before, after, start, end.
    let sides = if rtl {
        ["top", "bottom", "right", "left"]
    } else {
        ["top", "bottom", "left", "right"]
    };
    let mut out = Vec::new();
    let edges: Vec<Option<String>> = (0..4).map(edge).collect();
    if edges.iter().all(|e| e.is_some() && *e == edges[0]) {
        out.push(format!("border: {}", edges[0].as_deref().unwrap_or("none")));
    } else {
        for (e, css) in edges.iter().enumerate() {
            if let Some(css) = css {
                out.push(format!("border-{}: {css}", sides[e]));
            }
        }
    }
    let pad = b.padding.map(|p| p.filter(|v| v.is_finite() && *v > 0.0));
    if pad.iter().any(Option::is_some) {
        if pad.iter().all(|p| *p == pad[0]) {
            out.push(format!("padding: {}pt", pt(pad[0].unwrap_or(0.0))));
        } else {
            // CSS order: top, right, bottom, left.
            let v = |e: usize| pt(pad[e].unwrap_or(0.0));
            let (left, right) = if rtl { (v(3), v(2)) } else { (v(2), v(3)) };
            out.push(format!("padding: {}pt {right}pt {}pt {left}pt", v(0), v(1)));
        }
    }
    if let Some(c) = b.background {
        out.push(format!("background-color: {}", rgb(c)));
    }
    out
}

/// The scope part of a `CellAligns` key: the page's own content is one
/// scope (whether a run states it or not); a form's or pattern's is its own.
fn cell_scope(scope: &Option<crate::structure::McidScope>) -> Option<crate::structure::McidScope> {
    match scope {
        None | Some(crate::structure::McidScope::Page(_)) => None,
        other => other.clone(),
    }
}

/// The tagged layout of a paragraph (§14.8.5.4.3, Table 344), from the run
/// that opened it: its `TextAlign` (with whether it is right to left) and its
/// indents.
#[derive(Debug, Clone, Copy, Default)]
struct ParagraphLayout {
    align: Option<(crate::structure::layout_attributes::TextAlign, bool)>,
    start_indent: f32,
    end_indent: f32,
    text_indent: f32,
}

impl ParagraphLayout {
    fn of(span: &OrderedTextSpan) -> Self {
        Self {
            align: span.layout.text_align.map(|a| (a, span.rtl)),
            start_indent: span.layout.start_indent,
            end_indent: span.layout.end_indent,
            text_indent: span.layout.text_indent,
        }
    }
}

/// The `style` attribute of a paragraph with its tagged layout: the
/// alignment (nothing for `Start` or none; `End` is the right edge of
/// left-to-right text and the left edge of right-to-left text), then the
/// indents as logical margins (Start and End follow the
/// writing direction, as `margin-inline-*` does) and the first-line indent.
fn paragraph_style(layout: ParagraphLayout) -> String {
    use crate::structure::layout_attributes::TextAlign;
    let mut parts: Vec<String> = Vec::new();
    match layout.align {
        Some((TextAlign::Center, _)) => parts.push("text-align: center".into()),
        Some((TextAlign::End, false)) => parts.push("text-align: right".into()),
        Some((TextAlign::End, true)) => parts.push("text-align: left".into()),
        Some((TextAlign::Justify, _)) => parts.push("text-align: justify".into()),
        _ => {},
    }
    let length = |v: f32| {
        let v = (v * 100.0).round() / 100.0;
        format!("{v}pt")
    };
    if layout.start_indent != 0.0 {
        parts.push(format!("margin-inline-start: {}", length(layout.start_indent)));
    }
    if layout.end_indent != 0.0 {
        parts.push(format!("margin-inline-end: {}", length(layout.end_indent)));
    }
    if layout.text_indent != 0.0 {
        parts.push(format!("text-indent: {}", length(layout.text_indent)));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" style=\"{}\"", parts.join("; "))
    }
}

/// The CSS a run's font caps call for (§14.8.2.4.3, Table 332: an HTML
/// conversion's `FontVariant` is `SmallCaps` when the `SmallCap` flag is set).
pub(crate) fn caps_style(caps: crate::layout::FontCaps, text: &str) -> Option<&'static str> {
    // Small caps change only lowercase letters: a run of capitals, digits or
    // punctuation looks the same either way. The `AllCap` flag gets no style:
    // Table 332 gives it no conversion, and producers set it on faces that
    // draw lowercase letters, where `uppercase` would claim capitals the page
    // does not show. It stays on the span as data.
    (caps == crate::layout::FontCaps::SmallCap && text.chars().any(char::is_lowercase))
        .then_some("font-variant: small-caps")
}

/// The widest gap, in ems of the larger run, between two runs read as
/// neighbours on one line; past it they stand in different columns.
const LINE_NEIGHBOUR_GAP_EM: f32 = 3.0;

/// Whether runs `a` and `b` are neighbours on one line: both upright, their
/// boxes overlapping vertically by half the shorter box at least, whatever
/// their sizes or baselines, and no wider than a few ems apart, so a run on
/// the same baseline in another column is not on the line. A rotated run's
/// box is not drawn along a page line, so it is on none.
fn share_a_line(a: &crate::layout::TextSpan, b: &crate::layout::TextSpan) -> bool {
    if a.rotation_degrees.abs() > 0.5 || b.rotation_degrees.abs() > 0.5 {
        return false;
    }
    let size = a.font_size.max(b.font_size).max(1.0);
    let (a, b) = (&a.bbox, &b.bbox);
    let (a_top, b_top) = (a.y + a.height.max(0.0), b.y + b.height.max(0.0));
    let overlap = a_top.min(b_top) - a.y.max(b.y);
    let gap = a.x.max(b.x) - (a.x + a.width.max(0.0)).min(b.x + b.width.max(0.0));
    overlap >= 0.5 * a.height.min(b.height).max(0.0) && gap <= LINE_NEIGHBOUR_GAP_EM * size
}

/// The nearest run before `idx` in `spans` that holds anything but space.
fn previous_inked(spans: &[&OrderedTextSpan], idx: usize) -> Option<usize> {
    (0..idx.min(spans.len()))
        .rev()
        .find(|&j| !spans[j].span.text.trim().is_empty())
}

/// Whether the run at `idx` of `spans` opens its line: the run read before
/// it, if any, is on another line. Direction-free, so it holds for a line
/// read right to left as for one read left to right.
fn opens_its_line(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    let Some(span) = spans.get(idx) else {
        return false;
    };
    previous_inked(spans, idx).is_none_or(|j| !share_a_line(&spans[j].span, &span.span))
}

/// Whether the run at `idx` of `spans` is a list's marker alone, a bullet in
/// its own font or a dash, that opens its line and marks what follows on it.
/// A mark of any other kind (a quotation mark, `§`, a bracket) opens a
/// heading as any text does.
fn is_a_marker_opening_a_line(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    let Some(s) = spans.get(idx) else {
        return false;
    };
    (super::span_is_bullet(&s.span) || super::is_dash_marker(&s.span.text))
        && opens_its_line(spans, idx)
        && spans[idx + 1..]
            .iter()
            .find(|n| !n.span.text.trim().is_empty())
            .is_some_and(|n| share_a_line(&s.span, &n.span))
}

/// Whether the run at `idx` of `spans` is opened by a bullet: the run read
/// just before it is a bullet glyph alone, in its own font, or a dash alone
/// (a second-level item's marker), on the run's line, and it opens the line.
fn follows_its_bullet(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    let Some(span) = spans.get(idx) else {
        return false;
    };
    previous_inked(spans, idx).is_some_and(|j| {
        (super::span_is_bullet(&spans[j].span) || super::is_dash_marker(&spans[j].span.text))
            && share_a_line(&spans[j].span, &span.span)
            && opens_its_line(spans, j)
    })
}

/// `text` with the subscript and superscript forms of digits and signs
/// (U+2070–U+209C, `¹ ² ³`) written as the plain characters, for a run the
/// markup itself lowers or raises.
fn plain_script_chars(text: &str) -> std::borrow::Cow<'_, str> {
    let plain = |c: char| -> Option<char> {
        Some(match c {
            '\u{2080}'..='\u{2089}' => char::from_digit(c as u32 - 0x2080, 10)?,
            '\u{2070}' => '0',
            '\u{00B9}' => '1',
            '\u{00B2}' => '2',
            '\u{00B3}' => '3',
            '\u{2074}'..='\u{2079}' => char::from_digit(c as u32 - 0x2070, 10)?,
            '\u{208A}' | '\u{207A}' => '+',
            '\u{208B}' | '\u{207B}' => '-',
            '\u{208C}' | '\u{207C}' => '=',
            '\u{208D}' | '\u{207D}' => '(',
            '\u{208E}' | '\u{207E}' => ')',
            '\u{2071}' => 'i',
            '\u{207F}' => 'n',
            '\u{2090}' => 'a',
            '\u{2091}' => 'e',
            '\u{2092}' => 'o',
            '\u{2093}' => 'x',
            '\u{2094}' => '\u{0259}',
            '\u{2095}' => 'h',
            '\u{2096}' => 'k',
            '\u{2097}' => 'l',
            '\u{2098}' => 'm',
            '\u{2099}' => 'n',
            '\u{209A}' => 'p',
            '\u{209B}' => 's',
            '\u{209C}' => 't',
            _ => return None,
        })
    };
    if text.chars().any(|c| plain(c).is_some()) {
        text.chars()
            .map(|c| plain(c).unwrap_or(c))
            .collect::<String>()
            .into()
    } else {
        text.into()
    }
}

#[cfg(test)]
mod plain_script_chars_tests {
    use super::plain_script_chars;

    /// A digit written as a subscript character goes into `<sub>` plain.
    #[test]
    fn test_a_script_digit_in_script_markup_is_written_plain() {
        assert_eq!(plain_script_chars("\u{2081}\u{2082}"), "12");
        assert_eq!(plain_script_chars("\u{00B2}"), "2");
        assert_eq!(plain_script_chars("i\u{208B}1"), "i-1");
        assert_eq!(plain_script_chars("\u{2099}\u{209C}"), "nt");
        assert_eq!(plain_script_chars("max"), "max");
    }
}

/// `html` with `f` applied to everything outside its `<pre>` elements. A
/// preformatted block is the page's text as drawn, line for line (HTML
/// §4.4.3): a line of code that ends in a hyphen is no wrapped word, and
/// joining it to the next line took the hyphen out of an identifier
/// (`get-day-` / `count))` read `get-daycount))`).
fn outside_preformatted(html: &str, f: impl Fn(&str) -> String) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(open) = rest.find("<pre") {
        // An element left open is preformatted to the end: no line of it is
        // joined to another.
        let Some(close) = rest[open..]
            .find("</pre>")
            .map(|c| open + c + "</pre>".len())
        else {
            out.push_str(&f(&rest[..open]));
            out.push_str(&rest[open..]);
            return out;
        };
        out.push_str(&f(&rest[..open]));
        out.push_str(&rest[open..close]);
        rest = &rest[close..];
    }
    out.push_str(&f(rest));
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_a_styled_paragraph_in_a_contents_list_is_one_item() {
        assert_eq!(
            super::toc_html_items(
                "<p style=\"text-indent: -36pt\"><a href=\"#p9\">Entry</a></p>\n"
            ),
            "<li><a href=\"#p9\">Entry</a></li>\n"
        );
        assert_eq!(super::super::strip_paragraph_open("<p lang=\"de\">x</p>"), Some("x</p>"));
        assert_eq!(
            super::toc_html_items("<p lang=\"de\" style=\"text-indent: 1pt\">Eintrag</p>\n"),
            "<li lang=\"de\">Eintrag</li>\n"
        );
        assert_eq!(super::super::strip_paragraph_open("<pre>x"), None);
    }

    #[test]
    fn test_a_paragraphs_style_carries_its_alignment_and_indents() {
        use crate::structure::layout_attributes::TextAlign;
        assert_eq!(paragraph_style(ParagraphLayout::default()), "");
        let layout = ParagraphLayout {
            align: Some((TextAlign::End, true)),
            start_indent: 36.0,
            end_indent: 0.0,
            text_indent: -12.5,
        };
        assert_eq!(
            paragraph_style(layout),
            " style=\"text-align: left; margin-inline-start: 36pt; text-indent: -12.5pt\""
        );
        assert_eq!(cell_scope(&Some(crate::structure::McidScope::Page(3))), None);
    }

    fn tagged_table(cells: Vec<(&str, bool, Option<&str>, Vec<&str>)>) -> Table {
        use crate::structure::table_extractor::{
            CellScope, TableCell, TableRow, TaggedCellInfo, TaggedTableInfo,
        };
        let mut row = TableRow::new(false);
        let mut infos = Vec::new();
        for (text, header, id, headers) in cells {
            row.cells.push(TableCell::new(text.to_string(), header));
            infos.push(TaggedCellInfo {
                scope: header.then_some(CellScope::Column),
                headers: headers.into_iter().map(String::from).collect(),
                id: id.map(String::from),
            });
        }
        let mut t = Table::new();
        t.rows.push(row);
        t.col_count = infos.len();
        t.tagged = Some(TaggedTableInfo {
            summary: None,
            cells: vec![infos],
        });
        t
    }

    #[test]
    fn cell_ids_are_html_id_tokens_in_their_own_namespace() {
        let html = HtmlOutputConverter::render_table_html(&tagged_table(vec![
            ("a", true, Some("page-3"), vec![]),
            ("b", true, Some("two words"), vec![]),
            ("c", true, Some("q\"<x>'"), vec![]),
        ]));
        assert!(html.contains("id=\"h-page-3\""), "{html}");
        assert!(html.contains("id=\"h-two-words\""), "{html}");
        assert!(html.contains("id=\"h-q--x--\""), "{html}");
        assert!(!html.contains("id=\"page-3\""), "{html}");
        assert!(!html.contains("\"two words\"") && !html.contains("<x>"), "{html}");
    }

    #[test]
    fn headers_name_only_ids_the_same_table_emits() {
        let html = HtmlOutputConverter::render_table_html(&tagged_table(vec![
            ("h", true, Some("a b"), vec![]),
            ("v", false, None, vec!["a b", "missing"]),
        ]));
        assert!(html.contains("headers=\"h-a-b\""), "{html}");
        assert!(!html.contains("missing"), "{html}");
        let none = HtmlOutputConverter::render_table_html(&tagged_table(vec![(
            "v",
            false,
            None,
            vec!["nowhere"],
        )]));
        assert!(!none.contains("headers="), "{none}");
    }

    #[test]
    fn language_notes_go_on_the_block_and_never_wrap_a_run() {
        let marks = vec![(Some("de".to_string()), false), (None, true)];
        let note = |i: usize| format!("{LANG_MARK_OPEN}{i}{LANG_MARK_CLOSE}");
        let html =
            format!("<p>{}Hallo Welt</p>\n<p>plain</p>\n<h1>{}Titel</h1>\n", note(0), note(0));
        assert_eq!(
            hoist_language_marks(&html, &marks),
            "<p lang=\"de\">Hallo Welt</p>\n<p>plain</p>\n<h1 lang=\"de\">Titel</h1>\n"
        );
        // Mostly unmarked text keeps the document's language.
        let mixed = format!("<p>long text of the document {}de</p>\n", note(0));
        assert_eq!(hoist_language_marks(&mixed, &marks), "<p>long text of the document de</p>\n");
        let rtl = format!("<li>{}x</li>\n", note(1));
        assert_eq!(hoist_language_marks(&rtl, &marks), "<li dir=\"rtl\">x</li>\n");
    }

    #[test]
    fn anything_that_is_not_a_note_is_text() {
        let marks = vec![(Some("de".to_string()), false)];
        // An index the table does not hold, a non-number, a missing close, a
        // lone close: all are text, written as character references.
        for stray in [
            format!("{LANG_MARK_OPEN}7{LANG_MARK_CLOSE}"),
            format!("{LANG_MARK_OPEN}x{LANG_MARK_CLOSE}"),
            format!("{LANG_MARK_OPEN}+0{LANG_MARK_CLOSE}"),
            format!("{LANG_MARK_OPEN}0"),
            LANG_MARK_CLOSE.to_string(),
        ] {
            let out = hoist_language_marks(&format!("<p>{stray}z</p>\n"), &marks);
            assert!(!out.contains(LANG_MARK_OPEN) && !out.contains(LANG_MARK_CLOSE), "{out:?}");
            assert!(!out.contains("lang="), "{out:?}");
            assert!(out.ends_with("z</p>\n"), "{out:?}");
        }
    }

    #[test]
    fn text_with_the_delimiters_is_written_as_character_references() {
        assert_eq!(HtmlOutputConverter::escape_html("a\u{E000}0\u{E001}b"), "a&#xE000;0&#xE001;b");
    }

    #[test]
    fn toc_html_items_wrap_paragraphs_and_keep_other_blocks_whole() {
        let body = "<p>Chapter One 1</p>\n<table>\n<tr><td>a</td></tr>\n</table>\n<ul>\n<li>x</li>\n</ul>\n<p>Two</p>\n";
        assert_eq!(
            super::toc_html_items(body),
            "<li>Chapter One 1</li>\n<li><table>\n<tr><td>a</td></tr>\n</table></li>\n<li><ul>\n<li>x</li>\n</ul></li>\n<li>Two</li>\n"
        );
    }

    /// A marker position that is not a number is top level and ends the run;
    /// the markers after it are nested by the ones that follow them.
    #[test]
    fn test_list_items_with_a_non_finite_marker_position_stay_top_level() {
        let item = |x: f32, y: f32, text: &str| {
            format!("{}<li>{text}</li>\n", item_marker_tag((x, y, 12.0, false, y, false)))
        };
        let body = [
            item(72.0, 700.0, "a"),
            item(f32::NAN, 686.0, "b"),
            item(72.0, 672.0, "c"),
            item(90.0, 658.0, "d"),
        ]
        .concat();
        assert_eq!(
            nest_list_items("ul", &body),
            "<li>a</li>\n<li>b</li>\n<li>c\n<ul>\n<li>d</li>\n</ul>\n</li>\n"
        );
    }

    /// Items a paragraph apart are separate lists: the second is not nested
    /// in the first however far right it stands.
    #[test]
    fn test_list_items_far_apart_are_not_nested() {
        let item = |x: f32, y: f32, text: &str| {
            format!("{}<li>{text}</li>\n", item_marker_tag((x, y, 12.0, false, y, false)))
        };
        let body = [item(72.0, 700.0, "a"), item(90.0, 500.0, "b")].concat();
        assert_eq!(nest_list_items("ul", &body), "<li>a</li>\n<li>b</li>\n");
    }

    /// The HTML converter gates heading promotion through its own predicate,
    /// so the sentence-fragment rule has to be asserted there too — the two
    /// formats must agree on what is a heading.
    #[test]
    fn test_mid_sentence_fragment_is_not_promoted_to_a_heading() {
        for fragment in ["palaces league.", "and the meeting closed early."] {
            assert!(
                HtmlOutputConverter::looks_like_non_heading(fragment),
                "{fragment:?} is a sentence fragment, not a heading"
            );
        }
        for heading in [
            "Spring Equinox Gathering",
            "Materials and Methods",
            "Doctor Who",
        ] {
            assert!(
                !HtmlOutputConverter::looks_like_non_heading(heading),
                "{heading:?} is a heading and must still promote"
            );
        }
    }

    use super::*;

    /// Bold and link markup is read through, italics are kept: a bold or
    /// linked contents entry ends in its number, an italic line in its own
    /// last word.
    #[test]
    fn test_markup_is_read_through_but_italics_are_kept() {
        assert_eq!(
            without_tags_but_italics("<strong>Scope</strong> ..... <a href=\"#p\">4</a>"),
            "Scope ..... 4"
        );
        assert_eq!(without_tags_but_italics("<em>we waited... I</em>"), "<em>we waited... I</em>");
        assert!(!crate::pipeline::converters::ends_with_a_leader(&without_tags_but_italics(
            "<em>we waited... I</em>"
        )));
    }

    /// A section number of one part and a full stop, then a capitalised title,
    /// is a numbered title; a value (`4.2 days`, `3.6 MHz`), a lowercase
    /// continuation and a number with no full stop are not.
    #[test]
    fn test_a_single_part_section_number_then_a_title_is_a_numbered_title() {
        let yes = |t: &str| HtmlOutputConverter::is_a_numbered_title(t);
        assert!(yes("1. Introduction"));
        assert!(yes("12. Related Work"));
        assert!(!yes("4.2 days"));
        assert!(!yes("3.6 MHz"));
        assert!(!yes("1. and then some more words follow here"));
        assert!(!yes("1 Introduction"));
        assert!(!yes("123. Introduction"));
        assert!(!yes("1."));
    }

    #[test]
    fn test_a_section_number_numbers_the_title_beside_it() {
        let with_width = |text: &str, x: f32, w: f32| {
            let mut s = make_span(text, x, 700.0, 14.0, FontWeight::Bold);
            s.span.bbox.width = w;
            s
        };
        let title = with_width("Introduction", 90.0, 90.0);
        for number in ["1", "2.1", "3.4.2.", "A.1"] {
            assert!(numbers_the_title(&with_width(number, 72.0, 12.0), &title, true), "{number}");
        }
        // Not a section number, too far, another size, another weight.
        assert!(!numbers_the_title(&with_width("12a", 72.0, 12.0), &title, true));
        assert!(!numbers_the_title(&with_width("1999", 72.0, 12.0), &title, true));
        assert!(!numbers_the_title(&with_width("7", 20.0, 8.0), &title, true));
        let small = make_span("1", 72.0, 700.0, 9.0, FontWeight::Bold);
        assert!(!numbers_the_title(&small, &title, true));
        assert!(!numbers_the_title(&with_width("1", 72.0, 12.0), &title, false));
    }

    /// A section number in any script's digits, or led by a capital of any
    /// cased script, numbers the title beside it.
    #[test]
    fn test_a_section_number_in_any_script_numbers_the_title() {
        let with_width = |text: &str, x: f32, w: f32| {
            let mut s = make_span(text, x, 700.0, 14.0, FontWeight::Bold);
            s.span.bbox.width = w;
            s
        };
        let title = with_width("Введение", 90.0, 90.0);
        for number in ["٢", "٢.١", "२.१", "２.１", "Б.1"] {
            assert!(numbers_the_title(&with_width(number, 72.0, 12.0), &title, true), "{number}");
        }
        assert!(!numbers_the_title(&with_width("१९९९", 72.0, 12.0), &title, true));
    }

    #[test]
    fn test_adjacent_decorations_of_one_tag_join() {
        assert_eq!(
            coalesce_adjacent_decorations("<mark>a</mark><mark>b</mark> <mark>c</mark>"),
            "<mark>ab c</mark>"
        );
        assert_eq!(coalesce_adjacent_decorations("<u>a</u><s>b</s>"), "<u>a</u><s>b</s>");
    }

    #[test]
    fn test_a_wrap_is_judged_before_a_decorations_closing_tag() {
        let line = "<mark>com-</mark>";
        assert_eq!(&line[..line.len() - trailing_inline_close_len(line)], "<mark>com-");
    }
    use crate::geometry::Rect;
    use crate::layout::{Color, TextSpan};
    use crate::pipeline::converters::span_in_table;

    fn make_span(
        text: &str,
        x: f32,
        y: f32,
        font_size: f32,
        weight: FontWeight,
    ) -> OrderedTextSpan {
        OrderedTextSpan::new(
            TextSpan {
                provenance: None,
                snap_shift: 0.0,
                drawn_parts: Vec::new(),
                text_rise: 0.0,
                artifact_type: None,
                text: text.to_string(),
                bbox: Rect::new(x, y, 50.0, font_size),
                font_name: "Test".to_string(),
                font_size,
                font_weight: weight,
                is_italic: false,
                is_monospace: false,
                color: Color::black(),
                mcid: None,
                mcid_scope: None,
                sequence: 0,
                bdc_seq: 0,
                offset_semantic: false,
                split_boundary_before: false,
                char_spacing: 0.0,
                word_spacing: 0.0,
                horizontal_scaling: 100.0,
                primary_detected: false,
                char_widths: vec![],
                char_x_offsets: Vec::new(),
                heading_level: None,
                rotation_degrees: 0.0,
                bidi_settled: false,
                wmode: 0,
                rtl_draw_logical: false,
                visual_order: false,
                mirrored: false,
                page_rotation_applied: 0,
                render_mode: 0,
                replacement_text: false,
                caps: Default::default(),
                clipped: false,
                font_key: 0,
            },
            0,
        )
    }

    #[test]
    fn test_empty_spans() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let result = converter.convert(&[], &config).unwrap();
        assert_eq!(result, "");
    }

    #[test]
    fn test_single_paragraph() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![make_span(
            "Hello world",
            0.0,
            100.0,
            12.0,
            FontWeight::Normal,
        )];
        let result = converter.convert(&spans, &config).unwrap();
        assert_eq!(result, "<p>Hello world</p>\n");
    }

    #[test]
    fn test_bold_text() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![make_span("Bold", 0.0, 100.0, 12.0, FontWeight::Bold)];
        let result = converter.convert(&spans, &config).unwrap();
        assert_eq!(result, "<p><strong>Bold</strong></p>\n");
    }

    #[test]
    fn test_html_escaping() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![make_span(
            "<script>alert('XSS')</script>",
            0.0,
            100.0,
            12.0,
            FontWeight::Normal,
        )];
        let result = converter.convert(&spans, &config).unwrap();
        assert!(result.contains("&lt;script&gt;"));
        assert!(!result.contains("<script>"));
    }

    // ============================================================================
    // render_table_html() tests
    // ============================================================================

    use crate::structure::table_extractor::{TableCell, TableRow};

    #[test]
    fn test_render_table_html_empty() {
        let table = Table::new();
        let result = HtmlOutputConverter::render_table_html(&table);
        assert_eq!(result, "");
    }

    #[test]
    fn test_render_table_html_basic() {
        let mut table = Table::new();
        table.has_header = true;

        let mut header = TableRow::new(true);
        header.add_cell(TableCell::new("Name".to_string(), true));
        header.add_cell(TableCell::new("Age".to_string(), true));
        table.add_row(header);

        let mut data = TableRow::new(false);
        data.add_cell(TableCell::new("Alice".to_string(), false));
        data.add_cell(TableCell::new("30".to_string(), false));
        table.add_row(data);

        let result = HtmlOutputConverter::render_table_html(&table);
        assert!(result.contains("<table>"));
        assert!(result.contains("</table>"));
        assert!(result.contains("<thead>"));
        assert!(result.contains("</thead>"));
        assert!(result.contains("<tbody>"));
        assert!(result.contains("</tbody>"));
        assert!(result.contains("<th>Name</th>"));
        assert!(result.contains("<th>Age</th>"));
        assert!(result.contains("<td>Alice</td>"));
        assert!(result.contains("<td>30</td>"));
    }

    #[test]
    fn test_render_table_html_no_header() {
        let mut table = Table::new();

        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new("A".to_string(), false));
        table.add_row(row);

        let result = HtmlOutputConverter::render_table_html(&table);
        assert!(result.contains("<table>"));
        assert!(!result.contains("<thead>"), "Should not have thead when no header");
        assert!(result.contains("<tbody>"));
        assert!(result.contains("<td>A</td>"));
    }

    #[test]
    fn test_render_table_html_colspan() {
        let mut table = Table::new();
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new("Wide".to_string(), false).with_colspan(3));
        table.add_row(row);

        let result = HtmlOutputConverter::render_table_html(&table);
        assert!(result.contains("colspan=\"3\""), "Should have colspan attribute: {}", result);
    }

    #[test]
    fn test_render_table_html_rowspan() {
        let mut table = Table::new();
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new("Tall".to_string(), false).with_rowspan(2));
        table.add_row(row);

        let result = HtmlOutputConverter::render_table_html(&table);
        assert!(result.contains("rowspan=\"2\""), "Should have rowspan attribute: {}", result);
    }

    #[test]
    fn test_render_table_html_escapes_content() {
        let mut table = Table::new();
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new("<b>bold</b>".to_string(), false));
        row.add_cell(TableCell::new("A & B".to_string(), false));
        table.add_row(row);

        let result = HtmlOutputConverter::render_table_html(&table);
        assert!(result.contains("&lt;b&gt;bold&lt;/b&gt;"), "HTML should be escaped: {}", result);
        assert!(result.contains("A &amp; B"), "Ampersand should be escaped: {}", result);
        assert!(!result.contains("<b>bold</b>"), "Raw HTML should not appear");
    }

    #[test]
    fn test_render_table_html_all_header_rows() {
        let mut table = Table::new();
        table.has_header = true;

        let mut h1 = TableRow::new(true);
        h1.add_cell(TableCell::new("H1".to_string(), true));
        table.add_row(h1);

        let mut h2 = TableRow::new(true);
        h2.add_cell(TableCell::new("H2".to_string(), true));
        table.add_row(h2);

        let result = HtmlOutputConverter::render_table_html(&table);
        assert!(result.contains("<thead>"));
        assert!(result.contains("<th>H1</th>"));
        assert!(result.contains("<th>H2</th>"));
        // No tbody when all rows are headers
        assert!(!result.contains("<tbody>"));
    }

    // ============================================================================
    // convert_with_tables() tests
    // ============================================================================

    #[test]
    fn test_convert_with_tables_renders_html_table() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();

        let mut table = Table::new();
        table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
        table.has_header = true;

        let mut header = TableRow::new(true);
        header.add_cell(TableCell::new("X".to_string(), true));
        table.add_row(header);

        let mut data = TableRow::new(false);
        data.add_cell(TableCell::new("Y".to_string(), false));
        table.add_row(data);

        let result = converter
            .convert_with_tables(&[], &[table], &config)
            .unwrap();

        assert!(result.contains("<table>"), "Should contain HTML table: {}", result);
        assert!(result.contains("<th>X</th>"));
        assert!(result.contains("<td>Y</td>"));
    }

    #[test]
    fn test_convert_with_tables_mixed_content() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();

        let mut span_before = make_span("Intro", 10.0, 200.0, 12.0, FontWeight::Normal);
        span_before.reading_order = 0;

        let mut span_in_table = make_span("Inside", 50.0, 70.0, 12.0, FontWeight::Normal);
        span_in_table.reading_order = 1;

        let mut table = Table::new();
        table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new("Cell".to_string(), false));
        table.add_row(row);

        let result = converter
            .convert_with_tables(&[span_before, span_in_table], &[table], &config)
            .unwrap();

        assert!(result.contains("<p>Intro</p>"), "Should contain paragraph: {}", result);
        assert!(result.contains("<table>"), "Should contain table: {}", result);
        // The span lies in the table's region but the table renders only
        // "Cell", so nothing re-emits "Inside". Dropping it here is the loss
        // this converter used to suffer and markdown never did: suppression is
        // only safe when the table actually renders the text it claimed.
        assert!(
            result.contains("Inside"),
            "a claimed span the table does not render must survive: {}",
            result
        );
    }

    /// The other direction, so recovery cannot pass by emitting everything: a
    /// span the table DOES render stays suppressed.
    #[test]
    fn test_convert_with_tables_suppresses_a_span_the_table_renders() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();

        let mut span_in_table = make_span("Cell", 50.0, 70.0, 12.0, FontWeight::Normal);
        span_in_table.reading_order = 0;

        let mut table = Table::new();
        table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new("Cell".to_string(), false));
        table.add_row(row);

        let result = converter
            .convert_with_tables(&[span_in_table], &[table], &config)
            .unwrap();

        assert_eq!(
            result.matches("Cell").count(),
            1,
            "the table renders this span, so it must not also appear as prose: {}",
            result
        );
    }

    #[test]
    fn test_convert_with_tables_no_tables_same_as_convert() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![make_span("Hello", 0.0, 100.0, 12.0, FontWeight::Normal)];

        let result_convert = converter.convert(&spans, &config).unwrap();
        let result_with_tables = converter.convert_with_tables(&spans, &[], &config).unwrap();

        assert_eq!(result_convert, result_with_tables);
    }

    #[test]
    fn test_heading_not_assigned_to_non_heading_content() {
        // Addresses, box numbers, currency amounts, and long text should NOT be headings
        // even when their font size is large relative to the base size.
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;

        // Many body text spans at 10pt to establish a clear 10pt median
        let mut body1 = make_span("Gross revenue", 10.0, 200.0, 10.0, FontWeight::Normal);
        body1.reading_order = 4;
        let mut body2 = make_span("Operating expenses", 10.0, 220.0, 10.0, FontWeight::Normal);
        body2.reading_order = 5;
        let mut body3 = make_span("Net income", 10.0, 240.0, 10.0, FontWeight::Normal);
        body3.reading_order = 6;
        let mut body4 = make_span("Interest paid", 10.0, 260.0, 10.0, FontWeight::Normal);
        body4.reading_order = 7;
        let mut body5 = make_span("Depreciation", 10.0, 280.0, 10.0, FontWeight::Normal);
        body5.reading_order = 8;

        // Address at 24pt — large font but NOT a heading (it's an address)
        let mut address = make_span("123 Main Street", 10.0, 20.0, 24.0, FontWeight::Normal);
        address.reading_order = 0;

        // Box/form label at 20pt — NOT a heading (it's a form box number)
        let mut box_label = make_span("Box 14", 10.0, 60.0, 20.0, FontWeight::Normal);
        box_label.reading_order = 1;

        // Currency amount at 24pt — NOT a heading
        let mut amount = make_span("$65,700.00", 10.0, 100.0, 24.0, FontWeight::Normal);
        amount.reading_order = 2;

        // Long text at 24pt — NOT a heading (too long to be a heading)
        let mut long_text = make_span(
            "This is a very long paragraph of text that goes on and on and contains many words and should never be classified as a heading because headings are short descriptive labels",
            10.0, 140.0, 24.0, FontWeight::Normal,
        );
        long_text.reading_order = 3;

        let spans = vec![
            address, box_label, amount, long_text, body1, body2, body3, body4, body5,
        ];
        let result = converter
            .convert_semantic_mode(&spans, &[], &config)
            .unwrap();

        // None of these should be in heading tags
        assert!(!result.contains("<h1>123 Main Street"), "Address should not be h1: {}", result);
        assert!(
            !result.contains("<h2>Box 14") && !result.contains("<h1>Box 14"),
            "Box label should not be a heading: {}",
            result
        );
        assert!(
            !result.contains("<h1>$65,700.00") && !result.contains("<h2>$65,700.00"),
            "Currency amount should not be a heading: {}",
            result
        );
        assert!(
            !result.contains("<h1>This is a very long"),
            "Long text should not be a heading: {}",
            result
        );

        // All content should be in paragraph tags
        assert!(result.contains("<p>"), "Content should be in <p> tags: {}", result);
    }

    #[test]
    fn test_stacked_titles_that_each_ask_a_question_are_two_headings() {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        let mut spans = vec![
            make_span("What are Gate to Lock Assemblies?", 10.0, 20.0, 20.0, FontWeight::Bold),
            make_span("What are Mill to Weir Assemblies?", 10.0, 42.0, 20.0, FontWeight::Bold),
        ];
        for y in [80.0f32, 100.0, 120.0, 140.0] {
            spans.push(make_span(
                "the keeper walks along the lock at dusk and the river bends",
                10.0,
                y,
                10.0,
                FontWeight::Normal,
            ));
        }
        for (k, s) in spans.iter_mut().enumerate() {
            s.reading_order = k;
        }
        let html = converter
            .convert_semantic_mode(&spans, &[], &config)
            .unwrap();
        let headings: usize = (1..=6)
            .map(|n| html.matches(&format!("<h{n}")).count())
            .sum();
        assert_eq!(headings, 2, "two headings: {html}");
        // A title wrapped after an initial is one heading.
        let mut spans = vec![
            make_span(
                "Federal loans of the Harbour Board of William D.",
                10.0,
                20.0,
                20.0,
                FontWeight::Bold,
            ),
            make_span("Ford for the Locks", 10.0, 42.0, 20.0, FontWeight::Bold),
        ];
        for y in [80.0f32, 100.0, 120.0, 140.0] {
            spans.push(make_span(
                "the keeper walks along the lock at dusk and the river bends",
                10.0,
                y,
                10.0,
                FontWeight::Normal,
            ));
        }
        for (k, s) in spans.iter_mut().enumerate() {
            s.reading_order = k;
        }
        let html = converter
            .convert_semantic_mode(&spans, &[], &config)
            .unwrap();
        let headings: usize = (1..=6)
            .map(|n| html.matches(&format!("<h{n}")).count())
            .sum();
        assert_eq!(headings, 1, "one heading: {html}");
    }

    #[test]
    fn test_heading_assigned_to_real_headings() {
        // Genuine headings: short, descriptive, larger font, with enough body text
        // to establish a clear base font size.
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;

        let mut heading = make_span("Introduction", 10.0, 20.0, 24.0, FontWeight::Bold);
        heading.reading_order = 0;

        let mut body1 = make_span(
            "This is the body text of the document.",
            10.0,
            60.0,
            10.0,
            FontWeight::Normal,
        );
        body1.reading_order = 1;
        let mut body2 =
            make_span("More body text follows here.", 10.0, 80.0, 10.0, FontWeight::Normal);
        body2.reading_order = 2;
        let mut body3 = make_span("And even more content.", 10.0, 100.0, 10.0, FontWeight::Normal);
        body3.reading_order = 3;

        let spans = vec![heading, body1, body2, body3];
        let result = converter
            .convert_semantic_mode(&spans, &[], &config)
            .unwrap();

        // "Introduction" should be a heading
        assert!(
            result.contains("<h1>") || result.contains("<h2>") || result.contains("<h3>"),
            "Real heading should be detected: {}",
            result
        );
        assert!(result.contains("Introduction"), "Heading text should appear: {}", result);
    }

    #[test]
    fn test_span_in_table_html() {
        let mut table = Table::new();
        table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));

        let inside = make_span("inside", 50.0, 70.0, 12.0, FontWeight::Normal);
        let outside = make_span("outside", 500.0, 500.0, 12.0, FontWeight::Normal);

        assert_eq!(span_in_table(&inside, &[table.clone()]), Some(0));
        assert_eq!(span_in_table(&outside, &[table]), None);
    }

    /// A cell run inside a link is an anchor; an unsafe target is not.
    #[test]
    fn test_a_linked_run_in_a_table_cell_is_an_anchor() {
        let mut cell = crate::structure::table_extractor::TableCell::new("Guide".into(), false);
        let place = crate::geometry::Rect::new(100.0, 700.0, 40.0, 10.0);
        cell.spans.push(crate::layout::TextSpan {
            text: "Guide".into(),
            bbox: place,
            font_size: 10.0,
            ..Default::default()
        });
        let linked = |uri: &str| {
            super::super::RunLinks::from_pieces(vec![(place, std::sync::Arc::<str>::from(uri))])
        };
        let links = linked("https://example.org/a?b=1&c=2");
        let html = HtmlOutputConverter::render_cell_html_linked(&cell, &links);
        assert_eq!(
            html,
            "<a href=\"https://example.org/a?b=1&amp;c=2\" rel=\"noopener noreferrer\">Guide</a>"
        );
        let links = linked("javascript:alert(1)");
        assert_eq!(HtmlOutputConverter::render_cell_html_linked(&cell, &links), "Guide");
    }

    // ============================================================================
    // render_cell_html() tests — span-walking path
    // ============================================================================

    /// Build a raw TextSpan (not OrderedTextSpan) for use in TableCell.spans.
    fn make_raw_span(
        text: &str,
        x: f32,
        y: f32,
        width: f32,
        font_size: f32,
        weight: FontWeight,
        italic: bool,
    ) -> TextSpan {
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, width, font_size),
            font_name: "Test".to_string(),
            font_size,
            font_weight: weight,
            is_italic: italic,
            is_monospace: false,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 0,
            bdc_seq: 0,
            offset_semantic: false,
            split_boundary_before: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        }
    }

    #[test]
    fn test_render_cell_html_fallback_to_text_when_no_spans() {
        // When spans is empty the function returns escaped cell.text (trimmed).
        use crate::structure::table_extractor::TableCell;
        let cell = TableCell::new("  hello world  ".to_string(), false);
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "hello world");
    }

    #[test]
    fn test_render_cell_html_fallback_escapes_html() {
        use crate::structure::table_extractor::TableCell;
        let cell = TableCell::new("<b>bold</b> & more".to_string(), false);
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "&lt;b&gt;bold&lt;/b&gt; &amp; more");
    }

    #[test]
    fn test_render_cell_html_plain_spans() {
        // Two adjacent normal spans with no gap → concatenated without extra space.
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        // Place spans directly adjacent: span1 ends at x=50, span2 starts at x=50.
        cell.spans
            .push(make_raw_span("hello", 0.0, 0.0, 50.0, 12.0, FontWeight::Normal, false));
        cell.spans
            .push(make_raw_span(" world", 50.0, 0.0, 50.0, 12.0, FontWeight::Normal, false));
        let result = HtmlOutputConverter::render_cell_html(&cell);
        // No gap inserted since span2 already starts with a space.
        assert_eq!(result, "hello world");
    }

    /// A run the word-boundary detector marks as starting a new word takes a
    /// space in an HTML cell, as in a markdown cell, even where the runs
    /// touch: a bold-set schedule cell read `Run60minsWU25mins` in HTML and
    /// `Run 60mins WU 25mins` in markdown.
    #[test]
    fn test_render_cell_html_spaces_a_detected_word_boundary() {
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("Run", 0.0, 0.0, 20.0, 12.0, FontWeight::Bold, false));
        let mut next = make_raw_span("60mins", 20.0, 0.0, 36.0, 12.0, FontWeight::Bold, false);
        next.split_boundary_before = true;
        cell.spans.push(next);
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "<strong>Run</strong> <strong>60mins</strong>");
    }

    #[test]
    fn test_render_cell_html_bold_span() {
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("Total", 0.0, 0.0, 30.0, 12.0, FontWeight::Bold, false));
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "<strong>Total</strong>");
    }

    #[test]
    fn test_adjacent_italic_runs_make_one_emphasis_span() {
        assert_eq!(
            coalesce_adjacent_decorations("<p><em>Man</em><em>ager</em> <em>Mike</em></p>"),
            "<p><em>Manager Mike</em></p>"
        );
        // A plain word between them keeps them apart.
        assert_eq!(
            coalesce_adjacent_decorations("<em>a</em> b <em>c</em>"),
            "<em>a</em> b <em>c</em>"
        );
    }

    #[test]
    fn test_render_cell_html_italic_span() {
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("Note", 0.0, 0.0, 25.0, 12.0, FontWeight::Normal, true));
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "<em>Note</em>");
    }

    #[test]
    fn test_render_cell_html_bold_italic_span() {
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("Warn", 0.0, 0.0, 25.0, 12.0, FontWeight::Bold, true));
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "<strong><em>Warn</em></strong>");
    }

    #[test]
    fn test_render_cell_html_gap_inserts_space() {
        // Span1 ends at x=30, span2 starts at x=35. Gap=5 > 12*0.15=1.8 → space inserted.
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("Label", 0.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
        cell.spans
            .push(make_raw_span("Value", 35.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "Label Value", "Gap should produce a space: {}", result);
    }

    #[test]
    fn test_render_cell_html_no_gap_no_space() {
        // Span1 ends at x=30, span2 starts at x=30. Gap=0 → no space inserted.
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("foo", 0.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
        cell.spans
            .push(make_raw_span("bar", 30.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "foobar", "No gap should produce no space: {}", result);
    }

    #[test]
    fn test_render_cell_html_mixed_bold_and_plain_with_gap() {
        // A bold label with a gap before a plain value — matches real table cell pattern.
        use crate::structure::table_extractor::TableCell;
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("Subtotal", 0.0, 0.0, 40.0, 12.0, FontWeight::Bold, false));
        cell.spans
            .push(make_raw_span("500.00", 50.0, 0.0, 35.0, 12.0, FontWeight::Normal, false));
        let result = HtmlOutputConverter::render_cell_html(&cell);
        assert_eq!(result, "<strong>Subtotal</strong> 500.00", "Result: {}", result);
    }

    #[test]
    fn test_render_table_html_uses_spans_for_bold() {
        // End-to-end: a table whose cell has a bold span should emit <strong>.
        use crate::structure::table_extractor::{TableCell, TableRow};
        let mut table = Table::new();
        let mut row = TableRow::new(false);
        let mut cell = TableCell::new(String::new(), false);
        cell.spans
            .push(make_raw_span("Total", 0.0, 0.0, 30.0, 12.0, FontWeight::Bold, false));
        row.add_cell(cell);
        table.add_row(row);

        let result = HtmlOutputConverter::render_table_html(&table);
        assert!(
            result.contains("<td><strong>Total</strong></td>"),
            "Should render bold cell via spans: {}",
            result
        );
    }

    #[test]
    fn test_tagged_heading_honored_without_strong() {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        // Bold span, body-sized font, but tagged as a level-1 heading.
        let mut span = make_span("Section Title", 0.0, 100.0, 12.0, FontWeight::Bold);
        span.struct_role = Some(StructRole::Heading(1));
        let out = converter.convert(&[span], &config).unwrap();
        assert!(out.contains("<h1>Section Title</h1>"), "got: {out}");
        assert!(!out.contains("<strong>"), "heading must not wrap text in <strong>: {out}");
    }

    /// A tagged list item's runs join as a paragraph's do: touching runs on
    /// a line need no space (`steadily` + `.`), a soft-hyphen wrap closes, and
    /// a plain wrap is a space. Every run was joined with a space, which
    /// wrote `steadily .` and `signifi- cant`.
    #[test]
    fn test_a_tagged_list_items_runs_join_as_a_paragraphs_do() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let item = |text: &str, x: f32, y: f32, w: f32| {
            let mut s = make_span(text, x, y, 12.0, FontWeight::Normal);
            s.span.bbox.width = w;
            s.struct_role = Some(StructRole::ListItemBody);
            s.block_id = Some(1);
            s
        };
        let spans = vec![
            item("Revenue grew steadily", 0.0, 100.0, 120.0),
            item(".", 120.0, 100.0, 3.0),
            item("and was signifi\u{00AD}", 128.0, 100.0, 90.0),
            item("cant in the second half", 0.0, 86.0, 130.0),
            item("of the year", 0.0, 72.0, 60.0),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(
            out.contains("<li>Revenue grew steadily. and was significant in the second half of the year</li>"),
            "got: {out}"
        );
    }

    /// An item whose body opens with a blank run before its drawn number
    /// starts where the blank run does: set from its number, it looked
    /// indented under the item before and was nested inside it.
    #[test]
    fn test_an_item_opening_with_a_blank_run_is_not_nested_under_the_one_before() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, y: f32, w: f32, block: u32| {
            let mut s = make_span(text, x, y, 12.0, FontWeight::Normal);
            s.span.bbox.width = w;
            s.struct_role = Some(StructRole::ListItemBody);
            s.block_id = Some(block);
            s
        };
        let spans = vec![
            run("continued text", 0.0, 100.0, 80.0, 1),
            run(" ", 0.0, 86.0, 3.0, 2),
            run("38.", 12.0, 86.0, 15.0, 2),
            run("Author A, a title", 30.0, 86.0, 90.0, 2),
            run(" ", 0.0, 72.0, 3.0, 3),
            run("39.", 12.0, 72.0, 15.0, 3),
            run("Author B, a title", 30.0, 72.0, 90.0, 3),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        let lists = out.matches("<ol").count() + out.matches("<ul").count();
        assert_eq!(lists, 1, "one list, no list nested in the first item: {out}");
        assert!(out.contains("Author A") && out.contains("Author B"), "{out}");
    }

    /// A whitespace-only run inside an item is its word space, a tagged
    /// label (here a dash: the item's marker, which the `<ul>` supplies) is not
    /// text of the body, and a hard hyphen at a wrap is kept as drawn.
    #[test]
    fn test_a_tagged_list_items_spaces_labels_and_hard_hyphens() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, y: f32, w: f32, role: StructRole| {
            let mut s = make_span(text, x, y, 12.0, FontWeight::Normal);
            s.span.bbox.width = w;
            s.struct_role = Some(role);
            s.block_id = Some(1);
            s
        };
        let spans = vec![
            run("-", 0.0, 100.0, 4.0, StructRole::ListItemLabel),
            run("Qualifying", 4.5, 100.0, 60.0, StructRole::ListItemBody),
            run(" ", 64.5, 100.0, 3.0, StructRole::ListItemBody),
            run("Student and trustee-to-", 67.5, 100.0, 130.0, StructRole::ListItemBody),
            run("trustee transfers", 4.5, 86.0, 90.0, StructRole::ListItemBody),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(
            out.contains("<li>Qualifying Student and trustee-to-trustee transfers</li>"),
            "got: {out}"
        );
    }

    /// Tagged items with no label whose bodies open with a blank run, then
    /// their drawn number: the blank run opens nothing, the list is numbered
    /// and no number is lost.
    #[test]
    fn test_a_blank_run_before_an_items_drawn_number_opens_no_bullet_list() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, y: f32, w: f32, block: u32| {
            let mut s = make_span(text, x, y, 11.0, FontWeight::Normal);
            s.span.bbox.width = w;
            s.struct_role = Some(StructRole::ListItemBody);
            s.block_id = Some(block);
            s
        };
        let mut lead =
            make_span("The plan changes three things:", 72.0, 600.0, 11.0, FontWeight::Normal);
        lead.span.bbox.width = 160.0;
        let spans = vec![
            lead,
            run(" ", 98.4, 582.7, 3.0, 1),
            run("1.", 90.0, 582.7, 8.5, 1),
            run("The first item of the plan", 108.0, 582.7, 140.0, 1),
            run(" ", 98.4, 568.2, 3.0, 2),
            run("2.", 90.0, 568.2, 8.5, 2),
            run("The second item of the plan", 108.0, 568.2, 150.0, 2),
            run(" ", 98.4, 553.7, 3.0, 3),
            run("3.", 90.0, 553.7, 8.5, 3),
            run("The third item of the plan", 108.0, 553.7, 145.0, 3),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(!out.contains("<ul"), "a numbered list is no bullet list: {out}");
        assert!(out.contains("<ol"), "{out}");
        for item in ["The first item", "The second item", "The third item"] {
            assert!(out.contains(&format!("<li>{item}")), "{item}: {out}");
        }
    }

    /// A decimal list whose first item's number is its tagged label and
    /// whose second item draws its number in its body: the list numbers both,
    /// and neither number is lost or written twice.
    #[test]
    fn test_a_number_drawn_in_a_later_items_body_is_its_marker() {
        use crate::structure::ListNumbering;
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, y: f32, w: f32, role: StructRole, block: u32| {
            let mut s = make_span(text, x, y, 11.0, FontWeight::Normal);
            s.span.bbox.width = w;
            s.struct_role = Some(role);
            s.block_id = Some(block);
            s.list_numbering = Some(ListNumbering::Decimal);
            s
        };
        let spans = vec![
            run("1.", 70.0, 600.0, 9.0, StructRole::ListItemLabel, 1),
            run("The first item", 88.0, 600.0, 70.0, StructRole::ListItemBody, 2),
            run("2. ", 70.0, 580.0, 12.0, StructRole::ListItemBody, 3),
            run("The second item", 88.0, 580.0, 75.0, StructRole::ListItemBody, 3),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(!out.contains("list-style-type: none"), "{out}");
        assert!(out.contains("<li>The first item</li>"), "{out}");
        assert!(out.contains("<li>The second item</li>"), "{out}");
    }

    /// A heading's word drawn in two abutting runs (`How` + `’s the plan …`),
    /// the second not a heading on its own: the rest of the heading's line
    /// joins it with no space where the runs touch.
    #[test]
    fn test_the_rest_of_a_headings_line_joins_where_the_runs_touch() {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        let run = |text: &str, x: f32, y: f32, w: f32, fs: f32, weight: FontWeight| {
            let mut s = make_span(text, x, y, fs, weight);
            s.span.bbox.width = w;
            s
        };
        let mut spans = vec![
            run("How", 90.0, 672.4, 28.33, 15.0, FontWeight::Bold),
            run(
                "\u{2019}s the plan for this Release",
                118.33,
                672.4,
                180.0,
                15.0,
                FontWeight::Bold,
            ),
        ];
        for k in 0..6 {
            spans.push(run(
                "Body text of the page runs on in its own size across the line here.",
                90.0,
                650.0 - 14.0 * k as f32,
                400.0,
                12.0,
                FontWeight::Normal,
            ));
        }
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("How\u{2019}s the plan for this Release"), "{out}");
    }

    /// A preformatted block keeps its lines as drawn: a line of code ending
    /// in a hyphen is not joined to the next, while prose outside the block
    /// still is.
    #[test]
    fn test_a_code_line_ending_in_a_hyphen_is_not_joined_to_the_next() {
        let handler = HyphenationHandler::new();
        let html = "<pre><code>(stamp (get-day-\ncount))</code></pre>\n";
        assert_eq!(outside_preformatted(html, |t| handler.process_text(t)), html);
        let joined = outside_preformatted(
            "<p>The govern-\nment</p>\n<pre><code>a-\nb</code></pre>\n",
            |t| handler.process_text(t),
        );
        assert!(joined.contains("<pre><code>a-\nb</code></pre>"), "{joined}");
        // A block left open keeps its lines to the end.
        let open = "<p>Text</p>\n<pre><code>(get-day-\ncount))\n";
        assert_eq!(outside_preformatted(open, |t| handler.process_text(t)), open);
    }

    /// A digit raised more than half its size between two letters, each
    /// run set on from where the last one's advance ends: one word, no
    /// space either side of the script.
    #[test]
    fn test_a_script_raised_high_between_two_letters_takes_no_space() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, y: f32, w: f32, fs: f32| {
            let mut s = make_span(text, x, y, fs, FontWeight::Normal);
            s.span.bbox.width = w;
            s
        };
        let spans = vec![
            run("the shared X", 410.9, 672.66, 64.96, 10.0),
            run("2", 475.86, 677.84, 4.17, 7.5),
            run("Y-link is in use", 480.03, 672.66, 60.0, 10.0),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        for spaced in ["X <sup>", "</sup> Y", "X 2", "2 Y"] {
            assert!(!out.contains(spaced), "{spaced:?}: {out}");
        }
    }

    /// Ideograph labels a line apart: joined with nothing where the second
    /// starts back at or before the first one's end, as a wrap does; set
    /// further along, it is a word of its own.
    #[test]
    fn test_ideograph_lines_join_bare_only_where_they_wrap() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, y: f32| {
            let mut s = make_span(text, x, y, 10.0, FontWeight::Normal);
            s.span.bbox.width = 20.0;
            s.block_id = Some(1);
            s
        };
        let wrap = vec![
            run("\u{5206}\u{4eab}", 100.0, 300.0),
            run("\u{5341}\u{5206}", 100.0, 288.0),
        ];
        let out = converter.convert(&wrap, &config).unwrap();
        assert!(out.contains("\u{4eab}\u{5341}"), "a wrap joins bare: {out}");
        let apart = vec![
            run("\u{5206}\u{4eab}", 100.0, 300.0),
            run("\u{5341}\u{5206}", 200.0, 288.0),
        ];
        let out = converter.convert(&apart, &config).unwrap();
        assert!(!out.contains("\u{4eab}\u{5341}"), "labels far apart: {out}");
    }

    /// In a code block a run set back over the one before it is a word of
    /// its own: `TITLE,` then `2000` drawn starting inside it.
    #[test]
    fn test_a_code_run_set_back_over_the_last_is_a_word_of_its_own() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32| {
            let mut s = make_span(text, x, 300.0, 10.0, FontWeight::Normal);
            s.span.bbox.width = 6.0 * text.chars().count() as f32;
            s.span.is_monospace = true;
            s
        };
        let spans = vec![run("TITLE,", 100.0), run("2000", 130.0)];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(!out.contains("TITLE,2000"), "{out}");
    }

    /// A right-to-left item drawn one zero-width letter per run, with its
    /// word space as a run of its own: the letters join, the space stands.
    #[test]
    fn test_a_tagged_list_items_right_to_left_letters_join_and_words_part() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, w: f32| {
            let mut s = make_span(text, x, 100.0, 12.0, FontWeight::Normal);
            s.span.bbox.width = w;
            s.struct_role = Some(StructRole::ListItemBody);
            s.block_id = Some(1);
            s
        };
        let spans = vec![
            run("\u{0642}", 230.0, 0.0),
            run("\u{0647}", 222.0, 0.0),
            run("\u{0648}\u{0629}", 210.0, 0.0),
            run(" ", 200.0, 3.4),
            run("\u{0645}\u{0642}\u{0637}\u{0631}\u{0629}", 160.0, 36.0),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("\u{0642}\u{0647}\u{0648}\u{0629} \u{0645}"), "got: {out}");
    }

    /// A marker-shaped run inside a tagged item (an author's initial) is
    /// the item's text, not a label.
    #[test]
    fn test_an_initial_inside_a_tagged_item_is_kept() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, w: f32, role: StructRole| {
            let mut s = make_span(text, x, 100.0, 12.0, FontWeight::Normal);
            s.span.bbox.width = w;
            s.struct_role = Some(role);
            s.block_id = Some(1);
            s
        };
        let spans = vec![
            run("1)", 0.0, 10.0, StructRole::ListItemLabel),
            run("A.", 14.0, 10.0, StructRole::ListItemBody),
            run("G. Palmer, Chemical Exchange", 28.0, 150.0, StructRole::ListItemBody),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("A. G. Palmer"), "got: {out}");
    }

    /// Two tagged headings are two headings, however they read: a heading
    /// run ends with its structure element, as markdown's lines do, and a
    /// tagged heading is the document's own (§14.8.4). A heading found only by
    /// its size whose text reads as body copy (an arXiv stamp) is a paragraph,
    /// the check markdown makes on untagged documents.
    #[test]
    fn test_heading_runs_end_with_their_element_and_size_headings_are_checked() {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        let mut body = make_span(
            "You can't take a berth if your boat is moored at the outer wharf all season. If you meet these terms, mark this box here.",
            0.0,
            100.0,
            10.0,
            FontWeight::Normal,
        );
        body.struct_role = Some(StructRole::Heading(2));
        body.block_id = Some(1);
        let mut title =
            make_span("Part I Keepers Who Tended the Lamps", 0.0, 60.0, 10.0, FontWeight::Bold);
        title.struct_role = Some(StructRole::Heading(2));
        title.block_id = Some(2);
        let out = converter.convert(&[body, title], &config).unwrap();
        assert!(out.contains("<h2>Part I Keepers Who Tended the Lamps</h2>"), "got: {out}");
        // Two elements on one line are one heading.
        let mut form = make_span("Chart", 0.0, 700.0, 10.0, FontWeight::Bold);
        form.struct_role = Some(StructRole::Heading(1));
        form.block_id = Some(1);
        let mut number = make_span("1040", 60.0, 700.0, 10.0, FontWeight::Bold);
        number.struct_role = Some(StructRole::Heading(1));
        number.block_id = Some(2);
        let out = converter.convert(&[form, number], &config).unwrap();
        assert!(out.contains("<h1>Chart 1040</h1>"), "got: {out}");
        assert!(!out.contains("mark this box here. Part I"), "two headings merged: {out}");

        let stamp = make_span(
            "arXiv:0000.00000v1 [cs.XX] 1 Jan 2000",
            0.0,
            700.0,
            20.0,
            FontWeight::Normal,
        );
        let prose: Vec<_> = (0..4)
            .map(|k| {
                make_span(
                    "Ordinary body text set at the body size of the page.",
                    0.0,
                    600.0 - 14.0 * k as f32,
                    10.0,
                    FontWeight::Normal,
                )
            })
            .collect();
        let mut spans = vec![stamp];
        spans.extend(prose);
        let out = converter.convert(&spans, &config).unwrap();
        assert!(!out.contains("<h1>arXiv"), "got: {out}");
        assert!(out.contains("arXiv:0000.00000v1"), "got: {out}");
    }

    #[test]
    fn test_bullet_spans_emit_unordered_list() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span("• First item", 0.0, 100.0, 12.0, FontWeight::Normal),
            make_span("• Second item", 0.0, 80.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("<ul>"), "got: {out}");
        assert!(out.contains("<li>First item</li>"), "got: {out}");
        assert!(out.contains("<li>Second item</li>"), "got: {out}");
        assert!(out.contains("</ul>"), "got: {out}");
        assert!(!out.contains("<p>• "), "bullet must not survive as a paragraph: {out}");
    }

    #[test]
    fn test_link_span_emits_anchor_but_rejects_active_content() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();

        let mut safe = make_span("docs", 0.0, 100.0, 12.0, FontWeight::Normal);
        safe.link_uri = Some(std::sync::Arc::from("https://example.com"));
        let out = converter.convert(&[safe], &config).unwrap();
        assert!(out.contains("<a href=\"https://example.com\""), "safe link missing: {out}");
        assert!(out.contains(">docs</a>"), "anchor text missing: {out}");

        let mut evil = make_span("click", 0.0, 100.0, 12.0, FontWeight::Normal);
        evil.link_uri = Some(std::sync::Arc::from("javascript:alert(1)"));
        let out = converter.convert(&[evil], &config).unwrap();
        assert!(!out.contains("<a "), "javascript: link must not produce an anchor: {out}");
        assert!(!out.contains("javascript:"), "javascript: scheme must not appear: {out}");
        assert!(out.contains("click"), "anchor text must survive: {out}");
    }

    #[test]
    fn test_heading_keeps_its_link() {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        let mut span = make_span("Chapter one", 0.0, 100.0, 12.0, FontWeight::Normal);
        span.struct_role = Some(StructRole::Heading(2));
        span.link_uri = Some(std::sync::Arc::from("https://example.com/one"));
        let out = converter.convert(&[span], &config).unwrap();
        assert!(
            out.contains(
                "<h2><a href=\"https://example.com/one\" rel=\"noopener noreferrer\">Chapter one</a></h2>"
            ),
            "{out}"
        );
    }

    #[test]
    fn test_check_box_span_emits_a_check_box_in_its_state() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        for (on, want) in [
            (true, "<input type=\"checkbox\" disabled checked>"),
            (false, "<input type=\"checkbox\" disabled>"),
        ] {
            let mut span =
                make_span(if on { "[x]" } else { "[ ]" }, 0.0, 100.0, 12.0, FontWeight::Normal);
            span.check_box = Some(on);
            let out = converter.convert(&[span], &config).unwrap();
            assert!(out.contains(want) && !out.contains('['), "{out}");
        }
        // The same text on a span that is not a check box stays text.
        let plain = make_span("[x]", 0.0, 100.0, 12.0, FontWeight::Normal);
        let out = converter.convert(&[plain], &config).unwrap();
        assert!(out.contains("[x]") && !out.contains("<input"), "{out}");
    }

    #[test]
    fn test_ordered_marker_spans_emit_ordered_list() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span("1. Alpha", 0.0, 100.0, 12.0, FontWeight::Normal),
            make_span("2. Beta", 0.0, 80.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("<ol>"), "got: {out}");
        assert!(out.contains("<li>Alpha</li>"), "got: {out}");
        assert!(out.contains("<li>Beta</li>"), "got: {out}");
        assert!(out.contains("</ol>"), "got: {out}");
    }
    /// A word set a little larger than the text after it on its line is a
    /// run-in label, and the space the file draws after it stays: it is the
    /// only word boundary there when the next run starts inside that space.
    #[test]
    fn test_a_run_in_label_keeps_the_space_drawn_after_it() {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        config.output.document_body_font_size = Some(12.0);
        let mut spans = vec![
            make_span("LABEL ", 72.0, 700.0, 18.0, FontWeight::Bold),
            make_span("body words follow it ", 72.0, 700.0, 12.0, FontWeight::Normal),
            make_span("and more body words go on here", 72.0, 680.0, 12.0, FontWeight::Normal),
        ];
        spans[0].span.bbox.width = 60.0;
        spans[1].span.bbox.x = 131.0;
        spans[1].span.bbox.width = 150.0;
        let html = converter.convert(&spans, &config).unwrap();
        assert!(html.contains("<strong>LABEL</strong> body words"), "{html}");
    }

    /// A numbered label at the body's size with body text after it on its
    /// line is a run-in label, as in markdown: the text after it does not
    /// join it into a heading, and the next numbered line is not merged in.
    #[test]
    fn test_body_text_after_a_numbered_label_at_the_body_size_makes_no_heading() {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        let mut spans = vec![
            make_span("2.1 Kind", 53.0, 678.65, 10.45, FontWeight::Bold),
            make_span("Sealed Nickel Spare Cell Pack", 101.4, 678.65, 10.45, FontWeight::Normal),
            make_span("2.2 Make", 53.0, 661.61, 10.45, FontWeight::Bold),
            make_span("SNC-401525", 101.4, 661.61, 10.45, FontWeight::Normal),
        ];
        spans[0].span.bbox.width = 37.9;
        spans[1].span.bbox.width = 145.3;
        spans[2].span.bbox.width = 37.9;
        for (i, s) in spans.iter_mut().enumerate() {
            s.span.sequence = i;
        }
        let html = converter.convert(&spans, &config).unwrap();
        assert!(!html.contains("<h"), "no heading: {html}");
        assert!(html.contains("<strong>2.1 Kind</strong>"), "{html}");
        assert!(!html.contains("Pack 2.2"), "the items stay apart: {html}");
    }

    /// A bold first line rejoins the heading its last word wrapped into.
    #[test]
    fn test_a_bold_first_line_rejoins_its_wrapped_heading() {
        let html = "<p><strong>2.3 Optimization with approximate dynamic programming for</strong></p>\n<h4>decisions</h4>\n<p>Body.</p>\n";
        assert_eq!(
            join_bold_line_into_wrapped_heading(html),
            "<h4>2.3 Optimization with approximate dynamic programming for decisions</h4>\n<p>Body.</p>\n"
        );
        assert_eq!(
            join_bold_line_into_wrapped_heading(
                "<p><strong>PART 1—RULES OF PRACTICE IN</strong></p>\n<h3>PATENT CASES</h3>\n"
            ),
            "<h3>PART 1—RULES OF PRACTICE IN PATENT CASES</h3>\n"
        );
        let kept = "<p><strong>Note well.</strong></p>\n<h4>Results</h4>\n";
        assert_eq!(join_bold_line_into_wrapped_heading(kept), kept);
    }

    /// A list item's line closed at a soft hyphen loses the hyphen, and the
    /// join that follows reads the shortened item: the item is written whole.
    #[test]
    fn test_a_list_items_soft_hyphen_wrap_is_closed_and_the_item_written() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span(
                "\u{2022} A list item that wraps a hy\u{00AD}",
                50.0,
                100.0,
                12.0,
                FontWeight::Normal,
            ),
            make_span("phenated word", 50.0, 86.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("<li>"), "{out}");
        assert!(out.contains("hyphenated word"), "the wrap was not closed whole: {out}");
    }

    /// A heading's wrapped last word, too short to be a heading alone,
    /// stays in the heading.
    #[test]
    fn test_a_headings_short_wrapped_line_stays_in_the_heading() {
        // A small-print page: a one-word line is no heading there on its own.
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        config.output.document_body_font_size = Some(8.0);
        let mut spans = vec![
            make_span("PART 1—RULES OF GENERAL", 150.0, 576.0, 10.0, FontWeight::Bold),
            make_span("APPLICABILITY", 150.0, 564.0, 10.0, FontWeight::Bold),
        ];
        for i in 0..40 {
            spans.push(make_span(
                "Body text of the part runs on and on.",
                150.0,
                540.0 - i as f32 * 9.0,
                8.0,
                FontWeight::Normal,
            ));
        }
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("PART 1—RULES OF GENERAL APPLICABILITY</h"), "{out}");
    }

    /// A list item's line wrapped between two letters of a script that
    /// writes no spaces joins with nothing, as a paragraph's does; a Latin
    /// item's wrapped line joins with a space.
    #[test]
    fn test_a_list_items_line_wrapped_in_chinese_joins_without_a_space() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span("\u{2022} 打新基金重仓个股：首", 50.0, 100.0, 12.0, FontWeight::Normal),
            make_span("先我们在持仓中也发现了", 62.0, 86.0, 12.0, FontWeight::Normal),
            make_span("\u{2022} A first item that", 50.0, 60.0, 12.0, FontWeight::Normal),
            make_span("wraps onto a line", 62.0, 46.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("首先我们"), "a space was put inside the word: {out}");
        assert!(out.contains("that wraps onto"), "the Latin item's words ran together: {out}");
    }

    /// A numbered item's wrapped line stays in the item. Untagged items
    /// ended at their first line and the rest became a paragraph after the
    /// list: `<li>B. Rowan et al.,</li></ol><p>"Lamp field notes," …`.
    #[test]
    fn test_a_list_items_wrapped_line_stays_in_the_item() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span("113. B. Rowan et al.,", 50.0, 100.0, 12.0, FontWeight::Normal),
            make_span("Lamp field notes, Quay Press", 62.0, 86.0, 12.0, FontWeight::Normal),
            make_span("114. A. Second et al.", 50.0, 72.0, 12.0, FontWeight::Normal),
            make_span("A paragraph after the list.", 50.0, 30.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(
            out.contains("<li>B. Rowan et al., Lamp field notes, Quay Press</li>"),
            "the wrapped line left the item: {out}"
        );
        assert!(out.contains("<li>A. Second et al.</li>"), "{out}");
        // **The control.** A paragraph a gap below the list is not an item.
        assert!(out.contains("<p>A paragraph after the list.</p>"), "{out}");
    }

    /// What follows a short last line is not the item's: an indented
    /// paragraph under a bullet stays a paragraph, and a number that only
    /// continues an item keeps its digits.
    #[test]
    fn test_a_bullet_run_takes_the_text_on_its_line() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let mut bullet = make_span("\u{25CF}", 222.0, 401.0, 6.0, FontWeight::Normal);
        bullet.span.bbox.width = 3.6;
        let spans = vec![
            make_span("Include on lines 2 through 5:", 222.0, 412.0, 10.0, FontWeight::Normal),
            bullet,
            make_span(" Any deductions you are taking", 228.4, 400.0, 10.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("<li>Any deductions you are taking</li>"), "{out}");
    }

    #[test]
    fn test_a_list_item_does_not_absorb_what_follows_its_last_line() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        // A full line of text above sets the measure.
        let mut above = make_span(
            "The measure of the column is this wide.",
            43.0,
            130.0,
            12.0,
            FontWeight::Normal,
        );
        above.span.bbox.width = 300.0;
        let spans = vec![
            above,
            make_span("\u{2022} Short item.", 43.0, 100.0, 12.0, FontWeight::Normal),
            make_span("Your deduction is increased", 54.0, 86.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("<li>Short item.</li>"), "{out}");
        assert!(out.contains("<p>Your deduction is increased</p>"), "{out}");

        let spans = vec![
            make_span(
                "1. The force is k = 500. Each run of the model",
                50.0,
                100.0,
                12.0,
                FontWeight::Normal,
            ),
            make_span("500. Each run stops", 50.0 + 46.0 * 6.0, 100.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("500. Each run stops"), "the digits were taken for a marker: {out}");

        // An item that has wrapped at its own pitch and column ends where a
        // line comes indented after a wider gap: that is a new paragraph.
        let line = |t: &str, x: f32, y: f32, w: f32| {
            let mut sp = make_span(t, x, y, 10.0, FontWeight::Normal);
            sp.span.bbox.width = w;
            sp
        };
        let spans = vec![
            line("\u{2022} You're a monthly schedule depositor making a", 36.0, 500.0, 218.0),
            line("payment in accordance with the accuracy of deposits", 36.0, 489.3, 242.0),
            line("rule. See section 11 of Pub. 15 for details. In this case,", 36.0, 478.6, 246.0),
            line("the amount of your payment may be $2,500 or more.", 36.0, 467.9, 236.0),
            line("Otherwise, you must make deposits by electronic funds", 46.0, 453.2, 251.0),
            line("transfer. See section 11 of Pub. 15 for deposit", 36.0, 442.5, 209.0),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("$2,500 or more.</li>"), "{out}");
        assert!(out.contains("<p>Otherwise, you must"), "{out}");

        // A last bare marker before a paragraph keeps its number: the text
        // after it on its line is a paragraph (a numbered heading `6.` +
        // `Conclusions` reads the same), so the number joins that.
        let mut marker = make_span("17. ", 50.0, 86.0, 12.0, FontWeight::Normal);
        marker.span.bbox.width = 10.0;
        let spans = vec![
            make_span("16. Pierre at his house", 50.0, 100.0, 12.0, FontWeight::Normal),
            marker.clone(),
            make_span("Countess Rostova 30", 62.0, 86.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("<p>17. Countess Rostova 30</p>"), "{out}");
        let mut last = marker;
        last.span.bbox.y = 60.0;
        let spans = vec![
            make_span("16. Pierre at his house", 50.0, 100.0, 12.0, FontWeight::Normal),
            last,
            make_span("Countess Rostova 30", 50.0, 30.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(out.contains("17."), "the last marker was dropped: {out}");

        // A run-in head that opens a paragraph with an indented first line:
        // the paragraph's next line, back at the margin, is still its text.
        let mut body = make_span(
            "1) Prompt Engineering: Prompt engineering is the most",
            58.9,
            100.0,
            10.0,
            FontWeight::Normal,
        );
        body.span.bbox.width = 241.0;
        let mut next =
            make_span("direct and lightweight approach", 49.0, 88.0, 10.0, FontWeight::Normal);
        next.span.bbox.width = 251.0;
        let out = converter.convert(&[body, next], &config).unwrap();
        assert!(out.contains("the most direct and lightweight approach</li>"), "{out}");

        // A title and its author in another face, a narrow space apart.
        let mut title = make_span("1. Becoming", 150.0, 100.0, 6.7, FontWeight::Bold);
        title.span.bbox.width = 35.8;
        title.span.font_name = "StRyde-Bold".to_string();
        let mut author = make_span("Michelle Obama", 186.7, 100.0, 6.4, FontWeight::Normal);
        author.span.font_name = "StRyde-Light".to_string();
        let out = converter.convert(&[title, author], &config).unwrap();
        assert!(out.contains("</strong> Michelle Obama"), "{out}");
    }

    /// A word hyphenated at a line end rejoins when both lines are set in
    /// bold, as it does in plain text: the first line's closing `</strong>`
    /// hid the hyphen from the wrap test and HTML read `es- pecially`.
    #[test]
    fn test_a_hyphen_wrap_rejoins_across_styled_runs() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span("of mathematics, es-", 0.0, 100.0, 12.0, FontWeight::Bold),
            make_span("pecially algebra.", 0.0, 86.0, 12.0, FontWeight::Bold),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        let text = out.replace("<strong>", "").replace("</strong>", "");
        assert!(text.contains("especially"), "the wrap was not rejoined: {out}");
        assert!(!text.contains("es- pecially"), "{out}");
    }

    /// A letter or roman marker beginning a line — a section number, a
    /// name's initial — keeps its letters. HTML made each a list item and an
    /// `<ol>` then drew it as `1.`: `I. INTRODUCTION` read `1. INTRODUCTION`
    /// and `K. Kowalczyk` lost its `K.`. Numeric markers still make a list.
    #[test]
    fn test_letter_and_roman_markers_stay_text() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span("I. INTRODUCTION", 0.0, 200.0, 12.0, FontWeight::Normal),
            make_span("K. Kowalczyk and E. Lokas", 0.0, 180.0, 12.0, FontWeight::Normal),
            make_span("A. Problem formulation", 0.0, 160.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(!out.contains("<ol"), "letter markers became a list: {out}");
        for kept in ["I. INTRODUCTION", "K. Kowalczyk", "A. Problem formulation"] {
            assert!(out.contains(kept), "{kept:?} lost its marker: {out}");
        }
    }

    #[test]
    fn test_a_whitespace_only_run_emits_no_paragraph() {
        // A `( ) Tj` between two headings has text and no words; an element
        // with nothing in it is not written.
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span("Before", 0.0, 100.0, 12.0, FontWeight::Normal),
            make_span(" ", 0.0, 60.0, 12.0, FontWeight::Normal),
            make_span("After", 0.0, 20.0, 12.0, FontWeight::Normal),
        ];
        let out = converter.convert(&spans, &config).unwrap();
        assert!(!out.contains("<p></p>"), "got: {out}");
        assert!(out.contains("Before") && out.contains("After"), "got: {out}");
    }

    #[test]
    fn test_adjacent_anchors_to_one_target_are_one_anchor() {
        let html = "<p>at the <a href=\"https://a\" rel=\"x\">Lantern</a> \
                    <a href=\"https://a\" rel=\"x\">Guild</a> site</p>";
        assert_eq!(
            coalesce_adjacent_anchors(html),
            "<p>at the <a href=\"https://a\" rel=\"x\">Lantern Guild</a> site</p>"
        );
    }

    #[test]
    fn test_adjacent_anchors_to_different_targets_stay_apart() {
        let html = "<a href=\"https://a\">one</a> <a href=\"https://b\">two</a>";
        assert_eq!(coalesce_adjacent_anchors(html), html);
    }

    #[test]
    fn test_anchors_with_text_between_them_stay_apart() {
        let html = "<a href=\"https://a\">one</a>, <a href=\"https://a\">two</a>";
        assert_eq!(coalesce_adjacent_anchors(html), html);
    }

    #[test]
    fn test_a_target_that_prefixes_another_is_not_its_equal() {
        let html = "<a href=\"https://a\">one</a> <a href=\"https://ab\">two</a>";
        assert_eq!(coalesce_adjacent_anchors(html), html);
    }

    /// A run is opened by a bullet glyph that opens its line just before it,
    /// whatever the bullet's size or the line's direction; not by one on
    /// another line, one behind a word between, or one drawn after other
    /// text on its line (a separator).
    #[test]
    fn test_a_run_follows_the_bullet_that_opens_its_line() {
        let bullet = make_span("\u{2022}", 72.0, 500.0, 12.0, FontWeight::Normal);
        let item = make_span("Item text", 84.0, 500.0, 12.0, FontWeight::Normal);
        assert!(follows_its_bullet(&[&bullet, &item], 1));
        assert!(!follows_its_bullet(&[&bullet, &item], 0));

        let below = make_span("Item text", 84.0, 480.0, 12.0, FontWeight::Normal);
        assert!(!follows_its_bullet(&[&bullet, &below], 1));

        // Read right to left: the item stands left of its bullet.
        let rtl = make_span("Item text", 20.0, 500.0, 12.0, FontWeight::Normal);
        assert!(follows_its_bullet(&[&bullet, &rtl], 1));

        let word = make_span("word", 78.0, 500.0, 12.0, FontWeight::Normal);
        assert!(!follows_its_bullet(&[&bullet, &word, &item], 2));

        // A separator: the bullet follows a word on its line.
        let title = make_span("Title", 20.0, 500.0, 12.0, FontWeight::Normal);
        assert!(!follows_its_bullet(&[&title, &bullet, &item], 2));

        // A 10 pt bullet raised beside a 28 pt item: their boxes' bottoms
        // lie apart by more than a third of the bullet's size, and the
        // boxes overlap.
        let small = make_span("\u{2022}", 72.0, 510.0, 10.0, FontWeight::Normal);
        let large = make_span("Item text", 92.0, 500.0, 28.0, FontWeight::Normal);
        assert!(follows_its_bullet(&[&small, &large], 1));

        // A Wingdings bullet alone is a bullet; the same code in another
        // font (a Greek letter of Symbol) is not.
        let mut dingbat = make_span("\u{F06C}", 72.0, 500.0, 12.0, FontWeight::Normal);
        dingbat.span.font_name = "Wingdings-Regular".to_string();
        assert!(follows_its_bullet(&[&dingbat, &item], 1));
        let mut greek = make_span("\u{F06C}", 72.0, 500.0, 12.0, FontWeight::Normal);
        greek.span.font_name = "Symbol".to_string();
        assert!(!follows_its_bullet(&[&greek, &item], 1));

        // A dash alone opening its line marks a second-level item.
        let dash = make_span("\u{2013}", 72.0, 500.0, 12.0, FontWeight::Normal);
        assert!(follows_its_bullet(&[&dash, &item], 1));
    }

    /// A dash or bullet alone opening a line, with the item after it on the
    /// line, is a list's marker; one with nothing after it, a run of space,
    /// a mark within a line, an opening quotation mark, a section sign and a
    /// number are not.
    #[test]
    fn test_a_dash_or_bullet_alone_opening_a_line_is_a_marker_and_other_marks_are_not() {
        let above = make_span("Above", 72.0, 520.0, 12.0, FontWeight::Normal);
        let item = make_span("Item", 84.0, 500.0, 12.0, FontWeight::Normal);
        for marker in ["\u{2013}", "\u{2022}"] {
            let m = make_span(marker, 72.0, 500.0, 12.0, FontWeight::Normal);
            assert!(is_a_marker_opening_a_line(&[&above, &m, &item], 1));
            // Nothing after the marker on its line (a turned title's runs,
            // each a line of its own): no marker.
            let below = make_span("Below", 72.0, 480.0, 12.0, FontWeight::Normal);
            assert!(!is_a_marker_opening_a_line(&[&above, &m, &below], 1));
            assert!(!is_a_marker_opening_a_line(&[&above, &m], 1));
        }
        for other in [" ", "\u{201C}", "\u{A7}", "(", ":", "7"] {
            let m = make_span(other, 72.0, 500.0, 12.0, FontWeight::Bold);
            assert!(!is_a_marker_opening_a_line(&[&above, &m, &item], 1), "{other:?}");
        }
        let word = make_span("Title N", 20.0, 500.0, 12.0, FontWeight::Bold);
        let dash = make_span("\u{2013}", 70.0, 500.0, 12.0, FontWeight::Bold);
        assert!(!is_a_marker_opening_a_line(&[&word, &dash, &item], 1));
    }

    /// Runs on one baseline are neighbours on a line only a few ems apart:
    /// a run in another column is on none; a rotated run is on no page line.
    #[test]
    fn test_runs_share_a_line_only_as_neighbours_upright() {
        let a = make_span("Left", 72.0, 500.0, 12.0, FontWeight::Normal);
        let near = make_span("Near", 150.0, 500.0, 12.0, FontWeight::Normal);
        let far = make_span("Far", 320.0, 500.0, 12.0, FontWeight::Normal);
        assert!(share_a_line(&a.span, &near.span));
        assert!(!share_a_line(&a.span, &far.span));
        let mut turned = make_span("Turned", 150.0, 500.0, 12.0, FontWeight::Normal);
        turned.span.rotation_degrees = 90.0;
        assert!(!share_a_line(&a.span, &turned.span));
        // A bullet in the next column on the same baseline: the item still
        // opens its line, and its bullet is read with it.
        let bullet = make_span("\u{2022}", 320.0, 500.0, 12.0, FontWeight::Normal);
        let item = make_span("Item text", 332.0, 500.0, 12.0, FontWeight::Normal);
        assert!(opens_its_line(&[&a, &bullet], 1));
        assert!(follows_its_bullet(&[&a, &bullet, &item], 2));
    }

    /// A run opens its line when the run read before it is on another line,
    /// and not when it is on the same one, whichever side it stands.
    #[test]
    fn test_a_run_opens_its_line_when_the_run_before_is_on_another() {
        let first = make_span("First", 72.0, 520.0, 12.0, FontWeight::Normal);
        let next = make_span("\u{2022} Next", 72.0, 500.0, 12.0, FontWeight::Normal);
        assert!(opens_its_line(&[&next], 0));
        assert!(opens_its_line(&[&first, &next], 1));
        let beside = make_span("Beside", 20.0, 500.0, 12.0, FontWeight::Normal);
        assert!(!opens_its_line(&[&beside, &next], 1));
        let blank = make_span(" ", 60.0, 500.0, 12.0, FontWeight::Normal);
        assert!(opens_its_line(&[&first, &blank, &next], 2));
    }

    /// A bold numbered label (10.45 pt), then a full-width colon in the
    /// regular face drawn fill-and-stroke (render mode 2), then a regular
    /// value: the label keeps its bold. Invented text.
    #[test]
    fn test_a_bold_label_reaching_the_converter_bold_stays_bold_before_a_stroked_colon() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, width: f32, weight: FontWeight, order: usize| {
            let mut o = make_span(text, x, 661.61, 10.45, weight);
            o.span.bbox = Rect::new(x, 661.61, width, 10.45);
            o.reading_order = order;
            o
        };
        let mut colon = run("：", 97.44, 10.45, FontWeight::Normal, 1);
        colon.span.render_mode = 2;
        let spans = vec![
            run("2.2 Karem", 53.04, 44.41, FontWeight::Bold, 0),
            colon,
            run("OT", 108.0, 13.93, FontWeight::Normal, 2),
        ];
        let html = converter.convert(&spans, &config).unwrap();
        assert!(html.contains("<strong>2.2 Karem</strong>"), "the label is bold: {html}");
    }

    /// A numbered bold label on the heading route, then a regular full-width
    /// colon and its value on the label's baseline, over body lines: the
    /// label stays bold and the colon opens the value's paragraph.
    #[test]
    fn test_a_bold_label_on_the_heading_route_stays_bold_before_a_regular_colon() {
        let html = label_and_colon_page(FontWeight::Normal);
        assert!(
            html.contains("<strong>2.2 Karem</strong>：OT"),
            "the label's bold ends at the colon: {html}"
        );
    }

    /// The same line with the colon set bold, in the label's own weight: the
    /// colon is the label's, inside its emphasis.
    #[test]
    fn test_a_colon_in_the_labels_own_weight_stays_in_the_label() {
        let html = label_and_colon_page(FontWeight::Bold);
        assert!(html.contains("2.2 Karem："), "the colon stays on the label: {html}");
        assert!(!html.contains("<strong>2.2 Karem</strong>："), "{html}");
    }

    fn label_and_colon_page(colon_weight: FontWeight) -> String {
        let converter = HtmlOutputConverter::new();
        let mut config = TextPipelineConfig::default();
        config.output.detect_headings = true;
        let run = |text: &str, x: f32, y: f32, width: f32, size: f32, weight, order: usize| {
            let mut o = make_span(text, x, y, size, weight);
            o.span.bbox = Rect::new(x, y, width, size);
            o.reading_order = order;
            o
        };
        let mut spans = vec![
            run("2. Qbyxe Kmlr", 53.04, 690.0, 90.0, 12.0, FontWeight::Bold, 0),
            run("2.2 Karem", 53.04, 661.61, 44.41, 10.45, FontWeight::Bold, 1),
            run("：", 97.44, 661.61, 10.45, 10.45, colon_weight, 2),
            run("OT", 108.0, 661.61, 13.93, 10.45, FontWeight::Normal, 3),
        ];
        for i in 0..6 {
            spans.push(run(
                "the river runs by the field and the light falls on the water",
                53.04,
                640.0 - 13.0 * i as f32,
                300.0,
                10.45,
                FontWeight::Normal,
                4 + i,
            ));
        }
        converter.convert(&spans, &config).unwrap()
    }

    /// A chart's axes: the vertical axis's `0` (8.77 pt) ends just past where
    /// the horizontal axis's first tick `10` begins, 5.51 pt lower in the same
    /// size, with its exponent `-3` (6.57 pt) raised on it. A run that size,
    /// that far off the other's baseline, is no script of it. Invented text.
    #[test]
    fn test_an_origin_label_over_a_same_size_tick_is_no_script_of_it() {
        let converter = HtmlOutputConverter::new();
        let config = TextPipelineConfig::default();
        let run = |text: &str, x: f32, y: f32, width: f32, size: f32, order: usize| {
            let mut o = make_span(text, x, y, size, FontWeight::Normal);
            o.span.bbox = Rect::new(x, y, width, size);
            o.reading_order = order;
            o
        };
        let spans = vec![
            run("0", 112.64, 143.39, 4.88, 8.77, 0),
            run("10", 116.34, 137.88, 9.75, 8.77, 1),
            run("-3", 126.03, 141.11, 5.84, 6.57, 2),
            run("0.01", 178.0, 137.88, 17.07, 8.77, 3),
        ];
        let html = converter.convert(&spans, &config).unwrap();
        assert!(!html.contains("010"), "the origin is not glued to the tick: {html}");
    }
}
