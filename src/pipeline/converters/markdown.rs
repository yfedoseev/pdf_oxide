//! Markdown output converter.
//!
//! Converts ordered text spans to Markdown format.

use crate::error::Result;
use crate::layout::{FontWeight, TextSpan};
use crate::pipeline::{OrderedTextSpan, StructRole, TextPipelineConfig};
use crate::structure::table_extractor::Table;
use crate::text::HyphenationHandler;
use regex::Regex;
use std::sync::LazyLock;

use super::line_buffer::{Line, LineBuffer};
use super::OutputConverter;

/// The longest a heading runs, in display columns
/// ([`crate::text::script_class::display_columns`]): about twenty words of
/// English, the same measure of any other script.
pub(crate) const HEADING_MAX_COLUMNS: usize = 120;
/// The longest a heading line that wraps onto the next may be, in display
/// columns: about fifteen words of English.
pub(crate) const HEADING_WRAP_MAX_COLUMNS: usize = 90;
/// The longest a heading's wrapped tail may be, in display columns: about
/// three words of English.
pub(crate) const HEADING_TAIL_MAX_COLUMNS: usize = 18;
/// The most runs one title line is read over (a bound on the work, not a
/// measure of a title: a line of more runs than this is not read as one).
const SECTION_TITLE_MAX_RUNS: usize = 16;

static RE_URL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(https?://[^\s<>\[\]]*[^\s<>\[\].,!?;:])").unwrap());
static RE_EMAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})").unwrap());

/// Whether what follows `out` is escaped by the backslashes it ends with.
fn ends_in_an_escape(out: &str) -> bool {
    out.bytes().rev().take_while(|&b| b == b'\\').count() % 2 == 1
}

/// `text`, words the page shows, with what a Markdown reader would act on
/// written as the characters they are: a `<` that opens a tag, a comment or
/// an autolink (CommonMark §6.5, §6.6) and a `![`, which loads an image as
/// soon as it is displayed (§6.4). A page's text is anyone's: passed on
/// live, it could run a script or call an address. A `<` that ends the run
/// may be followed by the rest of its tag in the next.
fn escape_live_markup(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains('<') && !text.contains("![") {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() + 8);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let next = chars.peek().copied();
        let live = match c {
            '<' => next.is_none_or(|n| n.is_ascii_alphabetic() || matches!(n, '/' | '!' | '?')),
            '!' => next == Some('['),
            _ => false,
        };
        if live && !ends_in_an_escape(&out) {
            out.push('\\');
        }
        out.push(c);
    }
    out.into()
}

/// Add `text` to `out`, where the `!` that ends the one and the `[` that
/// begins the other stay two characters and open no image.
fn push_apart_from_a_bang(out: &mut impl Line, text: &str) {
    if text.starts_with('[') && out.ends_with('!') {
        out.pop();
        if !ends_in_an_escape(out) {
            out.push('\\');
        }
        out.push('!');
    }
    out.push_str(text);
}

/// Put `out` at the start of a line before a block-level marker is written
/// into it.
///
/// A heading prefix only opens a heading at the start of a line. Written after
/// text it is three literal `#` characters welded to the preceding word, and
/// the heading it was meant to open is lost as well as the word boundary — a
/// form's reset-button label came out as `au Luxembourg### Réinitialiser`.
///
/// This is only ever additive: it inserts a newline that CommonMark requires
/// and never removes one, so a caller that already ended its line is
/// unaffected.
fn begin_block(out: &mut String) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

/// Detect markdown table separator rows like `|---|---|` or
/// `| :--- | ---: |`. A line qualifies if every `|`-delimited cell is
/// a sequence of `-` (with optional surrounding `:` for alignment) and
/// optional spaces. At least two cells required so single-pipe lines
/// (which are the very pattern we're trying to escape) do not match.
fn is_table_separator_line(line: &str) -> bool {
    let trimmed = line.trim();
    if !trimmed.starts_with('|') || !trimmed.ends_with('|') {
        return false;
    }
    // A lone `|` satisfies BOTH tests above with the same character, so the
    // interior slice below would be `[1..0]` — start past end, which panics
    //. The `cells.len() < 2` guard three lines down was meant to
    // reject this shape and never runs, because the slice comes first.
    //
    // Two characters are the minimum a separator can have (`||`), and that is
    // rejected on its cells being empty rather than here.
    if trimmed.len() < 2 {
        return false;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let cells: Vec<&str> = inner.split('|').collect();
    let is_delimiter = |cell: &&str| {
        let c = cell.trim();
        !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':')
    };
    // GitHub-flavoured Markdown allows a table of one column, whose delimiter
    // row is a single cell (`|---|`). One cell is held to three dashes, the
    // shape the renderer writes, so a lone `| - |` data row is not taken for
    // one.
    match cells.as_slice() {
        [] => false,
        [only] => is_delimiter(only) && only.chars().filter(|&ch| ch == '-').count() >= 3,
        _ => cells.iter().all(is_delimiter),
    }
}

/// Band-aid. Walk the rendered markdown line by line; for any
/// line that starts with `|` but is *not* part of a markdown table block
/// (defined as the line itself being a separator, or the next line being
/// a separator, or the previous line already classified as in-table),
/// escape the leading `|` as `\|`. Without this, stray header/footer
/// fragments leak into prose and downstream markdown parsers misread
/// them as malformed table rows, fragmenting subsequent text.
fn escape_stray_leading_pipes(s: &str) -> String {
    let lines: Vec<&str> = s.split('\n').collect();
    let mut in_table = vec![false; lines.len()];

    // First pass: classify separator lines and the lines immediately
    // above (header) and below (data rows) that are clearly part of
    // the same table block.
    for (i, line) in lines.iter().enumerate() {
        // A row of dashes reads as a separator too; the block above it has marked it
        // and the rows after it.
        if !in_table[i] && is_table_separator_line(line) {
            in_table[i] = true;
            if i > 0 && lines[i - 1].trim_start().starts_with('|') {
                in_table[i - 1] = true;
            }
            // Mark contiguous downstream data rows that also start with `|`.
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim_start().starts_with('|') {
                in_table[j] = true;
                j += 1;
            }
        }
    }

    let mut out = String::with_capacity(s.len());
    for (i, line) in lines.iter().enumerate() {
        if !in_table[i] {
            let leading_ws_len = line.len() - line.trim_start().len();
            let trimmed = &line[leading_ws_len..];
            if let Some(rest) = trimmed.strip_prefix('|') {
                out.push_str(&line[..leading_ws_len]);
                out.push_str("\\|");
                out.push_str(rest);
            } else {
                out.push_str(line);
            }
        } else {
            out.push_str(line);
        }
        if i + 1 < lines.len() {
            out.push('\n');
        }
    }
    out
}

/// Whether two heading lines read as one sentence: the first does not end
/// one and the second closes on a full stop in any script (`.`, `。`, `．`,
/// `।`, `۔`) — not a question, an exclamation or a colon, which a heading
/// may end on.
fn reads_as_one_sentence(first: &str, second: &str) -> bool {
    let first_end = first.trim_end().chars().last();
    let second_end = second.trim_end().chars().last();
    first_end.is_some_and(|c| !crate::text::sentence::ends_sentence(c) && c != ':')
        && second_end
            .is_some_and(|c| matches!(c, '.' | '\u{3002}' | '\u{FF0E}' | '\u{0964}' | '\u{06D4}'))
}

/// Whether two lines of text written without word spaces meet with none.
fn ends_without_space(first: &str, second: &str) -> bool {
    let spaceless = crate::text::script_class::is_spaceless_script_char;
    first.trim_end().chars().last().is_some_and(spaceless)
        && second.trim_start().chars().next().is_some_and(spaceless)
}

/// Heuristic for the 2-fragment wrapped-heading case used by
/// `merge_consecutive_same_level_headings`. Returns true
/// when the two heading fragments visually look like ONE heading split
/// across two lines (wrap), as opposed to two distinct same-level
/// sections.
///
/// Generic, script-agnostic signals (no English word lists):
///   1. First fragment does NOT end with a sentence-terminating
///      punctuation (`.`, `?`, `!`, and their CJK/Arabic equivalents
///      `。`, `？`, `！`, `؟`). Sentence-end is the strong split
///      signal across scripts.
///   2. AND one of:
///      a) first ends with continuation punctuation (`,`, `;`, `、`,
///         `；` — comma / semicolon variants), OR
///      b) second fragment opens with a Unicode-lowercase letter
///         (`\p{Ll}`). A wrapped heading's continuation is virtually
///         always lowercase (or non-cased in scripts that lack case)
///         while a distinct following heading typically begins with a
///         capitalized word.
fn looks_like_heading_wrap(first: &str, second: &str) -> bool {
    let first_trim = first.trim_end();
    if let Some(last) = first_trim.chars().last() {
        // A sentence end in any script.
        if crate::text::sentence::ends_sentence(last) {
            return false;
        }
        // Continuation punctuation (Latin comma/semicolon + CJK + middle dot).
        if matches!(last, ',' | ';' | '、' | '；' | '·') {
            return true;
        }
    }
    // Lowercase opener on the second fragment, Unicode-aware via
    // char.is_lowercase() (matches `\p{Ll}`).
    let second_first = second.trim_start().chars().next();
    if let Some(c) = second_first {
        if c.is_lowercase() {
            return true;
        }
    }
    false
}

/// Drop consecutive duplicate paragraphs from the final
/// markdown. Duplicates surface in reported documents when the
/// extractor emits the same content twice (once via the structure
/// pipeline, once via the plaintext fallback). Exact-match only; we
/// will not touch near-duplicates because legitimate prose can repeat
/// a short phrase.
// RETIRED from the active pipeline (see render_spans). Removes legit
// repeated content (distinct form widgets with identical labels,
// repeated headings). Kept for reference + unit-test documentation.
#[allow(dead_code)]
fn dedup_consecutive_paragraphs(s: &str) -> String {
    let paras: Vec<&str> = s.split("\n\n").collect();
    let mut out: Vec<&str> = Vec::with_capacity(paras.len());
    let mut prev_norm: Option<String> = None;
    for p in paras {
        let norm: String = p
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if norm.is_empty() {
            out.push(p);
            prev_norm = None;
            continue;
        }
        if prev_norm.as_deref() == Some(norm.as_str()) {
            // Skip — identical to the immediately-previous content paragraph.
            continue;
        }
        prev_norm = Some(norm);
        out.push(p);
    }
    out.join("\n\n")
}

/// Some spatial-grouping artifacts produce header rows
/// where every cell carries the same identifier (e.g. `| Q1'25 |
/// Q1'25 | Q1'25 | Q1'25 |`). Detect such all-identical header rows
/// (marker: the row's next line IS a markdown separator `|---|...|`)
/// and dedup so only the first cell carries the value. Conservative:
/// only fires when ALL non-empty cells are byte-identical AND there
/// are >= 3 cells (single duplicates are too ambiguous to touch).
// RETIRED from the active pipeline (see render_spans). Blanking
// "duplicate" header cells assumes the duplication is an artifact.
// Kept for reference + unit-test documentation.
#[allow(dead_code)]
fn dedup_identical_header_cells(s: &str) -> String {
    let lines: Vec<&str> = s.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let next_is_sep = i + 1 < lines.len() && is_table_separator_line(lines[i + 1]);
        let trimmed = line.trim();
        let looks_like_header = trimmed.starts_with('|') && trimmed.ends_with('|');
        if !next_is_sep || !looks_like_header {
            out.push(line.to_string());
            i += 1;
            continue;
        }
        let inner = &trimmed[1..trimmed.len() - 1];
        let cells: Vec<&str> = inner.split('|').collect();
        let non_empty: Vec<&str> = cells
            .iter()
            .map(|c| c.trim())
            .filter(|c| !c.is_empty())
            .collect();
        if non_empty.len() < 3 {
            out.push(line.to_string());
            i += 1;
            continue;
        }
        let first = non_empty[0];
        let all_same = non_empty.iter().all(|c| *c == first);
        if !all_same {
            out.push(line.to_string());
            i += 1;
            continue;
        }
        // Rewrite: keep first cell, blank the rest. Preserve cell count.
        let mut new_cells: Vec<String> = Vec::with_capacity(cells.len());
        let mut wrote_first = false;
        for cell in &cells {
            if cell.trim().is_empty() {
                new_cells.push(String::new());
            } else if !wrote_first {
                new_cells.push(format!(" {} ", cell.trim()));
                wrote_first = true;
            } else {
                new_cells.push(String::from(" "));
            }
        }
        out.push(format!("|{}|", new_cells.join("|")));
        i += 1;
    }
    out.join("\n")
}

/// Merge runs of consecutive same-level markdown
/// headings into a single heading when the run is unambiguously ONE
/// logical heading. See `looks_like_heading_wrap` for the 2-fragment
/// wrapped-heading rule; otherwise require 3+ fragments each <= 2
/// words (canonical PowerPoint word-per-heading pattern).
/// Is `line` a Markdown list-item marker line (`- `, `* `, `+ `, or an ordered
/// `N.`/`N)` marker)? Used to tighten lists.
fn is_md_list_item_line(line: &str) -> bool {
    let t = line.trim_start();
    if let Some(rest) = t
        .strip_prefix("- ")
        .or_else(|| t.strip_prefix("* "))
        .or_else(|| t.strip_prefix("+ "))
    {
        return !rest.trim().is_empty() || rest.is_empty();
    }
    // Ordered marker: leading ASCII digits then '.' or ')' then a space.
    let digits = t.bytes().take_while(|b| b.is_ascii_digit()).count();
    digits > 0
        && matches!(t.as_bytes().get(digits), Some(b'.') | Some(b')'))
        && t.as_bytes().get(digits + 1) == Some(&b' ')
}

/// Collapse blank lines that sit between two consecutive list-item marker lines
/// so the list renders tight (CommonMark §5.3) rather than loose. The span
/// flush in [`MarkdownOutputConverter::convert`] always appends a blank line
/// after each item, which would otherwise wrap every item in its own `<p>` and
/// fragment the document's list structure. Blank lines that separate a list
/// item from non-list content (the end of the list) are preserved.
fn tighten_list_items(s: &str) -> String {
    let lines: Vec<&str> = s.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        out.push(lines[i].to_string());
        if is_md_list_item_line(lines[i]) {
            // Look past blank lines to the next content line.
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim().is_empty() {
                j += 1;
            }
            // Only collapse when the next content line is also a list item AND
            // at least one blank line separated them (so we actually tighten).
            if j > i + 1 && j < lines.len() && is_md_list_item_line(lines[j]) {
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out.join("\n")
}

fn merge_consecutive_same_level_headings(s: &str) -> String {
    let lines: Vec<&str> = s.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start();
        // Capture leading `#`s, require space after.
        let level = trimmed.bytes().take_while(|&b| b == b'#').count();
        let is_heading =
            (1..=6).contains(&level) && trimmed.as_bytes().get(level).copied() == Some(b' ');
        if !is_heading {
            // A heading's first line can fail the heading test on its own
            // and stay a bold line, while its
            // wrapped last word passes: `**… for**` then `#### decisions`.
            // A line that is one whole bold run, followed by a heading it
            // wraps into, is that heading's first line.
            let bold_text = trimmed
                .trim_end()
                .strip_prefix("**")
                .and_then(|t| t.strip_suffix("**"))
                .filter(|t| {
                    !t.contains("**")
                        && crate::text::script_class::display_columns(t) <= HEADING_WRAP_MAX_COLUMNS
                });
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim().is_empty() {
                j += 1;
            }
            if let (Some(first), Some(next)) = (bold_text, lines.get(j)) {
                let next_trim = next.trim_start();
                let next_level = next_trim.bytes().take_while(|&b| b == b'#').count();
                if (1..=6).contains(&next_level)
                    && next_trim.as_bytes().get(next_level).copied() == Some(b' ')
                {
                    let next_text = next_trim[next_level + 1..].trim();
                    // Only into a heading the joined line still is: a
                    // title the line gate would refuse (`7 PSPACE-hardness …`,
                    // led by a bare number) keeps its bold line and heading.
                    let joined = format!("{} {}", first.trim(), next_text);
                    // Not two lines in capitals: at the string level a kicker
                    // (`**FILM**`) over a heading (`# DAY`) reads the same as a
                    // title's wrap; the HTML surface, which sees the geometry,
                    // joins those.
                    if crate::text::script_class::display_columns(next_text)
                        <= HEADING_TAIL_MAX_COLUMNS
                        && looks_like_heading_wrap(first, next_text)
                        && MarkdownOutputConverter::is_valid_heading_text(&joined)
                    {
                        out.push(format!(
                            "{} {} {}",
                            "#".repeat(next_level),
                            first.trim(),
                            next_text
                        ));
                        i = j + 1;
                        continue;
                    }
                }
            }
            out.push(line.to_string());
            i += 1;
            continue;
        }

        // Accumulate consecutive same-level headings separated only by
        // blank lines. No word-count gate here — policy decision is
        // made AFTER collection so the wrapped-2-fragment case (which
        // tolerates longer fragments) is reachable.
        let mut texts: Vec<String> = vec![trimmed[level + 1..].trim().to_string()];
        let mut j = i + 1;
        loop {
            // Skip blank lines.
            while j < lines.len() && lines[j].trim().is_empty() {
                j += 1;
            }
            if j >= lines.len() {
                break;
            }
            let next_trim = lines[j].trim_start();
            let next_level = next_trim.bytes().take_while(|&b| b == b'#').count();
            let next_is_heading =
                next_level == level && next_trim.as_bytes().get(next_level).copied() == Some(b' ');
            if !next_is_heading {
                break;
            }
            let next_text = next_trim[next_level + 1..].trim().to_string();
            // Hard guard: refuse to even ATTEMPT merge if any single
            // fragment is implausibly long for a heading (> 15 words).
            // That cap is high enough that no real wrapped heading
            // exceeds it, while still preventing pathological fusion.
            if crate::text::script_class::display_columns(&next_text) > HEADING_WRAP_MAX_COLUMNS {
                break;
            }
            texts.push(next_text);
            j += 1;
        }

        // Merge only when the run carries a positive continuation signal:
        // exactly 2 fragments where the FIRST ends with continuation-
        // strength punctuation (`,` or `;`) or no sentence-terminator, and
        // the second visually looks like a continuation (starts lowercase
        // or with a connector word — "and"/"or"/"the"/"with"/"of"/...).
        // This fuses the wrapped-heading shape `## Despite seasonal
        // slowdown,` + `## warehouse operations maintained...` while
        // keeping `# First Heading` / `# Second Heading` apart.
        //
        // Runs of 3+ short headings are deliberately NOT fused: at the
        // string level `# Sales / # Marketing / # Engineering` (three real
        // sections) is indistinguishable from a slide title exported one
        // word per heading, and every reference extractor keeps such runs
        // separate. Fusing destroyed genuinely distinct section headers.
        // A heading whose wrapped last words stayed a bold line
        // (`## 4.1 Experimental determination of the force` then
        // `**constant**`) takes them back.
        if texts.len() == 1 {
            // The same sentence where its second line, failing the heading
            // test alone, was left a bold line under the heading.
            let bold_line = lines.get(j).and_then(|l| {
                l.trim()
                    .strip_prefix("**")
                    .and_then(|t| t.strip_suffix("**"))
                    .filter(|t| {
                        !t.contains("**")
                            && crate::text::script_class::display_columns(t)
                                <= HEADING_WRAP_MAX_COLUMNS
                    })
            });
            if let Some(second) = bold_line.filter(|t| reads_as_one_sentence(&texts[0], t)) {
                let seam = if ends_without_space(&texts[0], second) {
                    ""
                } else {
                    " "
                };
                out.push(format!("**{}{seam}{}**", texts[0], second.trim()));
                i = j + 1;
                continue;
            }
            let tail = lines.get(j).and_then(|l| {
                l.trim()
                    .strip_prefix("**")
                    .and_then(|t| t.strip_suffix("**"))
                    .filter(|t| {
                        !t.contains("**")
                            && crate::text::script_class::display_columns(t)
                                <= HEADING_TAIL_MAX_COLUMNS
                    })
            });
            // Only a tail that reads as the title's last words: lowercase
            // letters (not a panel label `b`, a URL or `text2`), after a
            // title in mixed case (an all-capitals running head is no wrap).
            // Not a tail in capitals: at the string level a kicker or a
            // byline in capitals (`# FR` / `**FILM**`) reads the same as a
            // title's wrap; the HTML surface, which sees the geometry, joins
            // those.
            let tail = tail.filter(|t| {
                t.chars().filter(|c| c.is_alphabetic()).count() >= 4
                    && t.chars().all(|c| c.is_lowercase() || c == ' ')
                    && texts[0].chars().any(char::is_lowercase)
            });
            if let Some(tail) = tail {
                if looks_like_heading_wrap(&texts[0], tail) {
                    out.push(format!("{} {} {}", "#".repeat(level), texts[0], tail.trim()));
                    i = j + 1;
                    continue;
                }
            }
        }
        // Two lines set large that read as one sentence — the first not
        // ending one, the second closing on a full stop — are a sentence set
        // in a banner's size, not a heading and its wrap: a title does not
        // end on a full stop. Written as one bold paragraph, as the layout
        // tools that judge a block as a whole write it. A question or an
        // exclamation can be a heading and is left alone.
        if texts.len() == 2 && reads_as_one_sentence(&texts[0], &texts[1]) {
            let seam = if ends_without_space(&texts[0], &texts[1]) {
                ""
            } else {
                " "
            };
            out.push(format!("**{}{seam}{}**", texts[0], texts[1]));
            i = j;
            continue;
        }
        let wrapped_two = texts.len() == 2 && looks_like_heading_wrap(&texts[0], &texts[1]);
        if wrapped_two {
            let merged = texts.join(" ");
            let hashes = "#".repeat(level);
            out.push(format!("{} {}", hashes, merged));
            i = j;
        } else {
            out.push(line.to_string());
            i += 1;
        }
    }
    out.join("\n")
}

/// DELIBERATELY NOT a post-process filter. Initial
/// implementation regex-matched "Page N" / "N of M" / "— 12 —" at
/// the markdown stage and dropped those lines from the output. That
/// was wrong: it discards legitimate text content. If a PDF actually
/// has "Page 1" in its content stream the correct behavior is to
/// extract it, not silently delete it.
///
/// The proper fix lives upstream and follows the PDF spec
/// (ISO 32000-1:2008 §14.8.2.2 "Artifacts"). Pagination, headers,
/// and footers are supposed to be marked as `/Artifact` marked-
/// content elements; extraction can/should skip artifacts when
/// producing the document's logical text stream. For untagged PDFs
/// without artifact metadata, geometric header/footer detection at
/// extraction time (consistent y-position across pages, repeated
/// content) is the correct heuristic — not a regex that pattern-
/// matches the rendered prose.
///
/// The function is retained as a no-op stub for backward source
/// compatibility (the post-process pipeline below no longer invokes
/// it). Future work: implement the upstream artifact-skip path.
#[allow(dead_code)]
fn filter_page_number_lines(s: &str) -> String {
    s.to_string()
}

/// DELIBERATELY NOT a post-process replacement. The
/// reporter's examples (`•` → `❍`, unexpected `ī`, `Ƅ`, `ώ`) all
/// trace back to font-encoding / ToUnicode CMap misses in the
/// extractor (PARSER_WARNINGS report, 25,350 occurrences of
/// "ToUnicode CMap MISS"). Pattern-replacing codepoints at the
/// markdown layer would MODIFY the document's actual text — if a
/// PDF really uses `❍` deliberately, dropping it to `•` is content
/// corruption, not a fix.
///
/// The correct fix is upstream and follows PDF §9.10 (Extraction of
/// text content): when a Type0 font has no `/ToUnicode` CMap and no
/// recognizable Encoding, fall back to the `/CIDSystemInfo` or
/// glyph-name heuristics rather than emitting garbage codepoints.
/// The bullet symptom disappears for free once the CMap fallback
/// path is robust.
///
/// Function retained as a no-op for backward source compatibility.
#[allow(dead_code)]
fn normalize_bullet_glyphs(s: &str) -> String {
    s.to_string()
}

/// Band-aid. Detect "degenerate" markdown
/// table blocks produced by the spatial-table heuristic firing on
/// multi-column prose, and replace them with a single flowing paragraph.
///
/// A table block is considered degenerate when:
///   - >= 5 columns (typical multi-column prose run width),
///   - >= 2 data rows after the header/separator,
///   - >= 60% of non-empty cells contain a single word.
///
/// Such blocks are almost never legitimate data tables — real tables
/// average a few words per cell. The replacement is a
/// best-effort: concatenate every non-empty cell with a single space, in
/// row-major order.
// RETIRED from the active pipeline (see render_spans). Flattened a
// real country-data table. A
// markdown-layer heuristic cannot reliably distinguish a spurious
// prose "table" from a real sparse one. Kept for reference +
// unit-test documentation.
#[allow(dead_code)]
fn simplify_degenerate_tables(s: &str) -> String {
    let lines: Vec<&str> = s.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        // Detect a candidate table: header row + separator + at least one data row.
        let header = lines[i];
        if !header.trim_start().starts_with('|')
            || i + 1 >= lines.len()
            || !is_table_separator_line(lines[i + 1])
        {
            out.push(header.to_string());
            i += 1;
            continue;
        }

        // Collect the full table block.
        let mut block_end = i + 2;
        while block_end < lines.len() && lines[block_end].trim_start().starts_with('|') {
            block_end += 1;
        }
        let block = &lines[i..block_end];

        // Split each row's cells (drop the outer empty cells from the
        // leading/trailing pipes).
        let parse_row = |row: &str| -> Vec<String> {
            row.trim()
                .trim_start_matches('|')
                .trim_end_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect()
        };

        let header_cells = parse_row(header);
        let data_rows: Vec<Vec<String>> = block.iter().skip(2).map(|r| parse_row(r)).collect();

        let cols = header_cells.len();
        let data_row_count = data_rows.len();

        if cols < 5 || data_row_count < 2 {
            out.extend(block.iter().map(|l| l.to_string()));
            i = block_end;
            continue;
        }

        // Compute single-word-cell ratio among non-empty cells.
        let mut non_empty = 0usize;
        let mut single_word = 0usize;
        for cell in header_cells.iter().chain(data_rows.iter().flatten()) {
            if cell.is_empty() {
                continue;
            }
            non_empty += 1;
            if crate::text::script_class::word_count(cell) == 1 {
                single_word += 1;
            }
        }
        if non_empty == 0 {
            // Pure empty block — drop entirely.
            i = block_end;
            continue;
        }
        let single_ratio = single_word as f32 / non_empty as f32;

        if single_ratio < 0.6 {
            out.extend(block.iter().map(|l| l.to_string()));
            i = block_end;
            continue;
        }

        // Degenerate: flatten to a single paragraph.
        let mut words: Vec<String> = Vec::new();
        for cell in header_cells.iter().chain(data_rows.iter().flatten()) {
            if !cell.is_empty() {
                words.push(cell.clone());
            }
        }
        out.push(words.join(" "));
        i = block_end;
    }
    out.join("\n")
}

/// Partial band-aid. Detect runs of 2+ consecutive numeric-only
/// H1/H2 headings (e.g. `# 23,500`, `# 99.2%`, `# 87%`, `# 4.2 days`)
/// produced when a KPI dashboard's large numbers were spatially read as
/// stand-alone headings. Convert the run into a bulleted list so the
/// values render as data instead of as section titles. Conservative:
/// every heading in the run must match the numeric pattern; if any one
/// fails, the run is left alone.
fn collapse_numeric_heading_runs(s: &str) -> String {
    // Matches a heading line whose body is a short numeric/percentage/
    // currency/duration value. Allowed: digits, comma/period/colon/dash/
    // slash, `%`, `$`, `£`, `€`, optional letters for "K"/"M"/"B"/"days"/
    // "hrs"/"min"/"sec". Capped length keeps real numeric headings
    // (e.g. "# 2024 Annual Report") from matching by accident.
    static RE_NUMERIC_HEADING: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(#{1,2})\s+([\$£€]?\d[\d,.:\-/]*\s*(?:%|K|M|B|days|day|hrs|hr|min|sec)?)\s*$")
            .unwrap()
    });
    let lines: Vec<&str> = s.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        // Skip blank lines normally.
        if !RE_NUMERIC_HEADING.is_match(lines[i]) {
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }
        // Found one — look ahead for more numeric headings of the same
        // level, allowing blank-line separators.
        let level = lines[i]
            .trim_start()
            .bytes()
            .take_while(|&b| b == b'#')
            .count();
        let mut values: Vec<String> = Vec::new();
        let mut last_match_idx = i;
        let mut j = i;
        while j < lines.len() {
            if lines[j].trim().is_empty() {
                j += 1;
                continue;
            }
            let trim = lines[j].trim_start();
            let l = trim.bytes().take_while(|&b| b == b'#').count();
            if l != level {
                break;
            }
            if let Some(caps) = RE_NUMERIC_HEADING.captures(lines[j]) {
                let v = caps
                    .get(2)
                    .map(|m| m.as_str().trim().to_string())
                    .unwrap_or_default();
                if v.chars().count() > 20 {
                    break;
                }
                values.push(v);
                last_match_idx = j;
                j += 1;
            } else {
                break;
            }
        }
        if values.len() < 2 {
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }
        // Emit as a bulleted list.
        for v in &values {
            out.push(format!("- {}", v));
        }
        out.push(String::new()); // trailing blank line
        i = last_match_idx + 1;
    }
    out.join("\n")
}

/// One emphasis marker, as it appears in the output.
///
/// Named rather than written out at each site because the two are not
/// interchangeable: `*` closing against `**` is a three-asterisk run, and a
/// site that pushes the wrong one produces markdown that pairs up differently
/// than it reads. The stack in `to_markdown` holds these outermost-first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mark {
    Bold,
    Italic,
    /// GFM strikethrough, for a run under a StrikeOut annotation.
    Strike,
}

impl Mark {
    /// The bytes that open this marker.
    const fn open(self) -> &'static str {
        match self {
            Mark::Bold => "**",
            Mark::Italic => "*",
            Mark::Strike => "~~",
        }
    }

    /// The bytes that close this marker.
    const fn close(self) -> &'static str {
        match self {
            Mark::Bold => "**",
            Mark::Italic => "*",
            Mark::Strike => "~~",
        }
    }
}

// The former `coalesce_camelcase_bold_fragments` post-process is gone: at
// the string level a torn brand name (`**S alesF orce**`) is
// indistinguishable from legitimate bold prose whose second word is
// CamelCase (`**A gitHub repo**`), and the pass deleted the real spaces
// from the latter. The tear it compensated for is prevented upstream in
// span assembly, where glyph geometry (a zero raw gap between fragments)
// identifies it unambiguously.

/// Markdown output converter.
///
/// Converts ordered text spans to Markdown format with optional formatting:
/// - Bold text using `**text**` markers
/// - Italic text using `*text*` markers
/// - Heading detection based on font size (when enabled)
/// - Paragraph separation based on vertical gaps
/// - Table detection and formatting
/// - Layout preservation with whitespace
/// - URL/Email linkification
/// - Whitespace normalization
pub struct MarkdownOutputConverter {
    /// Line spacing threshold ratio for paragraph detection.
    paragraph_gap_ratio: f32,
}

/// Join runs of adjacent Markdown links that share one target.
///
/// ISO 32000-1:2008 §12.5.6.5 gives every link annotation its own `/Rect`, so a
/// producer that wraps one link across several lines has no choice but to write
/// several annotations. An encyclopedia page wraps a repository URL across five
/// infobox lines and carries five annotations, all with the same `/URI`.
///
/// Emitting one Markdown link per span turned that into
/// `[(https://sample.o](…) [rg/demos/tools.j](…) [s)](…)`, and did the same to
/// ordinary prose wherever a producer splits a phrase — `[ownCloud](…)[,](…)`
/// and `[Google Chrome](…)[/](…)[Chromium](…)`, a comma and a slash each becoming
/// their own link. The annotation matching is right; joining them is the
/// reader's job.
///
/// Two links merge only when they are **adjacent** — separated by nothing but
/// spaces or tabs — **and** name the same target. Both halves are load-bearing:
/// merging on target alone would fuse every footnote link on a page into one,
/// and merging on adjacency alone would fuse two different destinations. A line
/// break or any intervening text stops the run, which is what keeps two
/// same-target links in different paragraphs apart.
/// Parse a Markdown link `[label](uri)` starting at byte `at`, returning
/// `(label, uri, end)`.
fn parse_link(s: &str, at: usize) -> Option<(&str, &str, usize)> {
    let b = s.as_bytes();
    if b.get(at) != Some(&b'[') {
        return None;
    }
    // Labels may contain `]` only in escaped form, which the emitter does
    // not produce; take the first unescaped one.
    let close = s[at + 1..].find(']')? + at + 1;
    if b.get(close + 1) != Some(&b'(') {
        return None;
    }
    let end_paren = s[close + 2..].find(')')? + close + 2;
    Some((&s[at + 1..close], &s[close + 2..end_paren], end_paren + 1))
}

/// The text a reader sees on a Markdown line: every link `[label](uri)` and
/// image `![alt](src)` written as its label alone. A heading is judged on
/// what the page shows; a link's target is the annotation's `/URI` (ISO
/// 32000-1:2008 §12.6.4.7), not text drawn on the page.
fn link_labels(line: &str) -> std::borrow::Cow<'_, str> {
    if !line.contains("](") {
        return std::borrow::Cow::Borrowed(line);
    }
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < line.len() {
        let image = line[i..].starts_with("![");
        let at = if image { i + 1 } else { i };
        if let Some((label, _, end)) = parse_link(line, at) {
            out.push_str(label);
            i = end;
            continue;
        }
        let ch = line[i..].chars().next().expect("a char at a boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    std::borrow::Cow::Owned(out)
}

fn coalesce_adjacent_links(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < line.len() {
        if !line.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let Some((label, uri, mut end)) = parse_link(line, i) else {
            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        };

        // Absorb every following link that names the same target and is
        // separated only by spaces or tabs.
        let mut joined = label.to_string();
        loop {
            let gap_end = end
                + line[end..]
                    .find(|c: char| c != ' ' && c != '\t')
                    .unwrap_or(line.len() - end);
            let gap = &line[end..gap_end];
            match parse_link(line, gap_end) {
                Some((next_label, next_uri, next_end)) if next_uri == uri => {
                    if !gap.is_empty() {
                        joined.push(' ');
                    }
                    joined.push_str(next_label);
                    end = next_end;
                },
                _ => break,
            }
        }

        out.push('[');
        out.push_str(&joined);
        out.push_str("](");
        out.push_str(uri);
        out.push(')');
        i = end;
    }
    out
}

impl MarkdownOutputConverter {
    /// Create a new Markdown converter with default settings.
    pub fn new() -> Self {
        Self {
            paragraph_gap_ratio: 1.5,
        }
    }

    /// Create a Markdown converter with custom paragraph gap ratio.
    pub fn with_paragraph_gap(ratio: f32) -> Self {
        Self {
            paragraph_gap_ratio: ratio,
        }
    }

    /// Check if a span should be rendered as bold.
    fn is_bold(&self, span: &OrderedTextSpan, config: &TextPipelineConfig) -> bool {
        use crate::pipeline::config::BoldMarkerBehavior;

        match span.span.font_weight {
            FontWeight::Bold | FontWeight::Black | FontWeight::ExtraBold | FontWeight::SemiBold => {
                match config.output.bold_marker_behavior {
                    BoldMarkerBehavior::Aggressive => true,
                    BoldMarkerBehavior::Conservative => {
                        // Only apply bold to content-bearing text
                        span.span.text.chars().any(|c| !c.is_whitespace())
                    },
                }
            },
            _ => false,
        }
    }

    /// Check if a span should be rendered as italic.
    fn is_italic(&self, span: &OrderedTextSpan) -> bool {
        span.span.is_italic && span.span.text.chars().any(|c| !c.is_whitespace())
    }

    /// Apply linkification to text (URLs and emails).
    fn linkify(&self, text: &str) -> String {
        // Quick pre-check: skip regex for spans that can't contain URLs or emails.
        // This avoids regex overhead for ~95% of regular text spans.
        let might_have_url = text.contains("://") || text.contains("www.");
        let might_have_email = text.contains('@');

        if !might_have_url && !might_have_email {
            return text.to_string();
        }

        // URLs first, each as a range of `text`, then addresses only in what
        // lies between them: an address inside a URL just linked
        // (`https://user@host.com`) became a link nested in the link's text.
        let mut out = String::with_capacity(text.len() + 16);
        let mut last = 0;
        let urls: Vec<(usize, usize)> = if might_have_url {
            RE_URL
                .find_iter(text)
                .map(|m| {
                    // A closing parenthesis the URL does not open closes the
                    // prose around it: `(see https://example.com/spec)`.
                    let mut end = m.end();
                    let url = |end: usize| &text[m.start()..end];
                    while url(end).ends_with(')')
                        && url(end).matches(')').count() > url(end).matches('(').count()
                    {
                        end -= 1;
                    }
                    (m.start(), end)
                })
                // A URL already a markdown link's target — `[text](url)` in the
                // page's own text — is left as it is.
                .filter(|&(start, _)| !text[..start].ends_with("]("))
                .collect()
        } else {
            Vec::new()
        };
        let emails = |segment: &str, out: &mut String| {
            if might_have_email {
                out.push_str(&RE_EMAIL.replace_all(segment, |caps: &regex::Captures| {
                    let email = &caps[0];
                    format!("[{}](mailto:{})", email, email)
                }));
            } else {
                out.push_str(segment);
            }
        };
        for (start, end) in urls {
            emails(&text[last..start], &mut out);
            let url = &text[start..end];
            out.push_str(&format!("[{url}]({url})"));
            last = end;
        }
        emails(&text[last..], &mut out);
        out
    }

    /// Normalize whitespace in text.
    fn normalize_whitespace(&self, text: &str) -> String {
        // Replace multiple spaces with single space
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Detect paragraph breaks between spans based on vertical spacing.
    ///
    /// Two break signals:
    /// 1. Vertical gap larger than `paragraph_gap_ratio × line_height`
    ///    (the classic geometric heuristic).
    /// 2. The current line begins with a list marker (bullet glyph or
    ///    ordered marker) while the previous line did not — list-items
    ///    must always start a fresh paragraph regardless of how tightly
    ///    they sit under the preceding paragraph (many
    ///    untagged docs use a sub-1.5× line gap before lists, which
    ///    glues the first item to the intro sentence).
    fn is_paragraph_break(
        &self,
        current: &OrderedTextSpan,
        previous: &OrderedTextSpan,
        rhythm: &super::PageRhythm,
    ) -> bool {
        if super::chrome_meets_content(&current.span, &previous.span) {
            return true;
        }
        let line_height = current.span.font_size.max(previous.span.font_size);
        // A run that holds more than one line (lines an earlier step set in
        // one run) has its first line at its top: the gap to it is measured
        // from top to top, not from its last line's lower edge.
        let gap = if current.span.bbox.height.abs() > 1.5 * current.span.font_size.max(1.0) {
            let top = |s: &crate::layout::TextSpan| s.bbox.y + s.bbox.height.abs();
            (top(&previous.span) - top(&current.span)).abs()
        } else {
            (previous.span.bbox.y - current.span.bbox.y).abs()
        };
        if gap > rhythm.gap_limit(&previous.span, line_height, self.paragraph_gap_ratio)
            || rhythm.indent_opens(&current.span, &previous.span)
            || rhythm.short_title_before_number(&current.span, &previous.span)
        {
            return true;
        }
        // List-prefix transition guard. Bullet glyph or `1.` / `a)` /
        // `i.` ordered marker at the start of the current line, with
        // the previous line on a different baseline and not itself a
        // list item. The ordered-marker detection is conservative
        // (single digit/letter at line start) so figure captions
        // ("1.1 Foo") and years ("1986") are not promoted to lists.
        let line_changed =
            (previous.span.bbox.y - current.span.bbox.y).abs() > current.span.font_size * 0.5;
        if line_changed {
            let cur_text = current.span.text.trim_start();
            let cur_starts_list = super::span_starts_with_bullet(&current.span)
                || Self::is_ordered_list_marker(cur_text).is_some();
            let prev_text = previous.span.text.trim_start();
            let prev_starts_list = super::span_starts_with_bullet(&previous.span)
                || Self::is_ordered_list_marker(prev_text).is_some();
            if cur_starts_list && !prev_starts_list {
                return true;
            }
        }
        false
    }

    /// Detect a markdown ordered-list marker at the start of `text`.
    /// Recognises `1.`, `12.`, `a.`, `iv.`, `1)`, `a)` followed by a
    /// space. Returns the (1-based) position number when known
    /// (Roman numerals coerced to position 1 for now), or `None`.
    ///
    /// Conservative on purpose — only single digit/letter tokens at
    /// the very start of the trimmed text qualify, so figure captions
    /// like "1.1 Foo" and years like "1986" are not falsely promoted
    /// to numbered lists.
    fn is_ordered_list_marker(text: &str) -> Option<u32> {
        super::is_ordered_list_marker(text)
    }

    /// Check if a span consists of a single bullet character.
    ///
    /// Common bullet characters used in PDF documents:
    /// ► • ▪ ▸ ‣ ◦ ● ■ ◆ ○ □ ❍ ❖ ✓ ✔ ➢ ➤ 
    fn is_bullet_span(text: &str) -> bool {
        super::is_bullet_span(text)
    }

    /// Check if text starts with a bullet character (for inline bullets).
    fn starts_with_bullet(text: &str) -> bool {
        super::starts_with_bullet(text)
    }

    /// Validate that a string looks like a heading (not a paragraph or noise).
    ///
    /// Content-based guards only — no language/locale-specific keyword lists.
    pub(crate) fn is_valid_heading_text(text: &str) -> bool {
        Self::heading_text_shape(text, false, false)
    }

    /// [`is_valid_heading_text`](Self::is_valid_heading_text) for a line set
    /// at least two fifths over the body size: size is then the evidence, and
    /// the line may lead with a section number of any form (`1 Introduction`,
    /// `4.10 Summary`) before a title word.
    pub(crate) fn is_valid_large_heading_text(text: &str) -> bool {
        Self::heading_text_shape(text, true, false)
    }

    /// Is `text` a section number of one part and a full stop (`1.`, `12.`),
    /// then a title fit to be a heading (`1. Introduction`)? The value-shaped
    /// lines the shared check refuses for their leading digit (`4.2 days`) have
    /// no full stop after a single number, and their next word is a unit. A
    /// layout heuristic: the specification has no section titles outside the
    /// structure tree.
    pub(crate) fn is_a_numbered_title(text: &str) -> bool {
        let Some((number, title)) = text.trim().split_once(' ') else {
            return false;
        };
        let digits = number.strip_suffix('.').unwrap_or("");
        // One or two digits of any script, or a Roman numeral in capitals
        // (`II.`, `IV.`): the number of a one-level section.
        let numbered = (1..=2).contains(&digits.chars().count())
            && digits.chars().all(|c| crate::text::numerals::digit_value(c).is_some())
            // A Roman numeral of two letters or more (`II.`, `IV.`): a single
            // letter that is a numeral is an initial until the page holds its
            // neighbour numeral, which this text-only check cannot see.
            || (2..=4).contains(&digits.chars().count())
                && digits.chars().all(|c| matches!(c, 'I' | 'V' | 'X' | 'L' | 'C'));
        numbered
            && title.chars().next().is_some_and(|c| !c.is_lowercase())
            && Self::is_valid_heading_text(title.trim_start())
    }

    /// Whether the line opens with a number (`1`, `4.10`, `2.1.3`) and then a
    /// title word: letters, opening with a capital or a caseless letter. A
    /// value is not one: what follows it is a unit or nothing.
    fn leads_with_a_section_number(text: &str) -> bool {
        let Some((number, rest)) = text.split_once(' ') else {
            return false;
        };
        let parts: Vec<&str> = number.trim_end_matches('.').split('.').collect();
        let numeric = (1..=4).contains(&parts.len())
            && parts.iter().all(|p| {
                !p.is_empty()
                    && p.chars()
                        .all(|c| crate::text::numerals::digit_value(c).is_some())
            });
        let title_word: String = rest
            .trim_start()
            .chars()
            .take_while(|c| c.is_alphabetic())
            .collect();
        let opens = title_word.chars().next();
        let letters = title_word.chars().count();
        let caseless = opens.is_some_and(|c| !c.is_lowercase() && !c.is_uppercase());
        // A word that is all there is after the number must read as a word
        // (`Summary`), not a unit (`MHz`, `FPS`); a title of several words
        // may open with an acronym (`UK Policy`).
        let word = (caseless && letters >= 2)
            || opens.is_some_and(char::is_uppercase)
                && (letters >= 4
                    || title_word.chars().skip(1).all(char::is_lowercase) && letters >= 2);
        numeric
            && (word
                || opens.is_some_and(char::is_uppercase)
                    && rest.split_whitespace().count() >= 2
                    && letters >= 2)
    }

    /// [`is_valid_large_heading_text`](Self::is_valid_large_heading_text) for a
    /// title wrapped over several lines at its size, weight and leading
    /// (`continues_heading_line`): held to twice the length, every other
    /// test of a heading's text as it is.
    /// A title does not end as a sentence does, and does not hold a page
    /// number before the next entry's section number (`… 383 10.2 …`): the
    /// lines of a paragraph, or of a contents list, joined, are no title.
    pub(crate) fn is_valid_wrapped_title_text(text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed
            .chars()
            .last()
            .is_some_and(crate::text::sentence::ends_sentence)
        {
            return false;
        }
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        let entries_run_on = words.windows(3).any(|w| {
            w[0].chars().all(char::is_numeric)
                && Self::numbered_heading_level(&format!("{} {}", w[1], w[2])).is_some()
        });
        !entries_run_on && Self::heading_text_shape(text, true, true)
    }

    fn heading_text_shape(text: &str, large: bool, wrapped: bool) -> bool {
        #[cfg(test)]
        heading_shape_probe::tested();
        let trimmed = text.trim();
        let text_len = trimmed.chars().count();
        // Headings must be non-trivial but also not full paragraphs.
        // 200 chars is ~35 words, which safely accommodates long wrapped titles
        // while excluding paragraph-length runs that share a larger font.
        // A run of one opening or closing mark (a quote, a bracket) or a dash
        // or colon set between a heading's words is part of that heading
        // line, not a fragment.
        let one_mark = text_len == 1
            && trimmed.chars().all(|c| {
                matches!(
                    c,
                    '"' | '\''
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '«'
                        | '»'
                        | '“'
                        | '”'
                        | '‘'
                        | '’'
                        | '„'
                        | '「'
                        | '」'
                        | '『'
                        | '』'
                        | '—'
                        | '–'
                        | '‐'
                        | '-'
                        | '―'
                        | ':'
                )
            });
        if one_mark {
            return true;
        }
        // A display title wrapped over several lines is held to twice the
        // length (`wrapped`).
        let max_len = if wrapped { 400 } else { 200 };
        if !(2..=max_len).contains(&text_len) {
            return false;
        }
        // Reject a bare ordinal suffix (`st`/`nd`/`rd`/`th`) left stranded when a
        // superscript ordinal is split from its number ("May 5th" → "May 5" +
        // superscript "th"). On its own it is never a heading; promoting it emits
        // a stray "#### th" that fragments the document outline.
        if ["st", "nd", "rd", "th"]
            .iter()
            .any(|suffix| trimmed.eq_ignore_ascii_case(suffix))
        {
            return false;
        }
        // Sentence-length guards: a heading rarely exceeds 20 words and
        // almost never contains a full stop followed by more text (that's
        // a paragraph, even if it happens to be set in a larger font).
        // At most about twenty words of English, measured in display columns
        // so a heading of ideographs is held to the same length.
        let max_columns = if wrapped {
            2 * HEADING_MAX_COLUMNS
        } else {
            HEADING_MAX_COLUMNS
        };
        if crate::text::script_class::display_columns(trimmed) > max_columns {
            return false;
        }
        // Exclude runs with mid-sentence punctuation ("foo. Bar baz", in
        // any script: "Сад. Тропа", "庭。小道") — real headings don't
        // contain sentence boundaries.
        let chars: Vec<char> = trimmed.chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            if !crate::text::sentence::ends_sentence(c) {
                continue;
            }
            // A sentence end is followed by a space, but in the full-width
            // punctuation of Chinese and Japanese, which takes none: a `?`
            // or `.` inside an address or a number ends nothing.
            let full_width =
                matches!(c, '\u{3002}' | '\u{FF01}' | '\u{FF0E}' | '\u{FF1F}' | '\u{FF61}');
            // The full stop after a single letter that opens a word is an
            // initial's (`U.S. Policy`, `J. Smith`), not a sentence end.
            let initial = c == '.'
                && i >= 1
                && chars[i - 1].is_alphabetic()
                && (i == 1 || matches!(chars[i - 2], ' ' | '.'));
            if initial {
                continue;
            }
            let spaced = chars.get(i + 1) == Some(&' ');
            let after = chars[i + 1..].iter().copied().skip_while(|c| *c == ' ');
            if (spaced || full_width) && after.clone().next().is_some_and(char::is_alphabetic) {
                return false;
            }
        }

        // Reject if dominated by digits/punctuation (KPI numbers, page numbers,
        // "$100", "23.5K"). Require a minimum alphabetic ratio that scales:
        // very short strings need at least 2 letters; longer strings need
        // >=30% alphabetic characters.
        let alpha_count = trimmed.chars().filter(|c| c.is_alphabetic()).count();
        if text_len <= 8 {
            if alpha_count < 2 {
                return false;
            }
        } else if alpha_count * 10 < text_len * 3 {
            return false;
        }

        // Reject KPI-style values ("4.2 days", "+15% QoQ", "$1.2M Total"):
        // strings that LEAD with a number/sign/currency symbol are almost
        // always data values, not headings, even in a larger font. A real
        // heading leads with a word.
        //
        // A dotted section number followed by a capitalised title word
        // (`2.3 Optimization`, `4.1.2 Results`) is the one number a heading
        // leads with. A value is not one: its parts run longer or start at
        // zero (`122.0 MB`, `0.875`), and what follows is a unit, not a word
        // (`8.33 FPS)`, `3.6 MHz`). A contents line, led by its section
        // number, ends in dot leaders and a page number.
        let first = trimmed.chars().next().unwrap_or(' ');
        let section_numbered = trimmed.split_once(' ').is_some_and(|(number, rest)| {
            let parts: Vec<&str> = number.trim_end_matches('.').split('.').collect();
            let title_word: String = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .chars()
                .take_while(|c| c.is_alphabetic())
                .collect();
            let letters = title_word.chars().count();
            // A clock time is not one either (`6.00 Classic Coronation
            // Street`, `3.15 Classic Coronation`, `12.15 Animals`): a time's
            // minutes take two digits, so only single-digit later parts are
            // read as a section's.
            parts.len() >= 2
                && parts
                    .iter()
                    .all(|p| (1..=2).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit()))
                && !parts[0].starts_with('0')
                && parts[1..].iter().all(|p| p.len() == 1)
                && {
                    // A capitalised word, or a word of a script without
                    // case, which opens a title as a capital does.
                    let opens = title_word.chars().next();
                    let caseless = opens.is_some_and(|c| !c.is_uppercase() && !c.is_lowercase());
                    (caseless && letters >= 2)
                        || title_word.starts_with(char::is_uppercase)
                            && (letters >= 4
                                || title_word.chars().skip(1).all(char::is_lowercase)
                                    && letters >= 2)
                }
                && !rest.contains(". .")
        });
        if !section_numbered
            && !(large && Self::leads_with_a_section_number(trimmed))
            && (first.is_ascii_digit() || matches!(first, '+' | '-' | '$' | '€' | '£' | '¥' | '%'))
        {
            return false;
        }

        // Reject leader/rule/separator artifacts: a run of 4+ identical fill
        // characters (dot leaders, dashed rules, table separators) is TOC/table
        // furniture, never a heading — e.g. a font-listing row
        // "Embedded font--------------------Bavhavs" that a font-size tier would
        // otherwise promote (172 spurious `#` observed on one font-sample doc).
        {
            let mut run = 1usize;
            let mut prev = '\0';
            for c in trimmed.chars() {
                run = if c == prev && matches!(c, '-' | '_' | '.' | '·' | '—' | '=' | '*') {
                    run + 1
                } else {
                    1
                };
                if run >= 4 {
                    return false;
                }
                prev = c;
            }
        }

        // Reject a run that reads as a piece of a sentence rather than a
        // title: one opening lowercase and closing on a full stop. See
        // `reads_as_a_sentence_fragment`.
        if super::reads_as_a_sentence_fragment(trimmed) {
            return false;
        }

        // Reject a line ending in a hyphen: that is a mid-word line break
        // ("...three categories: com-"), i.e. a wrapped body line, not a heading.
        if trimmed.ends_with('-') {
            return false;
        }

        // Reject a lowercase-initial multi-word run: a real multi-word heading
        // leads with a capital; a lowercase start on 5+ words is a body
        // continuation wrongly caught by a font-size tier. (CJK/Arabic have no
        // case, so `is_lowercase()` is false there and those headings pass.)
        if crate::text::script_class::word_count(trimmed) >= 5 {
            if let Some(f) = trimmed.chars().find(|c| c.is_alphabetic()) {
                if f.is_lowercase() {
                    return false;
                }
            }
        }

        true
    }

    /// Whether `next` was drawn on `prev`'s baseline, within a fifth of its
    /// own size: where each was drawn, a raised mark the row snap moved onto
    /// its base's line keeps the shift it was set at
    /// ([`crate::model::TextSpan::snap_shift`]).
    fn drawn_on_one_baseline(
        prev: &crate::layout::TextSpan,
        next: &crate::layout::TextSpan,
    ) -> bool {
        ((next.bbox.y + next.snap_shift) - (prev.bbox.y + prev.snap_shift)).abs()
            < 0.2 * next.font_size
    }

    /// Re-validate every emitted heading against its COMPLETE line, demoting
    /// (dropping the `#` prefix) any that no longer reads as a heading.
    ///
    /// Heading level is decided per span (before the line's spans are
    /// concatenated), so a short span that passed [`Self::is_valid_heading_text`]
    /// can accrete a body continuation into a long, sentence-case line. This
    /// applies the same gate at line granularity — the block-level view an ML
    /// layout model would take. Demotion-only: a genuine heading always passes,
    /// so this can never remove a real heading nor create a false one.
    ///
    /// A demoted line gets back the emphasis it was emitted without:
    /// `originals` maps a heading's stripped text to the text as the page
    /// set it (`**3.1.1 Portrait des répondants**`), so a bold line taken
    /// for a heading and then refused is still bold.
    fn demote_body_like_headings(
        md: &str,
        originals: &std::collections::HashMap<String, String>,
        outline_titles: Option<&[(String, u8, f32)]>,
        confirmed: &std::collections::HashSet<String>,
        wrapped: &std::collections::HashSet<String>,
    ) -> String {
        let mut out = String::with_capacity(md.len());
        for (i, line) in md.split('\n').enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let hashes = line.bytes().take_while(|&b| b == b'#').count();
            if (1..=6).contains(&hashes) && line.as_bytes().get(hashes) == Some(&b' ') {
                let text = line[hashes + 1..].trim();
                // Its shape is judged on the text the page shows: a linked
                // title is as long as its label, not its label and address.
                let shown = link_labels(text);
                // A line set over the body by two fifths, a first or second
                // level, was judged by its size.
                if !Self::is_valid_heading_text(&shown)
                    && !(hashes <= 2 && Self::is_valid_large_heading_text(&shown))
                    && !Self::is_a_numbered_title(&shown)
                    && !super::is_outline_title(text, outline_titles)
                    && !confirmed.contains(&super::heading_key(text))
                    && !(hashes <= 2
                        && wrapped.contains(&super::heading_key(text))
                        && Self::is_valid_wrapped_title_text(&shown))
                {
                    // Demote to a paragraph line, with its emphasis back.
                    let demoted = line[hashes + 1..].trim_start();
                    out.push_str(
                        originals
                            .get(demoted.trim())
                            .map_or(demoted, String::as_str),
                    );
                    continue;
                }
            }
            out.push_str(line);
        }
        out
    }

    /// Demote a contents page's entries that came out as headings.
    ///
    /// A section-numbered heading (`2.4 Procedures when …`) with nothing but
    /// blank lines and page numbers before the next one is a contents entry,
    /// not a section: a section has its body under it. Three or more such
    /// headings in a row are a contents list and are demoted to the lines
    /// the page set, emphasis and all.
    fn demote_contents_runs(
        md: &str,
        originals: &std::collections::HashMap<String, String>,
        outline_titles: Option<&[(String, u8, f32)]>,
        confirmed: &std::collections::HashSet<String>,
    ) -> String {
        let lines: Vec<&str> = md.split('\n').collect();
        let heading_text = |l: &str| -> Option<String> {
            let t = l.trim_start();
            let hashes = t.bytes().take_while(|&b| b == b'#').count();
            ((1..=6).contains(&hashes) && t.as_bytes().get(hashes) == Some(&b' '))
                .then(|| t[hashes + 1..].trim().to_string())
        };
        let numbered = |text: &str| {
            text.split_once(' ').is_some_and(|(n, _)| {
                n.contains('.')
                    && n.trim_end_matches('.')
                        .split('.')
                        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            })
        };
        // A line that may sit between two contents entries: blank, or a page
        // number.
        let filler = |l: &str| {
            let t = l.trim().trim_matches('*');
            t.is_empty() || (t.len() <= 4 && t.bytes().all(|b| b.is_ascii_digit()))
        };
        let mut demote = vec![false; lines.len()];
        let mut run: Vec<usize> = Vec::new();
        let flush = |run: &mut Vec<usize>, demote: &mut Vec<bool>| {
            if run.len() >= 3 {
                for &k in run.iter() {
                    demote[k] = true;
                }
            }
            run.clear();
        };
        for (k, line) in lines.iter().enumerate() {
            match heading_text(line) {
                // A title the document's outline names is a section, not a
                // contents entry.
                Some(text)
                    if numbered(&text)
                        && !super::is_outline_title(&text, outline_titles)
                        && !confirmed.contains(&super::heading_key(&text)) =>
                {
                    run.push(k)
                },
                _ if filler(line) => {},
                _ => flush(&mut run, &mut demote),
            }
        }
        flush(&mut run, &mut demote);
        lines
            .iter()
            .enumerate()
            .map(|(k, line)| {
                if !demote[k] {
                    return line.to_string();
                }
                let text = heading_text(line).unwrap_or_default();
                originals.get(&text).cloned().unwrap_or(text)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Per span, the markdown column the list item it marks starts at (0 for a
    /// span that is not a marker, or for a top-level item); see
    /// [`list_marker_depths`](super::list_marker_depths). Only a run that
    /// opens its line can be an item's marker: a run that looks like one
    /// further along a line is text of that line.
    fn span_list_depths(spans: &[&OrderedTextSpan]) -> Vec<usize> {
        let opens_its_line = |i: usize| {
            let s = &spans[i].span;
            let em = s.font_size.max(1.0);
            !spans[..i]
                .iter()
                .rev()
                .take_while(|o| (o.span.bbox.y - s.bbox.y).abs() <= 0.5 * em)
                .any(|o| {
                    !o.span.text.trim().is_empty()
                        && o.span.bbox.x + o.span.bbox.width <= s.bbox.x + 0.5
                        && o.span.bbox.x < s.bbox.x
                })
        };
        let mut at: Vec<usize> = Vec::new();
        for (i, s) in spans.iter().enumerate() {
            let t = s.span.text.trim_start();
            // A tagged item's number drawn as a run of its own (`1.`) is its
            // marker too.
            let bare_tagged_number = super::is_list_item_role(s.struct_role)
                && Self::is_ordered_list_marker(&format!("{} x", t.trim_end())).is_some();
            if (super::span_starts_with_bullet(&s.span)
                || Self::is_ordered_list_marker(t).is_some()
                || bare_tagged_number)
                && opens_its_line(i)
            {
                at.push(i);
            }
        }
        let markers: Vec<super::ListMarker> = at
            .iter()
            .enumerate()
            .map(|(m, &i)| {
                let s = &spans[i].span;
                let end = at.get(m + 1).copied().unwrap_or(spans.len());
                // The item's own text: the runs after the marker, up to the
                // next marker, that stay right of it and a line pitch apart.
                let mut bottom = s.bbox.y;
                for o in spans[i + 1..end].iter().map(|o| &o.span) {
                    let drop = bottom - o.bbox.y;
                    if o.bbox.x < s.bbox.x - 3.0 || drop > 1.6 * s.font_size.max(1.0) {
                        break;
                    }
                    bottom = bottom.min(o.bbox.y);
                }
                let t = s.text.trim_start();
                let width = if super::span_starts_with_bullet(&spans[i].span) {
                    2
                } else {
                    t.split_whitespace().next().map_or(2, |w| w.chars().count()) + 1
                };
                super::ListMarker {
                    x: s.bbox.x,
                    y: s.bbox.y,
                    size: s.font_size,
                    bottom,
                    width,
                }
            })
            .collect();
        let mut column = vec![0usize; spans.len()];
        for (&i, (_, c)) in at.iter().zip(super::list_marker_depths(&markers)) {
            column[i] = c;
        }
        column
    }

    /// The left and right edges of each line `sorted` sets, with its largest
    /// size and its first run's baseline: consecutive runs on one baseline
    /// (within 0.3 of the larger size) and under two ems apart, so two
    /// columns' lines on one baseline are two.
    pub(crate) fn line_extents(sorted: &[&OrderedTextSpan]) -> Vec<(f32, f32, f32, f32)> {
        let mut lines: Vec<(f32, f32, f32, f32)> = Vec::new();
        let mut prev: Option<&crate::layout::TextSpan> = None;
        for o in sorted {
            let s = &o.span;
            let (l, r) = (s.bbox.x, s.bbox.x + s.bbox.width);
            if !(l.is_finite() && r.is_finite()) {
                continue;
            }
            let same_line = prev.is_some_and(|p| {
                let em = p.font_size.max(s.font_size).max(1.0);
                (p.bbox.y - s.bbox.y).abs() <= 0.3 * em
                    && lines.last().is_some_and(|line| l - line.1 <= 2.0 * em)
            });
            match lines.last_mut() {
                Some(line) if same_line => {
                    line.0 = line.0.min(l);
                    line.1 = line.1.max(r);
                    line.2 = line.2.max(s.font_size);
                },
                _ => lines.push((l, r, s.font_size, s.bbox.y)),
            }
            prev = Some(s);
        }
        lines
    }

    /// Whether `next`, the first run of a new line, continues the heading
    /// whose line `before` ends with (`line` is its text so far): the same
    /// size and weight, one heading-leading below (0.6 to under 1.4 ems), the
    /// two lines flush on the left (or under the title's text past its
    /// number) or the right edge or centred alike within half an em, and the
    /// line above not ending on a full stop. Flush left,
    /// the line above also fills a good part of its column's measure
    /// (`line_extents`: the page's lines, left and right edges).
    pub(crate) fn continues_heading_line(
        before: &[&OrderedTextSpan],
        next: &crate::layout::TextSpan,
        line: &str,
        line_extents: &[(f32, f32, f32, f32)],
    ) -> bool {
        let Some(last) = before.last().map(|o| &o.span) else {
            return false;
        };
        let size = last.font_size.max(1.0);
        if (next.font_size - last.font_size).abs() > size * 0.05
            || next.font_weight.is_bold() != last.font_weight.is_bold()
            // A line that closes a sentence (or a question, an exclamation)
            // closes the heading: two stacked titles each ending one are two.
            || line.trim_end().ends_with([
                '.', '?', '!', '\u{2026}', '\u{037E}', '\u{061F}', '\u{0964}', '\u{3002}',
                '\u{FF1F}', '\u{FF01}',
            ])
        {
            return false;
        }
        let drop = last.bbox.y - next.bbox.y;
        // A title wrapped onto a second line is set at its own leading, about
        // an em; headings stacked one under another stand further apart.
        if !(size * 0.6..size * 1.4).contains(&drop) {
            return false;
        }
        // The extent of the line above: its runs on `last`'s baseline.
        let (mut left, mut right) = (last.bbox.x, last.bbox.x + last.bbox.width);
        for o in before.iter().rev().take(64) {
            let s = &o.span;
            if (s.bbox.y - last.bbox.y).abs() > size * 0.3 {
                break;
            }
            left = left.min(s.bbox.x);
            right = right.max(s.bbox.x + s.bbox.width);
        }
        // The new line's own extent is its first run's, all a check of one
        // run's edges can see: the left edge and, for a line of one run,
        // the right and the centre.
        let (n_left, n_right) = (next.bbox.x, next.bbox.x + next.bbox.width);
        let tol = size * 0.5;
        // Or set under the title's text past its section number: a hanging
        // indent, the line above's later run standing where the new one does.
        let hangs = before
            .iter()
            .rev()
            .take(64)
            .map(|o| &o.span)
            .take_while(|s| (s.bbox.y - last.bbox.y).abs() <= size * 0.3)
            .any(|s| s.bbox.x > left + tol && (s.bbox.x - n_left).abs() <= tol);
        let flush_left = (n_left - left).abs() <= tol || hangs;
        // Right-aligned or centred alike, the left edges apart: a title set
        // as a display, its breaks the designer's.
        if !flush_left {
            return (n_right - right).abs() <= tol
                || ((n_left + n_right) / 2.0 - (left + right) / 2.0).abs() <= tol;
        }
        // Flush left at the heading's own leading, in its size and weight,
        // as a stack of separate headings (a menu, a form's part titles) is
        // too. The line above wrapped when the next line's first word would
        // not have fitted after it before its column's right edge, or when it
        // fills most of that measure (a title balanced by hand); a title its
        // designer broke after a colon goes on too (an orthographic
        // convention, ASCII and full-width colons only: a layout heuristic,
        // not a rule of the specification). Two stacked titles that each close
        // a sentence or a question are two, as tested above. The column is the body lines under the heading that start where
        // it does (the nearest few, within a dozen of its ems: a full-measure
        // abstract elsewhere on the page is another block), else every line
        // that starts there.
        let starts_here = |&&(l, _, _, _): &&(f32, f32, f32, f32)| (l - left).abs() <= tol;
        let mut below: Vec<(f32, f32)> = line_extents
            .iter()
            .filter(starts_here)
            .filter(|&&(_, _, fs, y)| {
                fs < 0.98 * size && y < next.bbox.y && next.bbox.y - y <= 12.0 * size
            })
            .map(|&(_, r, _, y)| (y, r))
            .collect();
        below.sort_by(|a, b| crate::utils::safe_float_cmp(b.0, a.0));
        let body_right = below
            .iter()
            .take(6)
            .map(|&(_, r)| r)
            .fold(f32::NEG_INFINITY, f32::max);
        let column_right = if body_right.is_finite() {
            body_right
        } else {
            line_extents
                .iter()
                .filter(starts_here)
                .map(|&(_, r, _, _)| r)
                .fold(right, f32::max)
        };
        let measure = column_right - left;
        // A line of a script set without word spaces (Han, kana, Thai, Lao,
        // Khmer, Myanmar: UAX #14) breaks between any two glyphs: its first
        // glyph is what would have had to fit.
        let chars = next.text.chars().count().max(1) as f32;
        let first_word = next.text.split_whitespace().next().unwrap_or("");
        let first_word_chars = if first_word
            .chars()
            .next()
            .is_some_and(crate::text::script_class::is_spaceless_script_char)
        {
            first_word.chars().count().min(1)
        } else {
            first_word.chars().count()
        };
        let first_word_width = next.bbox.width * first_word_chars as f32 / chars;
        line.trim_end().ends_with([':', '\u{FF1A}'])
            || right + size * 0.25 + first_word_width > column_right - tol
            || right - left >= 0.6 * measure
    }

    /// Append a `- ` list marker to `line`, prefixed with the nesting
    /// indent (`column` spaces: the content column of the parent item,
    /// CommonMark 0.31 §5.2) when `line` is empty (i.e. at the start of a
    /// fresh list line — mid-line bullets are left unindented). A flat list
    /// yields an empty indent.
    fn push_list_marker(line: &mut LineBuffer, column: usize) {
        if line.is_empty() {
            line.push_str(&" ".repeat(column));
        }
        line.push_str("- ");
    }

    /// The marker of a tagged list item whose label does not supply one, as
    /// its list's `/ListNumbering` (§14.8.5.5, Table 347) declares: none for
    /// `None`, the item's number in the declared style for an ordered list
    /// (`item_no` counts the list's items so far), and a bullet otherwise —
    /// for a bullet numbering and for a list that declares none.
    fn push_declared_list_marker(
        line: &mut LineBuffer,
        depth: usize,
        numbering: Option<crate::structure::ListNumbering>,
        item_no: &mut u32,
    ) {
        use crate::structure::ListNumbering;
        match numbering {
            Some(ListNumbering::None) => {},
            Some(n) if n.is_ordered() => {
                *item_no += 1;
                if line.is_empty() {
                    line.push_str(&" ".repeat(depth));
                }
                line.push_str(&format!("{}. ", super::list_ordinal(n, *item_no)));
            },
            _ => Self::push_list_marker(line, depth),
        }
    }

    /// A paragraph with its surrounding white space removed, except the
    /// leading indent of a list item: that indent is the item's nesting
    /// depth (see [`push_list_marker`](Self::push_list_marker)), and each item
    /// is a paragraph of its own once the items are set a paragraph gap apart.
    fn trim_paragraph(para: &str) -> &str {
        let trimmed = para.trim();
        if !is_md_list_item_line(trimmed) {
            return trimmed;
        }
        let body = para.trim_start_matches('\n').trim_end();
        let indent = body.len() - body.trim_start_matches(' ').len();
        // One stray space is no indent: a child item stands at least two
        // columns in.
        &body[usize::from(indent == 1)..]
    }

    /// Flush-time trim that preserves a list item's leading indent. Identical
    /// to `str::trim()` for every non-list line, but keeps leading spaces when
    /// the trimmed content is a markdown list marker — so nesting
    /// survives the line flush. Inert on flat lists (their indent is empty).
    /// The line to write for a flushed one: a line of code keeps its leading
    /// indent, any other loses the white space it was assembled with.
    fn flush_code_or_line(s: &str, code: bool) -> &str {
        if code {
            s.trim_end()
        } else {
            Self::flush_line(s)
        }
    }

    fn flush_line(s: &str) -> &str {
        let te = s.trim_end();
        if is_md_list_item_line(te) {
            te
        } else {
            te.trim_start()
        }
    }

    /// The text after a typed list marker — a hyphen, en dash or asterisk
    /// followed by a space — that `text` begins with, or `None`.
    fn strip_typed_list_marker(text: &str) -> Option<&str> {
        let t = text.trim_start();
        let mut chars = t.chars();
        let marker = chars.next()?;
        let rest = chars.as_str();
        (matches!(marker, '-' | '\u{2013}' | '*') && rest.starts_with(char::is_whitespace))
            .then(|| rest.trim_start())
            .filter(|r| !r.is_empty())
    }

    /// Strip the leading bullet character from text, returning the rest.
    fn strip_bullet(text: &str) -> &str {
        let t = text.trim_start();
        // Bullet characters are single Unicode code points; skip first char
        if super::starts_with_bullet_glyph(t) {
            let mut chars = t.chars();
            let bullet = chars.next(); // skip bullet
            let rest = chars.as_str();
            // The same glyph drawn once more beside itself (a faux-bold
            // bullet) is the one marker. A longer run of the glyph is
            // content (a rating row of dots), so it keeps its glyphs.
            let repeat = bullet.and_then(|b| rest.strip_prefix(b));
            match repeat {
                Some(more) if !bullet.is_some_and(|b| more.starts_with(b)) => more.trim_start(),
                _ => rest.trim_start(),
            }
        } else {
            text
        }
    }

    /// Detect heading level from the span's font size relative to the
    /// document's body size (caller-provided, typically the mode of
    /// observed sizes). Ratios: H1 >=1.8x, H2 >=1.4x, H3 >=1.2x, or
    /// H4 for bold at >=1.05x.
    ///
    /// The bold-threshold tier exists for documents whose section
    /// headings are set in the same family as body text but bumped by
    /// only a few percent of point size — common in corporate manuals
    /// (technical
    /// docs). Without the bold gate this would over-promote
    /// emphasised inline phrases.
    fn heading_level_ratio(&self, span: &OrderedTextSpan, base_font_size: f32) -> Option<u8> {
        if base_font_size <= 0.0 {
            return None;
        }
        let size_ratio = span.span.font_size / base_font_size;
        // Bold, not a semibold cut: a heading set only a few percent over the
        // body stands out by weight, and a semibold part title a point over
        // a regulations volume's 8 pt body is a bold paragraph, its wrapped
        // last line torn off when the rest was made a heading. Asked first:
        // most runs are body text, and the tests of the text only refuse.
        let level = super::heading_level_for_ratio(
            size_ratio,
            super::is_heading_weight(span.span.font_weight),
        )?;
        let text = span.span.text.trim();
        (Self::is_valid_heading_text(text)
            || size_ratio >= 1.4 && Self::is_valid_large_heading_text(text)
            || Self::is_a_numbered_title(text))
        .then_some(level)
    }

    /// Whether the run at `at` is a contents entry by what follows it on its
    /// baseline, in any reading order: the nearest run to its right holds no
    /// letter, and is leaders (one mark repeated, three times or more), or a
    /// page number of numerals alone ending at the page's right text
    /// edge, with no lettered run between. A layout heuristic: a page number
    /// in letters (front matter's roman numerals) or a contents page of two
    /// columns is not recognised. Then a numbered run points at its section (§14.8.4.2
    /// TOCI: an entry carries its reference), not the section's title. A mark
    /// of the other column (a bullet, an equation's number, a table's figure)
    /// is neither.
    pub(crate) fn baseline_runs_on_in_marks(sorted: &[&OrderedTextSpan], at: usize) -> bool {
        let marks = Self::entry_marks(sorted, at, 0..sorted.len(), Self::page_right(sorted));
        marks.leaders || marks.page_number
    }

    /// The right text edge of the page: the furthest right any run ends.
    fn page_right(sorted: &[&OrderedTextSpan]) -> f32 {
        sorted
            .iter()
            .map(|o| o.span.bbox.x + o.span.bbox.width)
            .filter(|r| r.is_finite())
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// What follows the run at `at` on its baseline (see
    /// `baseline_runs_on_in_marks`), looking only at the runs `near` lists:
    /// leaders, or a page number at the right edge `page_right`.
    fn entry_marks(
        sorted: &[&OrderedTextSpan],
        at: usize,
        near: impl IntoIterator<Item = usize>,
        page_right: f32,
    ) -> EntryMarks {
        let Some(this) = sorted.get(at).map(|s| &s.span) else {
            return EntryMarks::default();
        };
        let em = this.font_size.max(1.0);
        let end = this.bbox.x + this.bbox.width;
        let on_line = |s: &crate::layout::TextSpan| {
            (s.bbox.y - this.bbox.y).abs() < 0.3 * em && s.bbox.x >= end - 0.5 * em
        };
        let mut after: Vec<&crate::layout::TextSpan> = near
            .into_iter()
            .filter(|&k| k != at)
            .filter_map(|k| sorted.get(k))
            .filter(|o| !o.span.text.trim().is_empty() && on_line(&o.span))
            .map(|o| &o.span)
            .collect();
        after.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
        // The entry's title goes on through runs drawn against it with no
        // word space between (a symbol in another font, a raised script, a
        // footnote's mark): what follows the title is the first run after a
        // gap, or the first run that opens with a mark (leaders set against
        // the title's last letter).
        let mut title_end = end;
        let mut first = 0;
        while let Some(s) = after.get(first) {
            let abuts = s.bbox.x - title_end < 0.25 * em;
            // A run opening with a mark is the leaders (with the page
            // number, when the run carries it).
            let opens_with_a_mark = s
                .text
                .trim_start()
                .starts_with(|c: char| !c.is_alphanumeric());
            if !abuts || opens_with_a_mark {
                break;
            }
            title_end = title_end.max(s.bbox.x + s.bbox.width);
            first += 1;
        }
        let after = &after[first..];
        let Some(&next) = after.first() else {
            return EntryMarks::default();
        };
        let text = next.text.trim();
        if text.chars().any(char::is_alphabetic) {
            return EntryMarks::default();
        }
        // Leaders: one mark repeated (dots, middle dots, an ellipsis glyph,
        // underscores — whichever the page draws), at least three times,
        // and the page number when the run carries it too.
        let mut marks: Vec<char> = text
            .trim_end_matches(|c: char| c.is_numeric() || c.is_whitespace())
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        // Leaders drawn one mark to a run: the runs of that one mark that
        // follow each other along the baseline, each within two ems of the
        // last, are one leader, reaching as far as the last of them; a page
        // number after them ends the entry as it would in the leaders' run.
        let mut reach = next.bbox.x + next.bbox.width;
        let mut ends_in_number = text.trim_end().ends_with(char::is_numeric);
        let mut last = next;
        if marks.len() == 1 && !ends_in_number {
            let mark = marks[0];
            for &s in &after[1..] {
                if s.bbox.x - reach > 2.0 * em {
                    break;
                }
                let t = s.text.trim();
                if !t.is_empty() && t.chars().all(|c| c == mark || c.is_whitespace()) {
                    marks.extend(t.chars().filter(|c| !c.is_whitespace()));
                    reach = reach.max(s.bbox.x + s.bbox.width);
                    continue;
                }
                if t.chars().all(char::is_numeric) {
                    ends_in_number = true;
                    last = s;
                }
                break;
            }
        }
        // Close by (four ems), or reaching toward the right edge: a placeholder
        // cell of dashes far along a table's row and short of it is no leader.
        let repeated = marks.len() >= 3 && marks.iter().all(|&c| c == marks[0]);
        // A page number: numerals of any script, ending at the right text
        // edge of the page.
        let at_right_edge = (last.bbox.x + last.bbox.width - page_right).abs() <= em;
        let page_number = text.chars().all(char::is_numeric) && at_right_edge;
        // Leaders reach toward the page number: close to the entry, or running
        // to within three ems of the page's right text edge.
        let reaches_right = reach >= page_right - 3.0 * em;
        // A run of leaders is long (six ems or more); a placeholder of a few
        // dashes in a table's cell is short.
        let long_run = reach - next.bbox.x >= 6.0 * em;
        // Leaders left mostly undrawn (a scanned contents page keeps a dot or
        // two of them): a mark or a few of one mark, standing six ems or more
        // past the title and followed by the page number at the right text
        // edge.
        let sparse = !marks.is_empty()
            && marks.iter().all(|&c| c == marks[0])
            && next.bbox.x - end >= 6.0 * em
            && ends_in_number
            && at_right_edge;
        let leaders = sparse
            || repeated
                && (next.bbox.x - end <= 4.0 * em
                    || long_run
                    || reaches_right
                    || ends_in_number && at_right_edge);
        EntryMarks {
            leaders,
            page_number,
        }
    }

    /// Is the run at `at` followed on its baseline, within three ems of its
    /// end, by a run of numerals alone (one to four digits)? A contents
    /// entry set without leaders: its section number, its title, its page
    /// number just after it. A section title has nothing after it on its
    /// line but its own words. A layout heuristic.
    pub(crate) fn page_number_follows(sorted: &[&OrderedTextSpan], at: usize) -> bool {
        let Some(this) = sorted.get(at).map(|s| &s.span) else {
            return false;
        };
        let em = this.font_size.max(1.0);
        let end = this.bbox.x + this.bbox.width;
        sorted
            .iter()
            .skip(at + 1)
            .take(4)
            .map(|s| &s.span)
            .find(|n| !n.text.trim().is_empty())
            .is_some_and(|n| {
                let t = n.text.trim();
                (n.bbox.y - this.bbox.y).abs() < 0.3 * em
                    && n.bbox.x >= end - 0.25 * em
                    && n.bbox.x - end <= 3.0 * em
                    && (1..=4).contains(&t.chars().count())
                    && t.chars().all(|c| c.is_ascii_digit())
            })
    }

    /// Does the sentence the run at `at` opens go on into the next line of the
    /// page: a line of the same size and weight under it, at its left edge (or
    /// set in by a hanging indent under a line that fills the measure) and
    /// one line pitch down, that is not itself a numbered title? Then the run
    /// is the first line of a body paragraph, and what it opens with is no
    /// evidence of a heading. A layout heuristic: the specification has no
    /// headings outside the structure tree.
    pub(crate) fn sentence_runs_on(sorted: &[&OrderedTextSpan], at: usize) -> bool {
        let Some(this) = sorted.get(at).map(|s| &s.span) else {
            return false;
        };
        let em = this.font_size.max(1.0);
        sorted
            .iter()
            .skip(at + 1)
            .map(|s| &s.span)
            .find(|n| (n.bbox.y - this.bbox.y).abs() > 0.5 * em)
            .is_some_and(|n| {
                let drop = this.bbox.y - n.bbox.y;
                // At its left edge; or, the line filling the measure to the
                // next line's right edge, set in from it by a hanging indent
                // of up to two ems: a wrapped item's first line.
                let at_left = (n.bbox.x - this.bbox.x).abs() <= em;
                let wrapped = (this.bbox.x + this.bbox.width - (n.bbox.x + n.bbox.width)).abs()
                    <= em
                    && n.bbox.x >= this.bbox.x - 0.5 * em
                    && n.bbox.x - this.bbox.x <= 2.0 * em;
                drop > 0.0
                    && drop <= 1.6 * em
                    && (n.font_size - this.font_size).abs() <= 0.1
                    && n.font_weight == this.font_weight
                    && (at_left || wrapped)
                    && Self::numbered_heading_level(&n.text).is_none()
            })
    }

    /// The block of large type the run at `at` belongs to, as the first and
    /// last index of its runs: the runs before and after it in one size and
    /// weight, each on its neighbour's baseline or one line pitch (up to 1.6
    /// ems) away. A pull quote wrapped over three lines opens with its mark
    /// on the first and closes on the last.
    fn large_type_block(sorted: &[&OrderedTextSpan], at: usize) -> (usize, usize) {
        let joins = |a: &crate::layout::TextSpan, b: &crate::layout::TextSpan| {
            let em = a.font_size.max(1.0);
            let drop = a.bbox.y - b.bbox.y;
            (a.font_size - b.font_size).abs() <= 0.1
                && a.font_weight == b.font_weight
                && (drop.abs() <= 0.5 * em || drop > 0.5 * em && drop <= 1.6 * em)
        };
        let mut first = at;
        while first > 0
            && at - first < SECTION_TITLE_MAX_RUNS
            && joins(&sorted[first - 1].span, &sorted[first].span)
        {
            first -= 1;
        }
        let mut last = at;
        while last + 1 < sorted.len()
            && last - at < SECTION_TITLE_MAX_RUNS
            && joins(&sorted[last].span, &sorted[last + 1].span)
        {
            last += 1;
        }
        (first, last)
    }

    /// Whether the line `at` belongs to is a pull quote: a block of large
    /// type (see [`Self::large_type_block`]) wrapped in a pair of quotation
    /// marks from its first line to its last, and either set in italics,
    /// followed by an attribution (a smaller line under it that opens with a
    /// dash), or set between two lines of smaller body type above and below
    /// it, within three ems and across the same stretch of the page, and set
    /// in from them by an em: a quotation lifted out into a paragraph's run. The marks alone decide
    /// nothing: a title may be a quotation. A layout heuristic: the
    /// specification has no pull quotes outside the structure tree.
    pub(crate) fn is_pull_quote(sorted: &[&OrderedTextSpan], at: usize) -> bool {
        let Some(this) = sorted.get(at).map(|s| &s.span) else {
            return false;
        };
        let (first, last) = Self::large_type_block(sorted, at);
        let opening = sorted[first].span.text.trim();
        let closing = sorted[last].span.text.trim();
        let (Some(open), Some(close)) = (opening.chars().next(), closing.chars().next_back())
        else {
            return false;
        };
        let pair = match open {
            '"' => close == '"',
            '\u{201C}' | '\u{201E}' => matches!(close, '\u{201D}' | '\u{201C}'),
            '\u{2018}' | '\u{201A}' => matches!(close, '\u{2019}' | '\u{2018}'),
            '\u{00AB}' => close == '\u{00BB}',
            '\u{00BB}' => close == '\u{00AB}',
            '\u{2039}' => close == '\u{203A}',
            '\u{300C}' => close == '\u{300D}',
            '\u{300E}' => close == '\u{300F}',
            _ => false,
        };
        if !pair || first == last && opening.chars().count() < 2 {
            return false;
        }
        if sorted[first..=last].iter().all(|s| s.span.is_italic) {
            return true;
        }
        let em = this.font_size.max(1.0);
        let top = &sorted[first].span;
        let bottom = &sorted[last].span;
        let attributed = sorted
            .iter()
            .skip(last + 1)
            .take(SECTION_TITLE_MAX_RUNS)
            .map(|s| &s.span)
            .find(|n| !n.text.trim().is_empty() && (n.bbox.y - bottom.bbox.y).abs() > 0.5 * em)
            .is_some_and(|n| {
                let drop = bottom.bbox.y - n.bbox.y;
                drop > 0.0
                    && drop <= 3.0 * em
                    && n.font_size < this.font_size * 0.85
                    && n.text
                        .trim_start()
                        .starts_with(['\u{2014}', '\u{2013}', '\u{2015}', '-', '~'])
            });
        if attributed {
            return true;
        }
        let (left, right) = sorted[first..=last]
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), s| {
                (l.min(s.span.bbox.x), r.max(s.span.bbox.x + s.span.bbox.width))
            });
        // The block is inset from the body lines beside it by an em of
        // their type or more, on the left or on the right: a pull quote is
        // set in from the column's measure, a section title set at a line's
        // place starts at the column's edge.
        let body_line = |n: &crate::layout::TextSpan, gap: f32| {
            let body_em = n.font_size.max(1.0);
            gap > 0.5 * em
                && gap <= 3.0 * em
                && n.font_size <= this.font_size * 0.85
                && n.bbox.x < right
                && n.bbox.x + n.bbox.width > left
                && (left >= n.bbox.x + body_em || right <= n.bbox.x + n.bbox.width - body_em)
        };
        let above = sorted[..first]
            .iter()
            .rev()
            .take(SECTION_TITLE_MAX_RUNS)
            .map(|s| &s.span)
            .find(|n| !n.text.trim().is_empty() && (n.bbox.y - top.bbox.y).abs() > 0.5 * em)
            .is_some_and(|n| body_line(n, n.bbox.y - top.bbox.y));
        let below = sorted
            .iter()
            .skip(last + 1)
            .take(SECTION_TITLE_MAX_RUNS)
            .map(|s| &s.span)
            .find(|n| !n.text.trim().is_empty() && (n.bbox.y - bottom.bbox.y).abs() > 0.5 * em)
            .is_some_and(|n| body_line(n, bottom.bbox.y - n.bbox.y));
        above && below
    }

    /// Whether the run at `at`, a heading by its weight alone (the fourth
    /// level: bold, under a fifth over the body), is a byline: a line of
    /// names or credits set directly under a headline, part of the
    /// headline's block, not a section the page opens. The block of lines
    /// the run belongs to (see [`Self::large_type_block`]) is judged by its
    /// first line, so a byline wrapped onto a second line is one byline:
    ///
    /// - the nearest line above that first line is a headline, set at least
    ///   four fifths larger (a display size over the byline's), its baseline
    ///   no more than one and a fifth of its own size above (the headline's
    ///   line pitch: a section's title stands further off), across the same
    ///   stretch of the page;
    /// - and the byline's style (its size, weight and slant) is set nowhere
    ///   else on the page. A section's sub-headings recur in one style, the
    ///   first of them sometimes right under the page's title; a byline is
    ///   set once under its headline.
    ///
    /// A layout heuristic: the specification has no bylines outside the
    /// structure tree.
    pub(crate) fn stands_under_a_headline(
        sorted: &[&OrderedTextSpan],
        at: usize,
        level: u8,
    ) -> bool {
        if level != 4 || at >= sorted.len() {
            return false;
        }
        let (first, last) = Self::large_type_block(sorted, at);
        let this = &sorted[first].span;
        let em = this.font_size.max(1.0);
        let under_a_headline = sorted[..first]
            .iter()
            .rev()
            .take(SECTION_TITLE_MAX_RUNS)
            .map(|s| &s.span)
            .find(|n| !n.text.trim().is_empty() && (n.bbox.y - this.bbox.y).abs() > 0.5 * em)
            .is_some_and(|n| {
                let rise = n.bbox.y - this.bbox.y;
                n.font_size >= this.font_size * 1.8
                    && rise > 0.0
                    && rise <= 1.2 * n.font_size
                    && n.bbox.x < this.bbox.x + this.bbox.width
                    && n.bbox.x + n.bbox.width > this.bbox.x
            });
        if !under_a_headline {
            return false;
        }
        let same_style = |o: &crate::layout::TextSpan| {
            (o.font_size - this.font_size).abs() <= 0.1
                && o.font_weight == this.font_weight
                && o.is_italic == this.is_italic
        };
        !sorted.iter().enumerate().any(|(k, o)| {
            (k < first || k > last) && !o.span.text.trim().is_empty() && same_style(&o.span)
        })
    }

    /// Whether no text of the body's size stands under the run at `at` on
    /// the page: every run lower on the page (by half an em or more) is set
    /// under nine tenths of the body (a folio, a running foot, a note). A
    /// heading names the text that follows it and is kept with it; a line
    /// set a little over the body with only small print under it (a source
    /// credit under a figure, at the foot of a slide) names nothing.
    pub(crate) fn nothing_of_body_size_under(
        sorted: &[&OrderedTextSpan],
        at: usize,
        base_font_size: f32,
    ) -> bool {
        let Some(this) = sorted.get(at).map(|o| &o.span) else {
            return false;
        };
        let em = this.font_size.max(1.0);
        !sorted.iter().any(|o| {
            !o.span.text.trim().is_empty()
                && this.bbox.y - o.span.bbox.y >= 0.5 * em
                && o.span.font_size >= 0.9 * base_font_size
        })
    }

    /// A line that is a block of its own, set in a regular face a tenth to a
    /// fifth over the body and at least two and a half points over it: level 4. A large body (17 pt) puts the next size
    /// up (20 pt) under the ratio a heading needs over a smaller body, yet a
    /// line in it standing alone, the space above and below it wider than a
    /// body line's pitch, is a title. Its line holds only runs of its size,
    /// text stands both above and below it (a running head or a folio at the
    /// page's edge is none), and it is not in a style the page sets its
    /// paragraphs in (`styles`, a one-line paragraph of a larger lead).
    pub(crate) fn lone_line_over_body_level(
        sorted: &[&OrderedTextSpan],
        at: usize,
        base_font_size: f32,
        styles: &[super::ParagraphStyle],
    ) -> Option<u8> {
        if super::in_paragraph_style(styles, sorted, at) {
            return None;
        }
        let this = &sorted.get(at)?.span;
        let size = this.font_size;
        // Only the gap the size ratio leaves (a regular face under a fifth
        // over the body): a larger line has the ratio's level, and the rules
        // that turn it down (a pull quote, a run of sentences) stand.
        if !(base_font_size.is_finite() && base_font_size > 0.0)
            || !size.is_finite()
            || size < 1.1 * base_font_size
            || size >= 1.2 * base_font_size
            // A step of type: a size a point or so over the body (a running
            // head, a figure label, a form value, an author line) is set for
            // emphasis or by another style, not as a title. Typographic scales
            // step a heading two and a half points or more over its body.
            || size - base_font_size < 2.5
            || super::is_heading_weight(this.font_weight)
            || !this.text.chars().any(char::is_alphabetic)
            || !Self::is_valid_heading_text(this.text.trim())
        {
            return None;
        }
        let em = size.max(1.0);
        let apart = 1.5 * base_font_size;
        let (mut above, mut below) = (false, false);
        for o in sorted {
            let s = &o.span;
            if s.text.trim().is_empty() {
                continue;
            }
            let dy = (s.bbox.y - this.bbox.y).abs();
            if dy < 0.3 * em {
                if (s.font_size - size).abs() > 0.05 * em {
                    return None;
                }
            } else if dy < apart {
                return None;
            } else if s.bbox.y > this.bbox.y {
                above = true;
            } else {
                below = true;
            }
        }
        (above && below).then_some(4)
    }

    /// The level of a title that is one glyph of a script whose glyph is a
    /// word (an ideograph): set at twice the body's size or more, alone on its
    /// baseline (no other text within three ems of it), with body text
    /// under it at the body's size. A layout heuristic, for the title a
    /// two-or-more-glyph rule would call too short: `序` over a page of prose.
    pub(crate) fn lone_large_glyph_level(
        sorted: &[&OrderedTextSpan],
        at: usize,
        base_font_size: f32,
    ) -> Option<u8> {
        let this = &sorted.get(at)?.span;
        let text = this.text.trim();
        let mut chars = text.chars();
        let glyph = chars.next()?;
        if chars.next().is_some()
            || !glyph.is_alphabetic()
            || !crate::text::script_class::is_wide(glyph)
            || base_font_size <= 0.0
            || this.font_size < 2.0 * base_font_size
        {
            return None;
        }
        let em = this.font_size.max(1.0);
        let window = SECTION_TITLE_MAX_RUNS * 4;
        let beside = |o: &&OrderedTextSpan| {
            let o = &o.span;
            !o.text.trim().is_empty()
                && (o.bbox.y - this.bbox.y).abs() <= 0.5 * o.font_size.max(this.font_size).max(1.0)
                && (o.bbox.x - (this.bbox.x + this.bbox.width))
                    .max(this.bbox.x - (o.bbox.x + o.bbox.width))
                    <= 3.0 * em
        };
        let others = sorted[..at]
            .iter()
            .rev()
            .take(window)
            .chain(sorted[at + 1..].iter().take(window));
        if others.clone().any(beside) {
            return None;
        }
        let body_below = sorted
            .iter()
            .enumerate()
            .skip(at + 1)
            .take(window)
            .map(|(_, s)| &s.span)
            .any(|o| {
                !o.text.trim().is_empty()
                    && o.bbox.y < this.bbox.y - 0.5 * em
                    && this.bbox.y - o.bbox.y <= 8.0 * em
                    && (o.font_size - base_font_size).abs() <= 0.15 * base_font_size
            });
        body_below.then_some(1)
    }

    /// WS2.4: promote a multi-level numbered section title ("2.1.3 Results")
    /// to a heading whose level is its dot-depth (2.1.3 → H3), capped at H6.
    /// Only DOTTED patterns (≥1 dot) qualify — a bare "1. " leads an ordered
    /// list item, and a bare "2 Foo" is too ambiguous — so this never steals
    /// from the list path. Used only as a FALLBACK when the font-size heuristic
    /// finds no heading, so it is purely additive: it adds section headings a
    /// same-font-size numbered document would otherwise flatten, and never
    /// changes a size-derived level.
    pub(crate) fn numbered_heading_level(text: &str) -> Option<u8> {
        let t = text.trim_start();
        // A section number opens with a digit: `.3M.com/VHB`, the rest of a
        // web address broken at its dot, is no `.3` section.
        if !t.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        // Leading "N.N(.N)*" then whitespace then a non-digit title word.
        let mut chars = t.char_indices().peekable();
        let mut dots = 0u8;
        let mut saw_digit = false;
        let mut end = 0usize;
        while let Some(&(i, c)) = chars.peek() {
            if c.is_ascii_digit() {
                saw_digit = true;
                end = i + 1;
                chars.next();
            } else if c == '.' {
                // A trailing "1. " (dot then space) is an ordered-list marker,
                // not a section number — require another digit after the dot.
                let after = t[i + 1..].chars().next();
                if after.is_some_and(|n| n.is_ascii_digit()) {
                    dots = dots.saturating_add(1);
                    end = i + 1;
                    chars.next();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if !saw_digit || dots == 0 {
            return None;
        }
        // Require a real title after the number (whitespace then a letter).
        let rest = t[end..].trim_start();
        let starts_alpha = rest.chars().next().is_some_and(|c| c.is_alphabetic());
        let rest_chars = rest.chars().count();
        if !starts_alpha || !(2..=120).contains(&rest_chars) {
            return None;
        }
        Some(dots.saturating_add(1).min(6))
    }

    /// The value of a Roman numeral in capitals (`IV` is 4), `None` for any
    /// other text.
    fn roman_value(numeral: &str) -> Option<u32> {
        if numeral.is_empty() || numeral.chars().count() > 4 {
            return None;
        }
        let digit = |c: char| match c {
            'I' => Some(1u32),
            'V' => Some(5),
            'X' => Some(10),
            'L' => Some(50),
            'C' => Some(100),
            _ => None,
        };
        let values: Vec<u32> = numeral.chars().map(digit).collect::<Option<_>>()?;
        let mut total = 0i64;
        for (k, &v) in values.iter().enumerate() {
            if values.get(k + 1).is_some_and(|&next| next > v) {
                total -= i64::from(v);
            } else {
                total += i64::from(v);
            }
        }
        u32::try_from(total).ok().filter(|&t| t > 0)
    }

    /// The values of the Roman numerals that open a run of the page, each with
    /// its full stop (`II.`): a single letter that is a numeral (`I.`, `V.`,
    /// `X.`) is a section's number only where the page holds the numeral
    /// before or after it; alone it is an initial (`X. Wang`).
    pub(crate) fn roman_numerals_on_page(
        sorted: &[&OrderedTextSpan],
    ) -> std::collections::HashSet<u32> {
        sorted
            .iter()
            .filter_map(|s| s.span.text.split_whitespace().next())
            .filter_map(|token| token.strip_suffix('.'))
            .filter_map(Self::roman_value)
            .collect()
    }

    /// Whether `token` is the number of a one-level section title: one or two
    /// digits of any script and a full stop, or a Roman numeral in capitals
    /// and a full stop (`I.`, `IV.`). The full stop is what tells a section's
    /// number from a figure that leads a line (`12 Months Ended`).
    fn is_single_part_section_number(token: &str) -> bool {
        let Some(body) = token.strip_suffix('.') else {
            return false;
        };
        let count = body.chars().count();
        (1..=2).contains(&count)
            && body
                .chars()
                .all(|c| crate::text::numerals::digit_value(c).is_some())
            || Self::roman_value(body).is_some()
    }

    /// The level of a one-level section title (`1. Introduction`,
    /// `I. INTRODUCTION`) set at the body's size, which neither the size
    /// ratio nor the dotted-number rule sees, with the title's key (see
    /// [`super::heading_key`]) for the line gate that would take it back: the
    /// line's whole run is bold (or, for a Roman numeral, set in capitals
    /// where the page's body is not), it holds nothing but the number and a
    /// title that reads as a heading and does not end a sentence, it has room
    /// above it, and the line under it is body text of another weight. A
    /// single-letter Roman numeral counts only with its neighbour on the page
    /// (`romans`). A numbered line within three and a half line pitches of
    /// another, in the same face and at the same left edge, is a step of a
    /// procedure. A layout heuristic: the specification has no section titles
    /// outside the structure tree. Every run of the line gets the same answer.
    pub(crate) fn same_size_section_level(
        sorted: &[&OrderedTextSpan],
        at: usize,
        romans: &std::collections::HashSet<u32>,
    ) -> Option<(u8, String)> {
        let abuts = |a: &TextSpan, b: &TextSpan| {
            let em = a.font_size.max(b.font_size).max(1.0);
            let gap =
                (b.bbox.x - (a.bbox.x + a.bbox.width)).max(a.bbox.x - (b.bbox.x + b.bbox.width));
            (a.bbox.y - b.bbox.y).abs() <= 0.5 * em && gap <= 3.0 * em
        };
        let this = &sorted.get(at)?.span;
        if this.text.trim().is_empty() {
            return None;
        }
        // The line: the runs on this baseline that follow one another. A line
        // of more than SECTION_TITLE_MAX_RUNS runs is not a title, and the
        // walk ends there: no page makes this quadratic.
        let mut first = at;
        while first > 0
            && at - first <= SECTION_TITLE_MAX_RUNS
            && abuts(&sorted[first - 1].span, &sorted[first].span)
        {
            first -= 1;
        }
        let mut last = at;
        while last + 1 < sorted.len()
            && last - at <= SECTION_TITLE_MAX_RUNS
            && abuts(&sorted[last].span, &sorted[last + 1].span)
        {
            last += 1;
        }
        if last - first > SECTION_TITLE_MAX_RUNS {
            return None;
        }
        let line: Vec<&TextSpan> = sorted[first..=last]
            .iter()
            .map(|s| &s.span)
            .filter(|s| !s.text.trim().is_empty())
            .collect();
        let head = line.first()?;
        let text = line
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");
        let (number, title) = text.split_once(' ')?;
        if !Self::is_single_part_section_number(number) {
            return None;
        }
        let numeral = number
            .strip_suffix('.')
            .and_then(Self::roman_value)
            .filter(|_| !number.chars().any(|c| c.is_ascii_digit()));
        if let Some(value) = numeral {
            let letters = number.trim_end_matches('.').chars().count();
            let neighbour =
                romans.contains(&value.wrapping_sub(1)) || romans.contains(&(value + 1));
            if letters < 2 && !neighbour {
                return None;
            }
        }
        let bold = |s: &TextSpan| {
            matches!(s.font_weight, FontWeight::Bold | FontWeight::Black | FontWeight::ExtraBold)
        };
        // Capitals: the title has cased letters and none of them is lower case.
        let capitals =
            title.chars().any(|c| c.is_uppercase()) && !title.chars().any(|c| c.is_lowercase());
        let styled = line.iter().all(|s| bold(s)) || numeral.is_some() && capitals;
        let title = title.trim();
        let opens_a_title = title
            .chars()
            .find(|c| c.is_alphabetic())
            .is_some_and(|c| !c.is_lowercase());
        let ends_a_sentence = title
            .chars()
            .next_back()
            .is_some_and(crate::text::sentence::ends_sentence);
        if !styled || !opens_a_title || ends_a_sentence || !Self::is_valid_heading_text(title) {
            return None;
        }
        let em = head.font_size.max(1.0);
        // The search for the next line, and for the one before, looks at the
        // runs a line could hold and no more.
        let window = SECTION_TITLE_MAX_RUNS * 4;
        let next = sorted[last + 1..]
            .iter()
            .take(window)
            .map(|s| &s.span)
            .find(|n| !n.text.trim().is_empty() && (n.bbox.y - head.bbox.y).abs() > 0.5 * em)?;
        // A section title has room over it: more than the body's own line
        // pitch, which the drop from the line before it to this one is
        // measured against (a step in a list sits at the pitch). A title at the
        // top of the page has nothing over it and passes.
        let prev = sorted[..first]
            .iter()
            .rev()
            .take(window)
            .map(|s| &s.span)
            .find(|p| !p.text.trim().is_empty() && (p.bbox.y - head.bbox.y).abs() > 0.5 * em);
        if let Some(p) = prev {
            let rise = p.bbox.y - head.bbox.y;
            let pitch = head.bbox.y - next.bbox.y;
            if rise > 0.0 && rise < 1.4 * pitch.max(em) {
                return None;
            }
        }
        let drop = head.bbox.y - next.bbox.y;
        // Another numbered line of the same face, at the same left edge, within
        // three and a half line pitches either way, makes this one of a
        // procedure's steps (each over a line or two of description), not a
        // section over its own page of text.
        let reach = 3.5 * drop.max(em);
        let steps = |s: &OrderedTextSpan| {
            let o = &s.span;
            o.font_weight == head.font_weight
                && (o.bbox.x - head.bbox.x).abs() <= em
                && (o.bbox.y - head.bbox.y).abs() > 0.5 * em
                && (o.bbox.y - head.bbox.y).abs() <= reach
                && o.text
                    .split_whitespace()
                    .next()
                    .is_some_and(Self::is_single_part_section_number)
        };
        if sorted[..first].iter().rev().take(window).any(|s| steps(s))
            || sorted[last + 1..].iter().take(window).any(|s| steps(s))
        {
            return None;
        }
        // The line under it is body text: another weight, or (a title set in
        // capitals) one with lower case in it.
        let next_has_lower = next.text.chars().any(|c| c.is_lowercase());
        (drop > 0.0
            && drop <= 2.6 * em
            && (next.font_size - head.font_size).abs() <= head.font_size * 0.15
            && (next.font_weight != head.font_weight
                || numeral.is_some() && !bold(head) && next_has_lower))
            .then(|| (2, super::heading_key(&text)))
    }

    /// Render a Table as a markdown table string.
    ///
    /// Normalizes column counts so every row has the same number of pipe-delimited
    /// cells. Without this, markdown parsers silently drop trailing cells from
    /// short rows, which causes data loss (e.g. "CERTIFICATE NO.: 403852" missing
    /// from converted output).
    #[cfg(test)]
    fn render_table_markdown(&self, table: &Table, config: &TextPipelineConfig) -> String {
        self.render_table_markdown_linked(table, config, &super::RunLinks::default())
    }

    /// [`Self::render_table_markdown`] with each cell run's link target, by
    /// where it stands ([`super::RunLinks`]): a linked run is written as
    /// a link, as body text writes it.
    fn render_table_markdown_linked(
        &self,
        table: &Table,
        config: &TextPipelineConfig,
        links: &super::RunLinks,
    ) -> String {
        if table.rows.is_empty() {
            return String::new();
        }

        let mut output = String::new();

        // Determine header row index - use first row if has_header, or first is_header row.
        //
        // A Markdown table needs a header row and a separator. When the
        // extractor sets `has_header` without flagging any row `is_header` —
        // a block continued from an earlier page — `position` is 0, and a
        // header_end of 0 wrote no separator at all; `escape_stray_leading_pipes`
        // then escaped every row of the block into `\|` prose. The first
        // row stands in as the header, as it does when `has_header` is unset.
        let header_end = if table.has_header {
            table
                .rows
                .iter()
                .position(|r| !r.is_header)
                .filter(|&p| p > 0)
                .unwrap_or(1)
        } else {
            // Treat first row as header for markdown (markdown requires a header row)
            1
        };

        // GFM wants the delimiter row second, so a header of several rows —
        // `Year ended December 31,` over `2024 | 2023 | 2022` — is written as
        // one: each column's header cells joined, a spanning cell over every
        // column it spans. Written row by row, the delimiter came after the
        // last header row and the whole block rendered as literal pipes.
        if header_end > 1 && table.rows.len() > header_end {
            return self.render_table_markdown_linked(
                &merge_header_rows(table, header_end),
                config,
                links,
            );
        }

        // Each cell at the column it occupies, with the columns a rowspan from
        // a row above covers left out of its row; markdown has no rowspan,
        // so those are written as empty cells in place, not as padding at the
        // row's end, which shifted every value under a merged cell left.
        let (placed, max_cols) = table.placements();
        let fills_rows =
            crate::structure::table_extractor::are_short_rows_filled(table.rows.len(), max_cols);

        for (row_idx, row) in table.rows.iter().enumerate() {
            output.push('|');
            let mut cols_written: usize = 0;
            for &(col, cell) in &placed[row_idx] {
                for _ in cols_written..col {
                    output.push_str("  |");
                }
                cols_written = cols_written.max(col);
                output.push(' ');

                // Render bold/italic from span metadata when available;
                // fall back to plain text for cells without span info.
                let cell_text = if !cell.spans.is_empty() {
                    let mut cell_md = String::new();
                    // Outermost-first, for the reason given on the stack in
                    // `to_markdown`: a cell whose bold caption contains an
                    // italic variable must keep the `**` open across it.
                    let mut open_marks: Vec<Mark> = Vec::new();

                    // Order per-span emit: close-old-markers → inter-span
                    // space → open-new-markers → text. This keeps whitespace
                    // OUTSIDE emphasis delimiters, which CommonMark requires
                    // (`** text**` and `**text **` are both rejected as
                    // literal asterisks by strict renderers).
                    for (i, span) in cell.spans.iter().enumerate() {
                        // A Markdown header row is already rendered bold by
                        // readers (via the `|---|` separator beneath it), so
                        // explicit `**` in a header cell is redundant and
                        // diverges from the conventional rendering
                        // ("| Region |", not "| **Region** |"). Suppress bold
                        // in the header row ONLY when the table actually has
                        // data rows beneath it — a single-row table is all
                        // "header", so its emphasis is real content and must be
                        // kept. Data cells always keep their bold.
                        let has_data_rows = table.rows.len() > header_end;
                        let is_header = row_idx < header_end && has_data_rows;
                        let active_bold = open_marks.contains(&Mark::Bold);
                        let active_italic = open_marks.contains(&Mark::Italic);
                        // A span with no glyphs is transparent to emphasis, as
                        // in body text: a bold or italic space neither opens
                        // nor closes a run, so its whitespace never sits just
                        // inside a marker (`* 22*`, `statement) **`).
                        let blank = span.text.chars().all(char::is_whitespace);
                        let is_bold = if blank {
                            active_bold
                        } else {
                            !is_header && self.is_bold_raw(span, config)
                        };
                        let is_italic = if blank { active_italic } else { span.is_italic };
                        let formatting_changed =
                            is_bold != active_bold || is_italic != active_italic;

                        if formatting_changed {
                            // Close only the markers that must close: the
                            // longest prefix of the stack this span still wants
                            // survives, and the rest come off innermost-first.
                            let keep = open_marks
                                .iter()
                                .take_while(|m| match m {
                                    Mark::Bold => is_bold,
                                    Mark::Italic => is_italic,
                                    Mark::Strike => false,
                                })
                                .count();
                            let content_end = cell_md.trim_end().len();
                            let trailing = cell_md[content_end..].to_string();
                            cell_md.truncate(content_end);
                            while open_marks.len() > keep {
                                let mark = open_marks.pop().expect("len > keep >= 0");
                                cell_md.push_str(mark.close());
                            }
                            cell_md.push_str(&trailing);
                        }

                        if i > 0 {
                            let prev = &cell.spans[i - 1];
                            // Insert an inter-span space when there is a visible
                            // gap OR when the word-boundary detector already
                            // determined this span begins a new word (splitting a
                            // fused run). The cell path previously used the gap
                            // alone and so glued tight-set word pairs like
                            // "Value"+"Aktien" -> "ValueAktien" that the main text
                            // path separates via that same boundary metadata.
                            let has_gap = super::cell_spans_need_space(prev, span);
                            let already_has_space =
                                cell_md.ends_with(' ') || span.text.starts_with(' ');
                            if has_gap && !already_has_space {
                                cell_md.push(' ');
                            }
                        }

                        // Apply column-spanning-decimal split: sailing-score cells emitted as a
                        // single Tj "1.10" with sparse char_widths split
                        // into two tokens "1 10".
                        let mut processed_text = String::new();
                        crate::document::PdfDocument::push_span_text(&mut processed_text, span);
                        let mut text = escape_live_markup(&processed_text)
                            .replace('|', "\\|")
                            .replace('\n', " ");
                        // A run inside a link is written as a link, the
                        // whitespace at its edges outside it.
                        // A `|` in the target would end the cell: it is
                        // percent-encoded, as a URI may write it.
                        if let Some(destination) = links
                            .of(span)
                            .and_then(|u| super::markdown_link_destination(u))
                            .map(|d| d.replace('|', "%7C"))
                        {
                            let inner = text.trim();
                            if !inner.is_empty() {
                                let lead = &text[..text.len() - text.trim_start().len()];
                                let trail = &text[text.trim_end().len()..];
                                text = format!("{lead}[{inner}]({destination}){trail}");
                            }
                        }

                        if formatting_changed {
                            let opens = (is_bold && !open_marks.contains(&Mark::Bold))
                                || (is_italic && !open_marks.contains(&Mark::Italic));
                            // Whitespace the span begins with — any kind, not
                            // only U+0020 — goes before the opening marker:
                            // `* 22*` is not emphasis to a CommonMark reader.
                            let lead = text.len() - text.trim_start().len();
                            if opens && lead > 0 {
                                text.drain(..lead);
                                if !cell_md.is_empty() && !cell_md.ends_with(char::is_whitespace) {
                                    cell_md.push(' ');
                                }
                            }
                            if is_bold && !open_marks.contains(&Mark::Bold) {
                                cell_md.push_str(Mark::Bold.open());
                                open_marks.push(Mark::Bold);
                            }
                            if is_italic && !open_marks.contains(&Mark::Italic) {
                                cell_md.push_str(Mark::Italic.open());
                                open_marks.push(Mark::Italic);
                            }
                        }
                        push_apart_from_a_bang(&mut cell_md, &text);
                    }

                    // Final close: CommonMark forbids whitespace adjacent
                    // to closing markers; strip it before the markers and
                    // re-append after.
                    if !open_marks.is_empty() {
                        let content_end = cell_md.trim_end().len();
                        let trailing = cell_md[content_end..].to_string();
                        cell_md.truncate(content_end);
                        while let Some(mark) = open_marks.pop() {
                            cell_md.push_str(mark.close());
                        }
                        cell_md.push_str(&trailing);
                    }

                    coalesce_adjacent_links(&cell_md)
                } else {
                    escape_live_markup(&cell.text)
                        .replace('|', "\\|")
                        .replace('\n', " ")
                };

                output.push_str(cell_text.trim());
                output.push(' ');
                // Handle colspan by adding extra | separators
                let span = cell.colspan.max(1) as usize;
                for _ in 1..span {
                    output.push_str("| ");
                }
                output.push('|');
                cols_written += span;
            }
            // Pad short rows with empty cells so every row has `max_cols` columns.
            // A header has as many cells as its delimiter row; the cells a data row
            // is short of may be left out, and are where there would be too many.
            if row_idx + 1 == header_end || fills_rows {
                for _ in cols_written..max_cols {
                    output.push_str(" |");
                }
            }
            output.push('\n');

            // Add header separator after header rows
            if row_idx + 1 == header_end {
                output.push('|');
                // Separator must also match max_cols
                let header_cols: usize = row.cells.iter().map(|c| c.colspan.max(1) as usize).sum();
                for _ in 0..max_cols.max(header_cols) {
                    output.push_str("---|");
                }
                output.push('\n');
            }
        }

        output
    }

    /// Resolve bold emphasis for a raw TextSpan honoring config.
    fn is_bold_raw(&self, span: &crate::layout::TextSpan, config: &TextPipelineConfig) -> bool {
        use crate::pipeline::config::BoldMarkerBehavior;
        match span.font_weight {
            FontWeight::Bold | FontWeight::Black | FontWeight::ExtraBold | FontWeight::SemiBold => {
                match config.output.bold_marker_behavior {
                    BoldMarkerBehavior::Aggressive => true,
                    BoldMarkerBehavior::Conservative => {
                        span.text.chars().any(|c| !c.is_whitespace())
                    },
                }
            },
            _ => false,
        }
    }

    /// Render the runs of [`super::split_container_segments`]: running text as
    /// usual, a block quotation behind `> `, a caption as a paragraph that is
    /// not a heading, a table of contents as a list of its entries.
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
            let body = self.render_spans_with(
                &segment.spans,
                &segment.tables,
                cfg,
                Some(page_heading_base),
            )?;
            if body.trim().is_empty() {
                continue;
            }
            let block = match segment.container {
                None => {
                    out.push_str(&body);
                    continue;
                },
                Some(StructContainer::BlockQuote) => body
                    .trim_end()
                    .lines()
                    .map(|l| {
                        if l.is_empty() {
                            ">".to_string()
                        } else {
                            format!("> {l}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
                Some(StructContainer::Caption | StructContainer::Reference) => {
                    body.trim().to_string()
                },
                Some(StructContainer::Toc) => toc_markdown_entries(&body),
            };
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push_str(if out.ends_with('\n') { "\n" } else { "\n\n" });
            }
            out.push_str(&block);
            out.push_str("\n\n");
        }
        Ok(out)
    }

    /// The images no run was found to precede follow the text, under a rule.
    fn append_unplaced_images(out: &mut String, config: &TextPipelineConfig) {
        let unplaced = super::unplaced_images(config);
        if unplaced.is_empty() {
            return;
        }
        out.push_str("\n\n---\n\n");
        for image in unplaced {
            out.push_str(&image.rendered);
            out.push_str("\n\n");
        }
    }

    /// Core rendering logic shared between convert() and convert_with_tables().
    fn render_spans(
        &self,
        spans: &[OrderedTextSpan],
        tables: &[Table],
        config: &TextPipelineConfig,
    ) -> Result<String> {
        self.render_spans_with(spans, tables, config, None)
    }

    /// [`Self::render_spans`] with the page's heading base given, for a run of
    /// a page rendered on its own.
    fn render_spans_with(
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
        // baselines built once (see `ContentsIndex`).
        let contents = ContentsIndex::new(&sorted);
        // The runs a heading's size or layout would have made a title, refused
        // as contents entries: each still opens a line of its own, as the
        // heading would have.
        let entries_refused: std::cell::RefCell<std::collections::HashSet<usize>> =
            Default::default();
        // Which table holds each span, asked of an index of the tables built
        // once for the page's spans.
        let ownership = super::TableOwnership::new(tables);
        let rhythm = super::PageRhythm::of(spans);

        // The entries of a rail of page numbers, by place in reading order: a
        // number at the right margin ends the contents entry it numbers.
        let rail: std::collections::HashSet<usize> = {
            let all: Vec<usize> = (0..sorted.len()).collect();
            crate::utils::row_paired_rail_of(&|i| &sorted[i].span, &all).unwrap_or_default()
        };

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

        // Body-font size for the heading-ratio reference. Span-count
        // mode bucketed to 0.5pt, with smaller-bucket tiebreak so body
        // text wins over headings when counts are close. Capped at 12pt
        // so that heading-only documents still produce sensible ratios.
        let heading_base = heading_override.unwrap_or_else(|| {
            super::heading_base(
                &sorted,
                config.output.detect_headings,
                config.output.document_body_font_size,
            )
        });
        let base_font_size = heading_base.size;

        // The page's images, planned for this conversion: each carries the
        // run it is written before (or none).
        let page_images: &[crate::pipeline::PageImage] = config
            .output
            .page_images
            .as_deref()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut image_done = vec![false; page_images.len()];

        // The headings the document's outline names on this page, per span: not
        // inside a table, and not on a tagged page.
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
        // their neighbours on the page.
        let romans = Self::roman_numerals_on_page(&sorted);
        // The texts of the lines the layout rules made headings: the line gate
        // that takes a body-like line back leaves them.
        let confirmed_headings: std::cell::RefCell<std::collections::HashSet<String>> =
            std::cell::RefCell::new(std::collections::HashSet::new());

        // Footnote detection (WS2.7). Conservative, high-precision: an
        // inline superscript marker is only rewritten to `[^N]` when a
        // matching page-bottom definition block starting with the SAME
        // token is also present, and vice-versa. When either half is
        // missing the plan is empty and rendering is byte-identical to
        // before. See `detect_footnotes` for the heuristics.
        let footnote_plan =
            detect_footnotes(&sorted, heading_base.page_size, write_note_run_markdown);
        // A script attaches to its host with no space, as in the text.
        let attached = super::attached_scripts(&sorted);

        // Per-block margins: the rightmost edge and the leftmost edge any span
        // sharing a paragraph `block_id` reaches. A *wrapped* prose line runs to
        // the column margin (the right edge for left-to-right text, the LEFT
        // edge for right-to-left text); a deliberately short line (a shell
        // command, a record row, a paragraph's last line) stops well short of
        // it. Used to gate the structure-authoritative paragraph reflow below.
        let group_extents = super::group_extents(&sorted);
        let mut block_right_max: std::collections::HashMap<u32, f32> =
            std::collections::HashMap::new();
        let mut block_left_min: std::collections::HashMap<u32, f32> =
            std::collections::HashMap::new();
        for s in &sorted {
            if let Some(b) = s.block_id {
                let right = s.span.bbox.x + s.span.bbox.width;
                let e = block_right_max.entry(b).or_insert(f32::MIN);
                if right > *e {
                    *e = right;
                }
                let l = block_left_min.entry(b).or_insert(f32::MAX);
                if s.span.bbox.x < *l {
                    *l = s.span.bbox.x;
                }
            }
        }

        // Track which tables have been rendered
        let mut tables_rendered = vec![false; tables.len()];
        // Pre-render table markdown so we can check for orphaned spans.
        let links = super::run_links(sorted.iter().copied());
        let table_mds: Vec<String> = tables
            .iter()
            .map(|t| self.render_table_markdown_linked(t, config, &links))
            .collect();
        // Collect spans skipped because they fall inside a table region.
        let mut table_skipped_spans: Vec<Vec<&OrderedTextSpan>> = vec![Vec::new(); tables.len()];

        let mut result = String::new();
        let mut prev_span: Option<&OrderedTextSpan> = None;
        // The run before `prev_span`, for the label test (`are_labels_drawn_across`).
        let mut before_prev: Option<super::RunEnd> = None;
        let mut current_line = LineBuffer::default();
        // Track open inline formatting to consolidate adjacent bold/italic spans.
        // When consecutive same-line spans share the same bold or italic style,
        // we keep the markers open and only close them when the style changes or
        // the line is flushed, producing e.g. **ACME GLOBAL LTD.** instead
        // of **ACME** **GLOBAL** **LTD.**.
        // The emphasis markers currently open, **outermost first**.
        //
        // Two booleans cannot represent this, and that is the whole reason this
        // is a stack. Emphasis nests, so a marker may only be closed after
        // everything opened inside it. When a span changes only its slope, the
        // bold run it sits in has to stay open across the change — closing and
        // reopening it butts a close against an open, and the two markers fuse
        // into a single delimiter run. `***v***` followed by `**(**` is the
        // byte sequence `***v*****(**`, and CommonMark reads those five
        // asterisks as one run of five that it cannot split, so the reader sees
        // literal asterisks. Keeping the outer marker open emits
        // `**coefficient *v*(*t*)**` instead, which is what the page means.
        let mut open_marks: Vec<Mark> = Vec::new();
        let mut current_heading_level: Option<u8> = None;
        // The baseline row a bold label opened as body text: the rest of the
        // row is that body text, whatever level its runs' sizes give them.
        let mut run_in_row = false;
        // Whether `current_line` holds a non-blank span and every non-blank
        // span in it is monospace (a fixed-pitch / code font). A plain
        // paragraph that is all monospace is a code line; consecutive ones are
        // fused into a fenced block by `fence_monospace_blocks` after
        // rendering. A line with no non-blank span is not code: nothing in it
        // is set in a code font.
        let mut current_line_all_mono = false;
        // Where the code block being read starts on the page, and the line
        // pitch it is set at: a line of code is indented by its x offset in
        // characters, and a gap of whole pitches is blank lines.
        let mut code_left: Option<f32> = None;
        let mut code_pitch: Option<f32> = None;
        let mut current_line_awaits_ink = true;

        /// Close open emphasis markers on `line` down to `keep` of them.
        ///
        /// Markers are closed innermost-first, which is the reverse of the
        /// order `open_marks` records them in — anything else would emit
        /// crossing markers that no renderer can pair up.
        ///
        /// CommonMark forbids whitespace adjacent to closing emphasis markers
        /// (e.g. `**bold **` is rendered as literal asterisks). Strip trailing
        /// whitespace before closing, then restore it after the markers.
        fn close_marks_to(line: &mut LineBuffer, open_marks: &mut Vec<Mark>, keep: usize) {
            if open_marks.len() <= keep {
                return;
            }
            let trailing_ws = line.take_trailing_space();
            while open_marks.len() > keep {
                let mark = open_marks.pop().expect("len > keep >= 0");
                line.push_str(mark.close());
            }
            line.push_str(&trailing_ws);
        }

        /// Close every open marker. The line-flush sites all want this.
        fn close_formatting(line: &mut LineBuffer, open_marks: &mut Vec<Mark>) {
            close_marks_to(line, open_marks, 0);
        }

        // Strip markdown emphasis markers (**bold**, *italic*) from a line.
        // Used when emitting heading lines, where the `#` prefix already
        // provides emphasis and nested markers (e.g. `# **Title**`) are
        // redundant and can confuse strict CommonMark renderers.
        fn strip_emphasis(s: &str) -> String {
            let mut out = String::with_capacity(s.len());
            let chars: Vec<char> = s.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                // An escaped asterisk is the page's own text: keep it.
                if chars[i] == '\\' && chars.get(i + 1) == Some(&'*') {
                    out.push('\\');
                    out.push('*');
                    i += 2;
                    continue;
                }
                if chars[i] == '*' {
                    // Skip one or two asterisks
                    i += 1;
                    if i < chars.len() && chars[i] == '*' {
                        i += 1;
                    }
                    continue;
                }
                out.push(chars[i]);
                i += 1;
            }
            out
        }

        // A heading's text as emitted (emphasis stripped) → as the page set
        // it, for a heading the line-level gate later demotes.
        let mut heading_originals: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        // A heading whose lines were joined by `continues_heading_line` (a
        // display title wrapped over several lines at its size, weight and
        // leading) is noted when written: its joined text is held to a
        // wrapped title's length (`is_valid_wrapped_title_text`).
        let mut heading_wraps = false;
        let wrapped_titles: std::cell::RefCell<std::collections::HashSet<String>> =
            Default::default();
        fn heading_text(
            originals: &mut std::collections::HashMap<String, String>,
            line: &str,
            wraps: &mut bool,
            wrapped: &std::cell::RefCell<std::collections::HashSet<String>>,
        ) -> String {
            let stripped = strip_emphasis(line);
            if stripped != line {
                originals.insert(stripped.trim().to_string(), line.to_string());
            }
            if std::mem::take(wraps) {
                wrapped.borrow_mut().insert(super::heading_key(&stripped));
            }
            stripped
        }

        // left-edge levels for list-item nesting depth (inert on flat lists).
        let list_depths = Self::span_list_depths(&sorted);
        let headings_as_body = super::headings_set_as_body_text(&sorted);
        let paragraph_styles = super::paragraph_styles(&sorted);

        // A bullet's list marker waits for the item text on its line.
        let mut pending_bullet: Option<(crate::geometry::Rect, usize)> = None;
        // The page's lines as their runs set them (left and right edges), for
        // a heading line's wrap (`continues_heading_line`).
        let line_extents = Self::line_extents(&sorted);
        // Items written so far in the current tagged ordered list whose
        // labels give no number, for the markers the declared numbering
        // generates; back to 0 when the list ends.
        let mut declared_item_no: u32 = 0;
        // The block of the last run with text, for an item's opening run.
        let mut text_seen_in_block: Option<u32> = None;
        // The drop from the line before to the last line started, where the
        // two are of one size and weight: the text's own line pitch.
        let mut para_line_drop: Option<f32> = None;
        // The opening text of each paragraph set below the line before by
        // more than that pitch: no value split from a label above it.
        let mut stands_below: std::collections::HashSet<String> = std::collections::HashSet::new();
        // The heights of the runs with text, in order; filled for the first lone mark.
        let mut inked_heights: Option<Vec<f32>> = None;

        for (idx, span) in sorted.iter().enumerate() {
            // A blank run lying within the run of ink before it parts nothing
            // (see `blank_run_lies_under`).
            if prev_span.is_some_and(|p| {
                super::blank_run_lies_under(
                    &p.span,
                    &span.span,
                    sorted.get(idx + 1).map(|n| &n.span),
                )
            }) && page_images
                .iter()
                .all(|im| im.anchor != Some(span.reading_order))
            {
                continue;
            }
            // The page's images set at this place in the reading order: the
            // line being built is closed, and each image is a block of its own.
            if !page_images.is_empty() {
                let mut closed = false;
                for (k, image) in page_images.iter().enumerate() {
                    if image_done[k] || image.anchor != Some(span.reading_order) {
                        continue;
                    }
                    image_done[k] = true;
                    if !closed {
                        close_formatting(&mut current_line, &mut open_marks);
                        if !current_line.is_empty() {
                            if let Some(level) = current_heading_level {
                                begin_block(&mut result);
                                let prefix = "#".repeat(level as usize);
                                result.push_str(&format!(
                                    "{} {}\n\n",
                                    prefix,
                                    heading_text(
                                        &mut heading_originals,
                                        current_line.trim(),
                                        &mut heading_wraps,
                                        &wrapped_titles,
                                    )
                                ));
                            } else {
                                push_plain_paragraph(
                                    &mut result,
                                    Self::flush_code_or_line(&current_line, current_line_all_mono),
                                    current_line_all_mono,
                                );
                            }
                            current_line.clear();
                        }
                        current_heading_level = None;
                        current_line_all_mono = false;
                        current_line_awaits_ink = true;
                        before_prev = None;
                        prev_span = None;
                        closed = true;
                    }
                    begin_block(&mut result);
                    if !result.is_empty() && !result.ends_with("\n\n") {
                        result.push('\n');
                    }
                    result.push_str(&image.rendered);
                    result.push_str("\n\n");
                }
            }

            // Skip artifacts (pagination, headers, footers) unless the
            // caller opted in via `config.output.include_artifacts`
            // (default true).
            if !config.output.include_artifacts && span.span.artifact_type.is_some() {
                continue;
            }

            // Suppress spans that make up a confirmed page-bottom footnote
            // definition block: they are re-emitted as `[^N]: …` lines at
            // the end of the document instead of appearing inline as body
            // text. (Empty set when no footnotes were confirmed.)
            if footnote_plan.definition_spans.contains(&idx) {
                continue;
            }

            // Whether this span is a confirmed inline footnote marker
            // (a raised superscript token with a matching bottom def).
            let footnote_marker_label = footnote_plan.inline_markers.get(&idx);

            // Skip "noise" spans: a fragment of one or two characters, all
            // punctuation or symbol (a bare "|" or "—"), with no other text
            // near its line, as a decorative mark set apart from the text is.
            // It adds nothing and would read as a paragraph of one mark.
            // Bullets are kept; they are list markers handled downstream.
            //
            // A short mark with other text on its baseline is part of that
            // line, in any script and any font: a currency or section sign
            // drawn in a font of its own before its amount, an operator
            // between the terms it relates, a comma that right-to-left text
            // draws between two words as its own run.
            {
                let t = span.span.text.trim();
                let char_count = t.chars().count();
                if char_count > 0
                    && char_count <= 2
                    && !t.chars().any(|c| c.is_alphanumeric())
                    && !Self::is_bullet_span(t)
                    && !Self::starts_with_bullet(t)
                    && footnote_marker_label.is_none()
                {
                    // "Isolated" is load-bearing and was never actually tested.
                    //
                    // The rule above matches any short punctuation span, and a
                    // maths document emits every operator as one: `=`, `(`, a
                    // comma, `∈`, `√`, `≤`, `{`. All of them were dropped from
                    // Markdown while the HTML surface kept them, on maths pages
                    // whose HTML held every operator and whose Markdown none.
                    //
                    // A decorative separator is alone on its baseline; an
                    // operator sits between the terms it relates. Testing for a
                    // neighbour on the same line is what the comment above
                    // always described, and it subsumes the RTL exception —
                    // an RTL separator is flanked by definition.
                    // Near its line: other text within one and a half of its
                    // size of its baseline. That reach takes in a radical, a
                    // raised script, a tall delimiter, a limit set over or under
                    // its operator, and a lone closing brace between the lines of
                    // a code listing, all of which a reader needs; a mark centred
                    // in the blank between two lines of prose is kept with them,
                    // as the price of not losing those.
                    let y = span.span.bbox.y;
                    let tol = span.span.font_size.max(1.0) * 1.5;
                    let heights = inked_heights.get_or_insert_with(|| {
                        let inked = sorted.iter().filter(|s| !s.span.text.trim().is_empty());
                        let mut heights: Vec<f32> = inked
                            .map(|s| s.span.bbox.y)
                            .filter(|y| !y.is_nan())
                            .collect();
                        heights.sort_by(f32::total_cmp);
                        heights
                    });
                    // The mark itself is one of them.
                    if crate::layout::heights::near(heights, y, tol).len() < 2 {
                        continue;
                    }
                }
            }

            // Check if this span belongs to a table region
            if !tables.is_empty() {
                if let Some(table_idx) = ownership.owner(span) {
                    if !tables_rendered[table_idx] {
                        // Flush the line being built as every other line is
                        // flushed: a title set right over the table is a
                        // heading, as it is over a paragraph.
                        close_formatting(&mut current_line, &mut open_marks);
                        if !current_line.is_empty() {
                            if let Some(level) = current_heading_level {
                                begin_block(&mut result);
                                let prefix = "#".repeat(level as usize);
                                result.push_str(&format!(
                                    "{} {}\n\n",
                                    prefix,
                                    heading_text(
                                        &mut heading_originals,
                                        current_line.trim(),
                                        &mut heading_wraps,
                                        &wrapped_titles,
                                    )
                                ));
                            } else {
                                push_plain_paragraph(
                                    &mut result,
                                    Self::flush_code_or_line(&current_line, current_line_all_mono),
                                    current_line_all_mono,
                                );
                            }
                            current_line.clear();
                        }
                        current_heading_level = None;

                        // Render the table
                        result.push_str(&table_mds[table_idx]);
                        result.push('\n');
                        tables_rendered[table_idx] = true;
                        before_prev = None;
                        prev_span = None;
                    }
                    // Track span for orphan recovery
                    table_skipped_spans[table_idx].push(span);
                    // Skip this span (it's part of a table)
                    continue;
                }
            }

            // Heading level: structure-tree role takes precedence over
            // font-size heuristics when the source PDF is tagged. This
            // is what lets Word/Acrobat tagged PDFs
            // that set body and heading text in the same point size
            // would otherwise lose all heading hierarchy.
            let mut span_heading_level = match span.struct_role {
                // The tag says heading and the page sets body text (see
                // `headings_set_as_body_text`): body text, not promoted.
                Some(StructRole::Heading(_)) if headings_as_body[idx] => None,
                Some(StructRole::Heading(level)) => Some(level.clamp(1, 6)),
                // The document's outline names this run a heading (§12.3.3),
                // at the entry's depth.
                // (A tagged document's structure tree is authoritative.)
                None if config.output.detect_headings && outline_levels[idx].is_some() => {
                    outline_levels[idx]
                },
                // A pagination artifact (a running head or folio the file
                // declares, §14.8.2.2) is page chrome, never a heading.
                _ if config.output.detect_headings && span.span.artifact_type.is_none() => {
                    // Font-size heuristic first; fall back to numbered-section
                    // promotion (WS2.4) so same-point-size numbered headings
                    // ("2.1 Method") are still recovered.
                    // The page's own decision first, then any heading the
                    // small-print base adds (it never removes or relevels).
                    // A line set only a little over the base (the third
                    // level, under two fifths over) in a regular face, whose
                    // sentence goes on into the next line at its left edge in
                    // the same size and weight, is a paragraph's line: the
                    // page's base was taken from smaller runs (a column of
                    // figures, of labels) that outnumber the prose's lines.
                    let paragraph_line = |sp: &OrderedTextSpan, at: usize, level: u8| {
                        level >= 3
                            && !super::is_heading_weight(sp.span.font_weight)
                            && (Self::sentence_runs_on(&sorted, at)
                                || super::in_paragraph_style(&paragraph_styles, &sorted, at))
                    };
                    let size_level = |sp: &OrderedTextSpan, at: usize| {
                        self.heading_level_ratio(sp, heading_base.page_size)
                            .or_else(|| {
                                self.heading_level_ratio(sp, base_font_size)
                                    .filter(|_| heading_base.admits(sp))
                            })
                            .filter(|&level| !paragraph_line(sp, at, level))
                            // Nothing of the body's size under it: a credit
                            // or a note set a little large, no section title.
                            .filter(|&level| {
                                level < 3
                                    || super::is_heading_weight(sp.span.font_weight)
                                    || sp.struct_role.is_some()
                                    || !Self::nothing_of_body_size_under(
                                        &sorted,
                                        at,
                                        base_font_size,
                                    )
                            })
                            // A pull quote set large is no section title,
                            // nor a byline under its headline.
                            .filter(|&level| {
                                !Self::is_pull_quote(&sorted, at)
                                    && !Self::stands_under_a_headline(&sorted, at, level)
                            })
                            .or_else(|| {
                                let level = Self::numbered_heading_level(&sp.span.text)?;
                                (Self::is_valid_heading_text(sp.span.text.trim())
                                    && !Self::sentence_runs_on(&sorted, at)
                                    && !Self::baseline_runs_on_in_marks(&sorted, at)
                                    && !Self::page_number_follows(&sorted, at))
                                .then_some(level)
                            })
                            // The layout rules for a title the size ratio does
                            // not see decide only for untagged runs: the
                            // structure tree is authoritative.
                            .or_else(|| {
                                if sp.struct_role.is_some() {
                                    return None;
                                }
                                if let Some((level, key)) =
                                    Self::same_size_section_level(&sorted, at, &romans)
                                {
                                    // A contents entry is no section title:
                                    // asked once a level is found, before
                                    // the title is confirmed.
                                    if contents.line_holds(at) {
                                        return None;
                                    }
                                    confirmed_headings.borrow_mut().insert(key);
                                    return Some(level);
                                }
                                let level =
                                    Self::lone_large_glyph_level(&sorted, at, base_font_size)
                                        .or_else(|| {
                                            Self::lone_line_over_body_level(
                                                &sorted,
                                                at,
                                                base_font_size,
                                                &paragraph_styles,
                                            )
                                        })?;
                                if contents.line_holds(at) {
                                    return None;
                                }
                                confirmed_headings
                                    .borrow_mut()
                                    .insert(super::heading_key(&sp.span.text));
                                Some(level)
                            })
                    };
                    // A run that is a piece of a word (a title's initial
                    // set as a run of its own) has its word's level.
                    size_level(span, idx)
                        .or_else(|| {
                            sorted
                                .get(idx + 1)
                                .filter(|n| super::runs_form_one_word(&span.span, &n.span))
                                .and_then(|n| size_level(n, idx + 1))
                                .or_else(|| {
                                    idx.checked_sub(1)
                                        .and_then(|p| sorted.get(p).map(|o| (p, o)))
                                        .filter(|(_, o)| {
                                            super::runs_form_one_word(&o.span, &span.span)
                                        })
                                        .and_then(|(p, o)| size_level(o, p))
                                })
                        })
                        // A contents entry, however it is set (a part's line
                        // set large, its number in a run of its own), points at
                        // its section; it is not the title.
                        .filter(|_| {
                            let entry = contents.line_holds(idx);
                            if entry {
                                entries_refused.borrow_mut().insert(idx);
                            }
                            !entry
                        })
                },
                _ => None,
            };

            // List-item role from the structure tree. When set, we emit
            // a markdown `- ` bullet at the start of the line for this
            // span (mirroring `is_bullet_span`/`starts_with_bullet`
            // detection used for untagged docs).
            let is_list_item_role = matches!(
                span.struct_role,
                Some(StructRole::ListItemBody)
                    | Some(StructRole::ListItem)
                    | Some(StructRole::ListItemLabel)
            );
            if !is_list_item_role {
                declared_item_no = 0;
            }

            // Whether this span's own text already carries an ordered marker
            // (`1.`, `a)`). Ordered items must not also get a `- ` prefix.
            // The label of a tagged item (`Lbl`) is the whole marker, so the
            // check reads it as the start of an item's text: a bare `1.` or
            // `a)` is an ordered marker, a lone dash is a bullet.
            let is_label = matches!(span.struct_role, Some(StructRole::ListItemLabel));
            let label_text = span.span.text.trim();
            // A tagged item with no `Lbl` may open with its dash as a run of
            // its own: that run is the item's label all the same.
            let opens_tagged_item = matches!(span.struct_role, Some(StructRole::ListItem))
                && prev_span.is_none_or(|p| {
                    p.struct_role != span.struct_role
                        || (p.block_id != span.block_id && !super::in_one_item(p, span))
                });
            let label_is_dash = ((is_label || opens_tagged_item)
                && super::is_dash_marker(label_text))
                || super::body_opens_with_a_dash_marker(&sorted, idx);
            // An item with no `Lbl` may draw its marker as the first run of
            // its body (`1.`, a bullet glyph): what is drawn is the marker,
            // and the list's declared numbering adds none of its own.
            // The first run with text in its block: white space drawn
            // before the item's number opens nothing.
            let opens_tagged_body = matches!(
                span.struct_role,
                Some(StructRole::ListItem) | Some(StructRole::ListItemBody)
            ) && text_seen_in_block
                .is_none_or(|b| Some(b) != span.block_id);
            if !span.span.text.trim().is_empty() {
                text_seen_in_block = span.block_id;
            }
            let drawn_ordered_marker = opens_tagged_body
                && Self::is_ordered_list_marker(&format!("{label_text} x")).is_some();
            let drawn_bullet_marker =
                opens_tagged_body && super::span_starts_with_bullet(&span.span);
            // A list's declared `/ListNumbering` (§14.8.5.5) decides over the
            // label text: an ordered numbering makes its label the marker, a
            // bullet or no numbering leaves a number-like label as text.
            // A label whose text is no single marker (`1.1`, a sub-item's
            // full number) says more than the numbering would generate: it
            // is kept as the item's text, which opens with it.
            let label_says_more = is_label && super::is_multi_level_number(label_text);
            let span_is_ordered = match span.list_numbering {
                Some(numbering) if !numbering.is_ordered() => false,
                Some(_) if label_says_more => false,
                Some(_) if is_label || drawn_ordered_marker => true,
                _ => {
                    Self::is_ordered_list_marker(span.span.text.trim_start()).is_some()
                        || drawn_ordered_marker
                        || (is_label
                            && Self::is_ordered_list_marker(&format!("{label_text} x")).is_some())
                },
            };

            // A span beginning with a bullet glyph begins a list item only
            // where nothing precedes it on its line. Drawn after other text
            // on the line — an operator or a superscript in a formula
            // (`g ◦ f`, `W•`), a separator in a running line — the glyph is
            // text and is written as it is.
            let bullet_inside_a_line = super::span_starts_with_bullet(&span.span)
                && prev_span.is_some_and(|p| {
                    let (a, b) = (&p.span.bbox, &span.span.bbox);
                    !p.span.text.trim().is_empty()
                        && b.y < a.y + a.height
                        && a.y < b.y + b.height
                        && b.x >= a.x + a.width - span.span.font_size * 0.5
                });
            let span_starts_with_bullet = (super::span_starts_with_bullet(&span.span)
                && !bullet_inside_a_line)
                || label_is_dash;

            // Force-flush an open heading before a list item begins, so a bullet
            // or ordered marker never glues onto the heading line.
            let span_starts_list = is_list_item_role || span_starts_with_bullet || span_is_ordered;
            if span_starts_list && !current_line.is_blank() {
                if let Some(level) = current_heading_level {
                    close_formatting(&mut current_line, &mut open_marks);
                    begin_block(&mut result);
                    let prefix = "#".repeat(level as usize);
                    result.push_str(&format!(
                        "{} {}\n\n",
                        prefix,
                        heading_text(
                            &mut heading_originals,
                            current_line.trim(),
                            &mut heading_wraps,
                            &wrapped_titles,
                        )
                    ));
                    current_line.clear();
                    current_heading_level = None;
                }
            }

            // Check for paragraph break or line break
            let mut same_line = prev_span
                .map(|prev| {
                    super::line_separation_y(&prev.span, &span.span) < span.span.font_size * 0.5
                        && !super::starts_vertical_column(&prev.span, &span.span)
                })
                .unwrap_or(true);
            // The parts of one ruby (Table 338) are one place in the line,
            // whatever height the annotation is set at.
            let ruby_join = prev_span.is_some_and(|p| super::continues_ruby(p, span));
            if ruby_join {
                same_line = true;
            }

            // Close a soft-hyphen wrap, using the same geometry the text
            // assembler uses. §14.8.2.2.3 makes U+00AD a break offered *inside*
            // a word, and §9.4.2 leaves the glyph positions as the only evidence
            // of where the line ended — evidence that is gone once the markdown
            // is a string, which is why the downstream pass cannot decide this.
            //
            // Two signals must coincide: the baseline drops about one line, and
            // the continuation returns left of where the previous run ended.
            // Together they accept genuine wraps and reject the false
            // joins a re-ordered scan offers, whose baseline "drop" is band
            // jitter rather than a line advance.
            let mut wrap_closed = false;
            if let Some(prev) = prev_span {
                let em = prev.span.font_size.max(span.span.font_size).max(6.0);
                let drop = prev.span.bbox.y - span.span.bbox.y;
                let seam_gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                let line_wrap = drop >= em * 0.6 && drop <= em * 1.6 && seam_gap < -em;
                // The page scan in `column_seam` runs only for a line that
                // ends in a word hyphen, the one shape it can join.
                if line_wrap
                    || (current_line.ends_with_word_hyphen()
                        && super::column_seam(
                            &prev.span,
                            &span.span,
                            em,
                            sorted.iter().map(|s| &s.span),
                        ))
                {
                    // Asked only of a line that ends in a hyphen: a wrap
                    // returns to its own column (the page scan is not paid
                    // at every line end).
                    let close = super::hyphenated_wrap_len(
                        &current_line,
                        &span.span.text,
                        &attested,
                        config.output.hyphens_declared,
                    )
                    .filter(|_| {
                        !line_wrap
                            || super::wrap_returns_to_its_column(
                                &prev.span,
                                &span.span,
                                sorted.iter().map(|s| &s.span),
                            )
                    })
                    // A run of another size (a margin note) continues no word.
                    .filter(|_| {
                        !super::wrap_run_of_another_size(
                            &prev.span,
                            &span.span,
                            sorted[idx + 1..].iter().map(|s| &s.span),
                        )
                    });
                    match close {
                        Some(super::WrapClose::StripMarker(marker_len)) => {
                            current_line.truncate(current_line.len() - marker_len);
                            same_line = true;
                            wrap_closed = true;
                        },
                        Some(super::WrapClose::KeepHyphen) => {
                            // The hyphen is the word's own: join across the
                            // wrap without deleting it.
                            same_line = true;
                            wrap_closed = true;
                        },
                        None => {},
                    }
                }
            }

            if let Some(prev) = prev_span {
                // Group boundary: when group_id changes, insert a paragraph break
                // to keep spatially partitioned regions (e.g. columns) contiguous.
                let group_changed = match (span.group_id, prev.group_id) {
                    (Some(a), Some(b)) => a != b,
                    _ => false,
                };

                // A heading line is one typographic unit. Body text of the page's
                // own size set on the heading's baseline goes on that line: the
                // line is a run-in label before body text, not a heading. (A
                // note mark raised beside the title is smaller and off the
                // baseline, and leaves it a heading.) Body text is body-sized:
                // a run as large as the heading itself — the rest of a title
                // the stream draws in two runs, a small-caps run of it — is
                // the heading's, not text after a label.
                // A regular run near the body's size on a bold heading run's
                // baseline, in rows of a term list (a regular line of its size
                // a pitch above), is text after a bold label whatever level
                // its own size gave it. A numbered heading, its number bold
                // and its title regular, stands apart from the smaller body
                // around it.
                let regular_after_bold = !super::is_heading_weight(span.span.font_weight)
                    && super::is_heading_weight(prev.span.font_weight)
                    && super::is_run_in_body_size(span.span.font_size, base_font_size)
                    && super::stands_in_a_paragraph_of_its_size(&sorted, idx, prev.span.bbox.x);
                if !same_line {
                    run_in_row = false;
                } else if run_in_row && current_heading_level.is_none() {
                    span_heading_level = None;
                }
                if same_line
                    && current_heading_level.is_some()
                    && (span_heading_level.is_none() || regular_after_bold)
                    && !matches!(prev.struct_role, Some(StructRole::Heading(_)))
                    && !matches!(span.struct_role, Some(StructRole::Heading(_)))
                    && !span.span.text.trim().is_empty()
                    && (regular_after_bold
                        || super::is_text_after_a_run_in_label(&sorted, idx, base_font_size))
                    && Self::drawn_on_one_baseline(&prev.span, &span.span)
                {
                    current_heading_level = None;
                    span_heading_level = None;
                    run_in_row = true;
                }
                let heading_changed = current_heading_level != span_heading_level;

                // A reading-order group change only forces a paragraph break
                // when the visual line also changes — this keeps horizontally
                // split elements (e.g. multi-span footer lines) together.
                let group_flush = group_changed && !same_line;

                let prev_was_list_item = matches!(
                    prev.struct_role,
                    Some(StructRole::ListItemBody)
                        | Some(StructRole::ListItem)
                        | Some(StructRole::ListItemLabel)
                );
                let list_item_changed = is_list_item_role != prev_was_list_item;

                // Tagged-PDF block boundary: adjacent
                // spans whose nearest paragraph-level structure ancestor
                // differs are explicitly separate paragraphs even when
                // the geometric gap is small (a tagged page can have body-tight
                // inter-paragraph gaps that the gap heuristic never
                // catches).
                //
                // Refinement: gate this on `!same_line` so a tagged
                // form whose horizontal heading band is split into
                // multiple /P sub-elements on one line (a form has
                // `Form` + `7300` + `Annual Garden Plot Return`
                // as three sibling /P blocks at the same y) does not
                // become three separate `# Form` / `# 7300` / ... lines.
                //
                // Refinement: when same_line is true but a
                // multi-column gutter separates the spans (large
                // horizontal gap), restore the break. Scanned newspapers
                // and other multi-column tagged docs
                // otherwise produce concatenated tokens like
                // `andmight` from adjacent-column content sharing a
                // baseline.
                // A rail's entry stays on the line it ends however far the gap before
                // it, and the line after it begins an entry of its own.
                // A row of a fixed-pitch line (a till receipt, a typewritten
                // report) is one line however wide its gaps: the columns are
                // the page's character grid, kept as spaces in the code
                // block, not gutters between paragraphs.
                let mono_row = same_line
                    && current_line_all_mono
                    && span.span.is_monospace
                    && prev.span.is_monospace;
                let column_gap =
                    is_column_gap_in(prev, span, &rhythm) && !rail.contains(&idx) && !mono_row;
                let entry_closed = !same_line && idx > 0 && rail.contains(&(idx - 1));
                let line_truly_continuous = same_line && !column_gap;
                // A display title the layout reads as the page's first-level
                // heading, set over several lines that the structure tree
                // tags as paragraphs one a line: its next line, going on by
                // the heading's wrap (`continues_heading_line`) at that level,
                // stays in it. Stacked lines of a lower level (a letterhead's
                // names) stay the structure's separate lines.
                let heading_wraps_across_blocks = !same_line
                    && current_heading_level == Some(1)
                    && span_heading_level == current_heading_level
                    && !matches!(span.struct_role, Some(StructRole::Heading(_)))
                    && Self::continues_heading_line(
                        &sorted[..idx],
                        &span.span,
                        &current_line,
                        &line_extents,
                    );
                let block_changed = match (span.block_id, prev.block_id) {
                    (Some(a), Some(b)) => a != b,
                    _ => false,
                } && !line_truly_continuous
                    && !heading_wraps_across_blocks
                    && !super::in_one_item(prev, span);

                // For heading transitions: same logic — visual line
                // continuity wins over structure-tree fragmentation.
                // For list-item transitions: ALWAYS break because a
                // bullet `- ` needs its own markdown line regardless
                // of whether the source PDF rendered the marker
                // inline with a leading caption.
                let heading_changed_break = heading_changed && !line_truly_continuous;

                // Structure-authoritative paragraph reflow (ISO 32000-1 §14.8.3:
                // one `<P>` BLSE is a single paragraph that "can be split
                // between lines of text"). When two spans share a paragraph
                // block, the *geometric* gap heuristic must not split a wrapped
                // line — but only when this is genuinely a mid-sentence wrap.
                // The continuation signals (cheap, language-neutral) keep
                // intentional same-block line breaks intact: form fields and
                // record rows start with a capitalised label, code is tagged
                // preformatted, and a sentence end is a hard boundary.
                let same_block = matches!(
                    (span.block_id, prev.block_id),
                    (Some(a), Some(b)) if a == b
                );
                let plain_para = current_heading_level.is_none()
                    && span_heading_level.is_none()
                    && !is_list_item_role
                    && !prev_was_list_item
                    && !span.preformatted
                    && !prev.preformatted;
                // The next line continues the sentence when it starts lowercase
                // (`…downtown by\nnine…`), with a caseless-script letter
                // (Hebrew/Arabic/CJK/Indic have no capitalisation, so a letter
                // at the line start is always a continuation, never a new
                // sentence/field), or with a number that is not an ordered-list
                // marker (`…downtown by\n2028`). An ordered marker (`2.` / `3)`)
                // is a deliberate new item and must not merge.
                let next_trim = span.span.text.trim_start();
                let next_continues_lowercase = next_trim.chars().next().is_some_and(|c| {
                    c.is_lowercase()
                        || (c.is_alphabetic() && !c.is_uppercase())
                        || (c.is_ascii_digit()
                            && super::is_ordered_list_marker(next_trim).is_none())
                });
                let prev_trimmed = current_line.trimmed_end();
                let prev_unterminated = prev_trimmed.chars().last().is_none_or(|c| {
                    !crate::text::sentence::ends_sentence(c)
                        && !matches!(c, ':' | ';' | '\u{FF1A}' | '\u{FF1B}')
                });
                // A line broken mid-word at a hyphen (`…three sub-\nNeptune…`)
                // is always a wrap, even when the continuation is capitalised (a
                // proper noun) — the trailing hyphen is the continuation signal.
                // Only where the next line returns to the broken line's own
                // column: a wrapped table heading is not continued by another
                // column's heading a page width to the left.
                let broken_word = super::ends_with_word_hyphen(prev_trimmed);
                let wraps_home = broken_word
                    && super::wrap_returns_to_its_column(
                        &prev.span,
                        &span.span,
                        sorted.iter().map(|s| &s.span),
                    );
                // A line broken at a hyphen whose next line belongs to another
                // column ends its paragraph: a single line break there is a
                // seam the hyphen rejoin of the finished text crosses.
                let hyphen_into_another_column = !same_line && broken_word && !wraps_home;
                let next_continues_lowercase = next_continues_lowercase || wraps_home;
                // The previous line must have run to the column margin — a
                // genuine wrap. A short ragged line (shell command, mis-tagged
                // code, a record value) is a deliberate break and is preserved.
                // Left-to-right lines fill toward the RIGHT margin; right-to-left
                // lines (Arabic/Hebrew) start at the right and fill toward the
                // LEFT margin, so the test is mirrored for them.
                let tol = prev.span.font_size.max(8.0) * 1.5;
                let prev_is_rtl = crate::text::bidi::looks_rtl(&prev.span.text);
                let prev_fills_column = prev.block_id.is_some_and(|b| {
                    if prev_is_rtl {
                        block_left_min
                            .get(&b)
                            .is_some_and(|&lo| prev.span.bbox.x <= lo + tol)
                    } else {
                        block_right_max
                            .get(&b)
                            .is_some_and(|&hi| prev.span.bbox.x + prev.span.bbox.width >= hi - tol)
                    }
                });
                // A URL broken at the end of a line (`… https://` /
                // `doi.org/10.3390/…`) continues on the next one, whatever the
                // leading between them: a narrow citation column sets its
                // lines far enough apart that the gap alone breaks the
                // paragraph, and the link came out as two paragraphs and two
                // anchors. Like a word hyphen, an unfinished address is a
                // continuation signal of its own; lines of one region in one
                // type size and weight only.
                let same_region = matches!(
                    (span.group_id, prev.group_id),
                    (Some(a), Some(b)) if a == b
                ) || same_block;
                let same_type = (span.span.font_size - prev.span.font_size).abs() < 0.5
                    && span.span.font_weight.is_bold() == prev.span.font_weight.is_bold();
                // Measured on the span's own text, not the line being built:
                // by now a linked URL is markdown (`[https://doi](…)`). And
                // the next line must start as an address goes on — lowercase,
                // a digit or a slash — so a complete URL that ends a sentence
                // does not take the next paragraph with it.
                let url_continues = !same_line
                    && same_region
                    && same_type
                    && prev
                        .span
                        .text
                        .split_whitespace()
                        .last()
                        .is_some_and(super::ends_unfinished_url)
                    && next_trim
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_lowercase() || c.is_ascii_digit() || c == '/');
                // A line set further below the one before than the text's
                // line pitch (the drop between its previous two lines of one
                // size and weight) stands apart from it.
                let line_drop = prev.span.bbox.y - span.span.bbox.y;
                let at_line_pitch = para_line_drop.is_none_or(|pitch| line_drop <= pitch * 1.5);
                if !same_line {
                    para_line_drop = (line_drop > 0.0 && same_type).then_some(line_drop);
                }
                let merge_wrapped_line = plain_para
                    && ((same_block
                        && next_continues_lowercase
                        && prev_unterminated
                        && prev_fills_column)
                        || url_continues);
                // A genuine intra-paragraph wrap (same block, plain body text,
                // previous line filled the column margin, next line continues)
                // is one paragraph, so it suppresses every *soft* break — the
                // geometric gap, a reading-order group change, and a structure
                // block change (the same `<P>` re-entered). It does NOT override
                // a list-item transition or a real column gutter.
                // A line that wraps a full line of its group, starting where
                // that line's text starts, at the text's line pitch and in its
                // type, goes on with it, though the reading order put it in a
                // group of its own: a reference entry's last line, set under
                // the hanging indent after a full line, was cut off from its
                // entry where the order cut the label column's empty rows.
                let wraps_across_groups = group_flush
                    && plain_para
                    && same_type
                    && at_line_pitch
                    && line_drop > 0.0
                    && !super::opens_a_labelled_entry(
                        &span.span,
                        sorted.get(idx + 1).map(|n| &n.span),
                    )
                    && super::wraps_a_full_line(&sorted[..idx], span, &group_extents);
                // A paragraph's indented first line goes on into its next
                // line though the reading order put the two in groups of their
                // own (the first line beside a band the order cut out).
                let first_line_goes_on = group_flush
                    && plain_para
                    && same_type
                    && goes_on_from_an_indented_first_line(&prev.span, &span.span);
                let soft_break = (group_flush && !wraps_across_groups && !first_line_goes_on)
                    || self.is_paragraph_break(span, prev, &rhythm)
                    || heading_changed_break
                    || block_changed;
                // Code keeps its lines: a line all in monospace ends where the
                // next line begins, so the fence around them holds one line of
                // code per line of the page, and the last line of code does not
                // run on into the prose after it.
                let code_line_ends =
                    !same_line && current_line_all_mono && !current_line.is_blank();
                // A hyphenated wrap the geometry closed above — in a column, or
                // across a column break — is one word: neither a soft break
                // nor the column gutter may split it.
                // Across a paragraph break only a lowercase continuation is the
                // rest of the word: a capital there opens the next paragraph,
                // whatever the soft hyphen before it offered.
                let word_continues = wrap_closed
                    && plain_para
                    && next_trim.starts_with(super::continues_a_wrapped_word);
                // A line that ends in a leader (and the page number after it)
                // is a whole contents entry, and the next line opens another.
                // A numbered run that is itself a contents entry, by the
                // leaders or the page number on its baseline, opens a line of
                // its own too, however much of the line before survived as
                // text; so does a run refused as a heading only for being a
                // contents entry (a part's `Appendix` set large).
                let leader_entry_ends = !same_line
                    && super::ends_with_a_leader(current_line.trimmed_end())
                    || !same_line
                        && super::opens_a_labelled_entry(
                            &span.span,
                            sorted.get(idx + 1).map(|n| &n.span),
                        )
                    || !same_line
                        && (Self::numbered_heading_level(&span.span.text).is_some()
                            && Self::baseline_runs_on_in_marks(&sorted, idx)
                            || {
                                // The second line of a refused entry wrapped
                                // (both its lines refused) goes on with it, as
                                // a heading's wrap would.
                                let refused = entries_refused.borrow();
                                refused.contains(&idx)
                                    && !idx.checked_sub(1).is_some_and(|p| refused.contains(&p))
                            });
                // The structure's word on the boundary, when it gives one, is
                // the answer for the soft signals (§14.8.5.4.2).
                let tagged = super::tagged_paragraph_break(span, prev);
                let soft_break = tagged.unwrap_or(soft_break);
                if (soft_break && !merge_wrapped_line && !word_continues)
                    || hyphen_into_another_column
                    || list_item_changed
                    || ((column_gap || entry_closed || leader_entry_ends)
                        && !word_continues
                        && tagged != Some(false))
                    || code_line_ends
                {
                    // A line set further below than the text's line pitch, or
                    // in a type clearly smaller than the line before (a
                    // figure's label under body text), stands apart from it.
                    let smaller = span.span.font_size < 0.8 * prev.span.font_size;
                    if !same_line && (!at_line_pitch || smaller) && !next_trim.is_empty() {
                        stands_below.insert(next_trim.trim_end().to_string());
                    }
                    let code_gap =
                        code_line_ends && span.span.is_monospace && prev.span.is_monospace;
                    close_formatting(&mut current_line, &mut open_marks);
                    if !current_line.is_empty() {
                        if let Some(level) = current_heading_level {
                            begin_block(&mut result);
                            let prefix = "#".repeat(level as usize);
                            result.push_str(&format!(
                                "{} {}\n\n",
                                prefix,
                                heading_text(
                                    &mut heading_originals,
                                    current_line.trim(),
                                    &mut heading_wraps,
                                    &wrapped_titles,
                                )
                            ));
                        } else {
                            push_plain_paragraph(
                                &mut result,
                                Self::flush_code_or_line(&current_line, current_line_all_mono),
                                current_line_all_mono,
                            );
                        }
                        current_line.clear();
                        // A gap of whole line pitches between two lines of one
                        // block of code is that many blank lines of it.
                        if code_gap {
                            let drop = prev.span.bbox.y - span.span.bbox.y;
                            if drop > 0.0 {
                                code_pitch = Some(code_pitch.map_or(drop, |p| p.min(drop)));
                            }
                            let pitch = code_pitch.unwrap_or(drop);
                            if pitch > 0.0 && drop >= 1.7 * pitch {
                                // At most a few blank lines: a larger gap is a
                                // gap in the page, not blank lines of the code.
                                let blanks =
                                    ((drop / pitch).round() - 1.0).clamp(0.0, 4.0) as usize;
                                for _ in 0..blanks {
                                    result.push(MONO_SENTINEL);
                                    result.push(MONO_SENTINEL);
                                    result.push_str("\n\n");
                                }
                            }
                        }
                    }
                    current_heading_level = span_heading_level;
                    if is_list_item_role && !span_is_ordered {
                        Self::push_declared_list_marker(
                            &mut current_line,
                            list_depths[idx],
                            span.list_numbering
                                .filter(|_| !drawn_bullet_marker && !label_says_more),
                            &mut declared_item_no,
                        );
                    }
                } else if !same_line {
                    // Different visual line but within paragraph spacing.
                    // Check if a bullet or ordered-marker item starts here
                    // — if so, start a new line. This guards
                    // numbered lists (`1. Foo` / `2. Bar` / `3. Baz`) at
                    // the same X across consecutive baselines: the items
                    // must not concatenate into one line of running text.
                    //
                    // Only fire on a list-item *transition* (the body of
                    // a wrapped LI keeps the same role across visual
                    // lines and must NOT emit a fresh bullet on each
                    // wrapped line).
                    let is_bullet = span_starts_with_bullet;
                    // A range enumerator (`11-14.`) numbers an entry only in
                    // an enumerated list: the entry being written began with
                    // a number of its own — in the line being built, or in the
                    // line just written when the entry's page number came
                    // after it. Elsewhere it is a page range a reference wraps
                    // onto its next line.
                    let in_enumerated_list = || {
                        let last_written = result.lines().rev().find(|l| !l.trim().is_empty());
                        [Some(&*current_line), last_written]
                            .iter()
                            .flatten()
                            .any(|l| Self::is_ordered_list_marker(l.trim_start()).is_some())
                    };
                    // An item with a label and no text of its own (`2.` alone
                    // on its line) is an item still, where the entry being
                    // written is one of an enumerated list: its label is not
                    // the tail of the item before.
                    let bare_label = {
                        let t = span.span.text.trim();
                        !t.is_empty()
                            && Self::is_ordered_list_marker(t).is_none()
                            && Self::is_ordered_list_marker(&format!("{t} x")).is_some()
                    };
                    let is_ordered = Self::is_ordered_list_marker(span.span.text.trim_start())
                        .is_some()
                        || (super::is_range_enumerator(&span.span.text) || bare_label)
                            && in_enumerated_list();
                    // Tagged docs: each /LI gets its own `block_id`,
                    // so wrapped multi-line items share the same id
                    // and we should only fire on a TRANSITION
                    // (different block_id or list_item_changed).
                    // Untagged docs (block_id None on both): can't
                    // tell which body lines are wrapped vs which are
                    // new items, so fall back to "any list-role on a
                    // new baseline starts a new item".
                    let starts_new_list_item = if span.block_id.is_some() && prev.block_id.is_some()
                    {
                        is_list_item_role && (list_item_changed || block_changed)
                    } else {
                        is_list_item_role
                    };
                    // A heading is a single-line construct: a new baseline
                    // inside a heading run starts a new heading line rather
                    // than concatenating (`## Sales Marketing Engineering`).
                    // A genuinely wrapped heading is re-fused downstream by
                    // merge_consecutive_same_level_headings, which demands a
                    // continuation signal.
                    // A heading set over two lines is one heading: the
                    // next line continues it where it shares the line's
                    // size and weight, one heading-leading down, flush on
                    // the same edge or centred alike, the line above not
                    // ending a sentence (see `continues_heading_line`).
                    // One tagged heading element is one heading (ISO
                    // 32000-1:2008 §14.8.4.3.2, Table 335), over as many
                    // lines as it wraps to: its lines never break it.
                    let one_tagged_heading =
                        matches!(span.struct_role, Some(StructRole::Heading(_)))
                            && matches!(prev.struct_role, Some(StructRole::Heading(_)))
                            && span.block_id.is_some()
                            && span.block_id == prev.block_id;
                    let wraps_on = current_heading_level.is_some()
                        && span_heading_level == current_heading_level
                        && !one_tagged_heading
                        && Self::continues_heading_line(
                            &sorted[..idx],
                            &span.span,
                            &current_line,
                            &line_extents,
                        );
                    let heading_line_break = current_heading_level.is_some()
                        && !(span_heading_level == current_heading_level
                            && (one_tagged_heading || wraps_on));
                    // A first- or second-level title going on onto its next
                    // line: confirmed by its wrap when it is written.
                    if wraps_on && current_heading_level.is_some_and(|l| l <= 2) {
                        heading_wraps = true;
                    }
                    if is_bullet || is_ordered || starts_new_list_item || heading_line_break {
                        // Bullet on new line → flush current line and start list item
                        close_formatting(&mut current_line, &mut open_marks);
                        if !current_line.is_empty() {
                            if let Some(level) = current_heading_level {
                                begin_block(&mut result);
                                let prefix = "#".repeat(level as usize);
                                result.push_str(&format!(
                                    "{} {}\n\n",
                                    prefix,
                                    heading_text(
                                        &mut heading_originals,
                                        current_line.trim(),
                                        &mut heading_wraps,
                                        &wrapped_titles,
                                    )
                                ));
                            } else {
                                let line = Self::flush_line(&current_line);
                                if !current_line_all_mono && reads_as_block_syntax(line) {
                                    result.push('\\');
                                }
                                result.push_str(line);
                                result.push('\n');
                                // An item numbered in a way CommonMark (0.31 §5.2)
                                // does not read as a list marker (`a)`, `iv.`,
                                // `一、`) is a paragraph of its own, or the
                                // renderer runs it into the line above.
                                if !is_md_list_item_line(line)
                                    && Self::is_ordered_list_marker(line.trim_start()).is_some()
                                {
                                    result.push('\n');
                                }
                            }
                            current_line.clear();
                        }
                        current_heading_level = span_heading_level;
                        if starts_new_list_item && !span_is_ordered {
                            Self::push_list_marker(&mut current_line, list_depths[idx]);
                        }
                    } else {
                        // Different visual line within the same paragraph — close
                        // open formatting before the line-join space so that
                        // formatting is re-evaluated for the new line's spans.
                        close_formatting(&mut current_line, &mut open_marks);
                        if config.output.preserve_layout {
                            let spacing = (span.span.bbox.x - prev.span.bbox.x).max(0.0) as usize;
                            for _ in 0..spacing.min(20) {
                                current_line.push(' ');
                            }
                        } else if super::starts_vertical_column(&prev.span, &span.span) {
                            // A column of vertical writing (WMode 1, §9.7.4.3)
                            // is a line, and the next column another: a line
                            // of verse set one per column does not wrap into
                            // the next. Each column is a line of its own, as
                            // the text surface writes it.
                            if !current_line.ends_with('\n') {
                                current_line.push('\n');
                            }
                        } else if !current_line.ends_with(char::is_whitespace)
                            && current_line
                                .chars()
                                .last()
                                .zip(span.span.text.trim_start().chars().next())
                                .is_some_and(|(a, b)| !super::line_join_needs_space(a, b))
                            && (crate::document::is_widget_span(&prev.span)
                                || crate::document::is_widget_span(&span.span))
                        {
                            // Lines of text written without word spaces join with
                            // nothing between them when one wraps into the next,
                            // but a form field's value is its own rectangle and
                            // never wraps into the next row: a row ending on a
                            // field value, or a row opened by one, is a line of
                            // its own (`学历：博士` / `爱好：`).
                            current_line.push('\n');
                        } else if !current_line.ends_with_word_hyphen()
                            && !current_line.ends_with(char::is_whitespace)
                            && current_line
                                .chars()
                                .last()
                                .zip(span.span.text.trim_start().chars().next())
                                .is_none_or(|(a, b)| super::line_join_needs_space(a, b))
                        {
                            // A line wrapped mid-word at a hyphen (`frozen-` /
                            // `thawed`) joins WITHOUT a space — `frozen- thawed`
                            // (a space after the hyphen) is never correct. Whether
                            // to also DROP the hyphen is genuinely ambiguous (a real
                            // compound `frozen-thawed` keeps it), so leave the hyphen
                            // and only suppress the spurious space. A line whose last
                            // run ends in a space glyph has its space already.
                            current_line.push(' ');
                        }
                    }
                }
            } else {
                current_heading_level = span_heading_level;
                if is_list_item_role && !span_is_ordered {
                    Self::push_declared_list_marker(
                        &mut current_line,
                        list_depths[idx],
                        span.list_numbering
                            .filter(|_| !drawn_bullet_marker && !label_says_more),
                        &mut declared_item_no,
                    );
                }
            }

            // White space right after a list marker is the marker's own
            // separator: the marker already ends in one.
            if span.span.text.trim().is_empty() && current_line.ends_with("- ") {
                before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                prev_span = Some(span);
                continue;
            }

            // Standalone bullet-glyph span → markdown list marker, written
            // when its item's text arrives. A bullet with no item text on its
            // line (the items set as images, or in a font with no text
            // mapping) writes no empty list item.
            if span_starts_with_bullet && (super::span_is_bullet(&span.span) || label_is_dash) {
                if !current_line.ends_with("- ") {
                    pending_bullet = Some((span.span.bbox, idx));
                }
                before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                prev_span = Some(span);
                continue;
            }

            // Apply column-spanning-decimal / char_widths-boundary split
            // Mirrors `push_span_text` in the text
            // extractor so sailing-score cells like "1.10" (sparse cw,
            // really `1` + `10` in adjacent columns) split into two tokens
            // for markdown output too.
            let mut text_str = String::new();
            crate::document::PdfDocument::push_span_text(&mut text_str, &span.span);

            // Confirmed inline footnote marker: replace the raw superscript
            // token (e.g. "1" / "*") with markdown footnote-reference
            // syntax `[^N]`. It then flows through the normal same-line
            // append path and glues onto the preceding body text.
            if let Some(label) = footnote_marker_label {
                text_str = label.clone();
            }

            // Normalize known mis-extracted bullet glyphs (DEL from Zapf
            // Dingbats mappings, ❍ from ligature remaps) to U+2022 so the
            // bullet-span logic above can recognize them uniformly.
            //
            // POSITION-AWARE (user-content-preservation
            // principle): only replace the FIRST occurrence when it
            // sits at the very start of the span (a bullet position).
            // Mid-prose `❍` / DEL must survive verbatim — if the
            // source PDF actually contains those codepoints in body
            // text, rewriting them is content corruption. Bullet
            // detection at line start is intact; arbitrary text-stream
            // codepoints are no longer mutated.
            let trim_start = text_str.trim_start();
            if let Some(first) = trim_start.chars().next() {
                if first == '\x7f' || first == '❍' {
                    let leading_ws_len = text_str.len() - trim_start.len();
                    // Replace just this leading char, leave any later
                    // occurrences inside the same span verbatim.
                    let bullet_byte_len = first.len_utf8();
                    text_str = format!(
                        "{}•{}",
                        &text_str[..leading_ws_len],
                        &text_str[leading_ws_len + bullet_byte_len..]
                    );
                }
            }

            // Pipe characters are only markdown-syntactic inside table
            // cells; in paragraph flow they are just text. Pipe escaping
            // for tables is handled in render_table_markdown. Leaving `|`
            // alone in flow avoids showing `&#124;` in user-visible prose.

            let mut text = text_str.as_str();

            // The deferred marker of a bullet drawn before this text: written
            // now if the text shares the bullet's line (their boxes overlap
            // vertically — a large bullet sits lower than the text it marks).
            if let Some((bullet, bullet_idx)) = pending_bullet.take() {
                let shares_line = !text.trim().is_empty()
                    && span.span.bbox.y < bullet.y + bullet.height
                    && bullet.y < span.span.bbox.y + span.span.bbox.height;
                if shares_line && !current_line.ends_with("- ") {
                    if !current_line.is_empty() && !current_line.ends_with(' ') {
                        current_line.push(' ');
                    }
                    Self::push_list_marker(&mut current_line, list_depths[bullet_idx]);
                    // The marker brings its own space.
                    text = text.trim_start();
                } else if !shares_line && text.trim().is_empty() {
                    pending_bullet = Some((bullet, bullet_idx));
                }
            }

            // A list item whose own text begins with the marker its producer
            // typed (`- Up to 120MHz` in an LBody with no Lbl) already has
            // the marker this line was just given; keep one, not `- - `.
            if current_line.ends_with("- ") && current_line.trimmed_end().trim_start() == "-" {
                if let Some(rest) = Self::strip_typed_list_marker(text) {
                    text = rest;
                }
            }

            // Handle inline bullets (text starts with bullet char)
            if span_starts_with_bullet && super::starts_with_bullet_glyph(text) {
                let stripped = Self::strip_bullet(text);
                if !current_line.ends_with("- ") {
                    if !current_line.is_empty() && !current_line.ends_with(' ') {
                        current_line.push(' ');
                    }
                    Self::push_list_marker(&mut current_line, list_depths[idx]);
                }
                text = stripped;
            }

            let normalized;
            if !config.output.preserve_layout {
                // In PDFs, adjacent spans on the same line often have slightly
                // overlapping bboxes (negative horizontal gap) with the inter-span
                // whitespace encoded as leading/trailing spaces in the span text
                // itself.  normalize_whitespace collapses internal runs of spaces
                // but would also strip these boundary spaces, causing words from
                // neighbouring spans to merge (e.g. "visitwww.example.comto").
                // Preserve a leading space when a same-line predecessor exists and
                // a trailing space unconditionally so the next span can abut
                // correctly.  The plain-text converter avoids this problem by
                // skipping per-span normalization entirely.
                let had_leading_space =
                    same_line && prev_span.is_some() && text.starts_with(char::is_whitespace);
                let had_trailing_space = text.ends_with(char::is_whitespace);
                let mut norm = self.normalize_whitespace(text);
                if had_leading_space && !norm.starts_with(' ') {
                    norm.insert(0, ' ');
                }
                if had_trailing_space && !norm.ends_with(' ') && !norm.is_empty() {
                    norm.push(' ');
                }
                normalized = norm;
                text = &normalized;
            }

            // A span inside a /Link annotation becomes a markdown link
            // `[text](uri)` — but only for safe schemes (reject javascript:,
            // data:, … to avoid injecting active content). Otherwise fall back
            // to autolinking bare URLs in the text.
            let mut linkified = match span
                .link_uri
                .as_deref()
                .and_then(super::markdown_link_destination)
            {
                Some(destination) => {
                    // The whitespace at the edges stays outside the link.
                    let inner = text.trim();
                    let lead = &text[..text.len() - text.trim_start().len()];
                    let trail = &text[text.trim_end().len()..];
                    format!("{lead}[{inner}]({destination}){trail}")
                },
                None => self.linkify(text),
            };

            // A monospace run is code, and Markdown does not emphasise code:
            // a line of them is fenced, where a marker is a literal asterisk.
            // A `Code` element (ISO 32000-1 §14.8.4.4, Table 338) is code in
            // whatever face: a line of nothing else is a block, fenced like a
            // line of fixed-pitch runs; amid prose it is inline code.
            let code_role = span.preformatted;
            let inline_code = code_role && super::code_stands_in_prose(&sorted, idx);
            let block_code = span.span.is_monospace || code_role && !inline_code;
            let is_code = span.span.is_monospace || code_role;
            let is_bold = !is_code && self.is_bold(span, config);
            let is_italic = !is_code && self.is_italic(span);
            // A StrikeOut annotation over the run (§12.5.6.10) is GFM
            // strikethrough; markdown has no underline or highlight, so those
            // stay plain. Held open across spans and line joins like emphasis,
            // so a struck passage is one `~~` pair and a hyphen at a struck
            // line's end still meets the wrap test.
            let is_struck =
                !is_code && span.decoration == Some(crate::pipeline::TextDecoration::StrikeOut);

            // Detect horizontal gaps between same-line spans and
            // insert a space.  PDFs generated by PDFKit.NET (and similar) place
            // each word in its own BT/ET block with absolute positioning.  The
            // spans carry no leading/trailing whitespace so the
            // whitespace-preservation logic above cannot help.  We replicate the
            // same gap heuristic used by extract_text()'s should_insert_space():
            // gap > 15% of font size → space, but not if > 5× font size (column
            // boundary).
            if same_line && !current_line.is_empty() {
                if let Some(prev) = prev_span {
                    // The runs of a fixed-pitch row stand a whole number of
                    // character cells apart: the gap is that many spaces.
                    if current_line_all_mono && span.span.is_monospace && prev.span.is_monospace {
                        let chars = prev.span.text.chars().count().max(1) as f32;
                        let cell = prev.span.bbox.width / chars;
                        let gap = span.span.bbox.x - (prev.span.bbox.x + prev.span.bbox.width);
                        if cell > 0.1 && gap.is_finite() && !wrap_closed {
                            let cells = (gap / cell).round().clamp(0.0, 200.0) as usize;
                            if cells > 0
                                && !current_line.ends_with(' ')
                                && !linkified.starts_with(' ')
                            {
                                current_line.push_str(&" ".repeat(cells));
                            } else if cells > 1 {
                                let have = current_line
                                    .chars()
                                    .rev()
                                    .take(cells)
                                    .take_while(|&c| c == ' ')
                                    .count()
                                    + linkified.chars().take_while(|&c| c == ' ').count();
                                current_line.push_str(&" ".repeat(cells.saturating_sub(have)));
                            } else if gap < -0.3 * cell
                                && !current_line.ends_with(' ')
                                && !linkified.starts_with(' ')
                            {
                                // A run set back over the one before it (a
                                // tick drawn over an axis title, a row drawn
                                // right to left) is a word of its own.
                                current_line.push(' ');
                            }
                        }
                    }
                    let no_existing_ws =
                        !current_line.ends_with(' ') && !linkified.starts_with(' ');
                    // Visual gap heuristic.
                    let visual_gap = super::ordered_spans_have_gap(before_prev, prev, span);
                    // Punctuation/case heuristic: when prev ends in a sentence
                    // boundary (`.`, `,`, `;`, `:`, `?`, `!`) and the next span
                    // begins with a capitalised word of any cased script
                    // (`методы.Финансовые` as `methods.The`), it's overwhelmingly
                    // likely a missing space — even if the bbox gap is below the
                    // visual threshold (tightly typeset academic PDFs are common
                    // offenders, producing text like "methods.The financial...").
                    //
                    // Not before a digit: `.`, `,` and `:` sit inside numbers —
                    // `3.4`, `1,000`, `10:30` — and a number drawn in pieces
                    // came out `3. 4`, where `extract_text` read it whole.
                    let punct_boundary = current_line
                        .chars()
                        .last()
                        .is_some_and(|c| matches!(c, '.' | ',' | ';' | ':' | '?' | '!'))
                        && {
                            // A capital of any cased script; but a Greek
                            // capital standing alone is a symbol of the
                            // mathematics set around it (`W1,Φ`, `{Kn,Λ}`),
                            // and opens a sentence only as a word (`Οι`).
                            use unicode_script::{Script, UnicodeScript};
                            let mut next = linkified.chars();
                            next.next().is_some_and(|c| {
                                c.is_uppercase()
                                    && (c.script() != Script::Greek
                                        || next.next().is_some_and(char::is_lowercase))
                            })
                        };
                    // A closed wrap joins its halves directly — the marker was
                    // the hyphenation point, not a word boundary.
                    // A footnote marker sits at the base word's advance edge,
                    // so `has_horizontal_gap` declines it; the base being a
                    // prose word rather than a subscript host is what separates
                    // it from `H2O`.
                    let marker_boundary =
                        super::is_reference_marker_boundary(&prev.span, &span.span);
                    // A footnote reference (`[^1]`) attaches to the word it
                    // follows, whatever the gap the page sets it at.
                    let footnote_reference = footnote_marker_label.is_some();
                    if !wrap_closed
                        && no_existing_ws
                        && !footnote_reference
                        && !ruby_join
                        && !attached.contains(&idx)
                        && (visual_gap || punct_boundary || marker_boundary)
                    {
                        current_line.push(' ');
                    }
                }
            }

            // Consolidate adjacent spans with the same formatting style into
            // a single bold/italic block instead of wrapping each span
            // individually (e.g. **ACME GLOBAL LTD.** not
            // **ACME** **GLOBAL** **LTD.**).
            //
            // When the formatting changes we close the old markers and open
            // new ones.  When it stays the same we just append the text.
            //
            // A span with no glyphs is transparent to emphasis: it neither
            // opens a run nor closes one. It draws nothing, so it has no
            // weight or slope to show, and `is_bold` answers `false` for it in
            // Conservative mode whatever face it was set in — *"only apply
            // bold to content-bearing text"*. A typesetter that emits one run
            // per word puts the word spaces in spans of their own, so that
            // answer closed and reopened the markers around every single word:
            // `**strategies are** **viable** **for** **connected**`, 594
            // markers on one page, and markdown no one can read.
            //
            // The whitespace itself still lands inside the open run; a run
            // that ends on one has its trailing space moved back outside by
            // `close_formatting`, so no marker is ever preceded by a space.
            let carries_ink = span.span.text.chars().any(|c| !c.is_whitespace());
            let active_bold = open_marks.contains(&Mark::Bold);
            let active_italic = open_marks.contains(&Mark::Italic);
            let active_struck = open_marks.contains(&Mark::Strike);
            // A small-caps font (Table 123 `SmallCap`) gets no markup here:
            // Markdown has no small caps, and the HTML conversion Table 332
            // describes is the HTML converter's. Inline HTML for it read as
            // noise in Markdown, all the more as producers set the flag on
            // faces that are not small caps (an italic text face, a maths
            // face), and the text reads the same without it.
            // Runs a table cell's gap apart on their line are two cells, each
            // its own run of emphasis however alike their faces: one bold run
            // over a header row read its cells as a single phrase. Cells of
            // text are set at the body's size or under it; a line set larger
            // — a heading laid out in cells, its number a tab from its title
            // — is one phrase.
            let cell_apart = carries_ink
                && !open_marks.is_empty()
                && same_line
                && prev_span.is_some_and(|p| {
                    p.span.font_size.max(span.span.font_size) <= 1.25 * base_font_size
                        && stand_a_cell_apart(&p.span, &span.span)
                });
            if cell_apart {
                close_marks_to(&mut current_line, &mut open_marks, 0);
            }
            let active_bold = active_bold && !cell_apart;
            let active_italic = active_italic && !cell_apart;
            let active_struck = active_struck && !cell_apart;
            if carries_ink
                && (is_bold != active_bold
                    || is_italic != active_italic
                    || is_struck != active_struck)
            {
                // Close only the markers that have to close.
                //
                // A marker can be closed only after everything opened inside
                // it, so the run of markers that may survive is the longest
                // *prefix* of the stack whose every element this span still
                // wants. `**bold` with `*italic` inside it, meeting a span that
                // is bold but upright, keeps the `**` and closes just the `*`;
                // the same pair meeting a span that is italic but not bold has
                // to close through the `**` and reopen, because the bold marker
                // is on the outside and markdown has no way to lift it out.
                let keep = open_marks
                    .iter()
                    .take_while(|m| match m {
                        Mark::Bold => is_bold,
                        Mark::Italic => is_italic,
                        Mark::Strike => is_struck,
                    })
                    .count();
                close_marks_to(&mut current_line, &mut open_marks, keep);

                // A run that begins on a space opens after it. CommonMark
                // (§6.2) lets `**` open only when the next character is not
                // whitespace, so `Andreas** Kidmose**` shows its asterisks;
                // a producer that draws the word space in the bold face is
                // what starts the run there.
                let opens = (is_bold && !open_marks.contains(&Mark::Bold))
                    || (is_italic && !open_marks.contains(&Mark::Italic))
                    || (is_struck && !open_marks.contains(&Mark::Strike));
                let lead = linkified.len() - linkified.trim_start().len();
                if opens && lead > 0 {
                    if !current_line.is_empty() && !current_line.ends_with(char::is_whitespace) {
                        current_line.push(' ');
                    }
                    linkified.drain(..lead);
                }

                // Open whatever is wanted and not already open, bold outside
                // italic. Bold first is not arbitrary: a bold run typically
                // spans a whole caption or heading while the slope changes on
                // the variables inside it, so putting bold on the outside is
                // what lets the common case keep its outer marker. A strike
                // goes outside both: it spans what the annotation covers,
                // across any change of face inside it.
                if is_struck && !open_marks.contains(&Mark::Strike) {
                    current_line.push_str(Mark::Strike.open());
                    open_marks.push(Mark::Strike);
                }
                if is_bold && !open_marks.contains(&Mark::Bold) {
                    current_line.push_str(Mark::Bold.open());
                    open_marks.push(Mark::Bold);
                }
                if is_italic && !open_marks.contains(&Mark::Italic) {
                    current_line.push_str(Mark::Italic.open());
                    open_marks.push(Mark::Italic);
                }
            }

            // Track whether the line being built is entirely monospace. At this
            // point `current_line` reflects the post-flush state (a break above
            // cleared it), so an empty / bullet-only line re-arms the flag before
            // this span's content lands; the first non-blank span sets it and
            // each later one narrows it.
            if current_line.is_blank_after_markers() {
                current_line_all_mono = false;
                current_line_awaits_ink = true;
            }
            if span.span.text.chars().any(|c| !c.is_whitespace()) {
                current_line_all_mono =
                    block_code && (current_line_awaits_ink || current_line_all_mono);
                current_line_awaits_ink = false;
            }

            // An asterisk the page prints is text; unescaped, it would pair
            // with another and emphasise the words between them, and the
            // heading strip below would delete it. Code keeps its asterisks:
            // a monospace line is fenced, where no escape applies.
            //
            // So are a backslash and a tilde (CommonMark §2.4, GFM
            // strikethrough): unescaped, `a~~ociati` strikes through and a
            // backslash vanishes or escapes what follows. The backslash goes
            // first so the escapes added after it stay single; in a link's
            // label and destination an escape decodes the same.
            let escaped = if inline_code {
                // Between backticks, longer than any run of them inside; the
                // whitespace at its edges stays outside.
                let inner = linkified.trim();
                let lead = &linkified[..linkified.len() - linkified.trim_start().len()];
                let trail = &linkified[linkified.trim_end().len()..];
                let longest = inner.split(|c| c != '`').map(str::len).max().unwrap_or(0);
                let ticks = "`".repeat(longest + 1);
                let pad = if inner.starts_with('`') || inner.ends_with('`') {
                    " "
                } else {
                    ""
                };
                format!("{lead}{ticks}{pad}{inner}{pad}{ticks}{trail}")
            } else if is_code {
                linkified
            } else {
                linkified
                    .replace('\\', "\\\\")
                    .replace('~', "\\~")
                    .replace('*', "\\*")
            };
            let escaped = if inline_code || is_code {
                escaped
            } else {
                escape_live_markup(&escaped).into_owned()
            };
            // §14.8.5.4.3, Table 344: a tagged run declared raised or lowered
            // (BaselineShift) is a superscript or a subscript, as in HTML.
            let escaped = match span.layout.baseline_shift {
                d if d != 0.0
                    && !escaped.trim().is_empty()
                    && !super::written_in_script_characters(&escaped)
                    && !inline_code
                    && !is_code =>
                {
                    let tag = if d > 0.0 { "sup" } else { "sub" };
                    let inner = escaped.trim();
                    let lead = &escaped[..escaped.len() - escaped.trim_start().len()];
                    let trail = &escaped[escaped.trim_end().len()..];
                    format!("{lead}<{tag}>{inner}</{tag}>{trail}")
                },
                _ => escaped,
            };
            // A ruby is its base with the annotation, as inline HTML.
            let escaped = super::ruby_markup(&sorted, idx, &escaped).unwrap_or(escaped);
            if current_line.is_empty() {
                if block_code && !span.span.text.trim().is_empty() {
                    let chars = span.span.text.chars().count().max(1) as f32;
                    let left = *code_left.get_or_insert(span.span.bbox.x);
                    let indent = ((span.span.bbox.x - left) / (span.span.bbox.width / chars))
                        .round()
                        .clamp(0.0, 80.0) as usize;
                    current_line.push_str(&" ".repeat(indent));
                } else if !span.span.text.trim().is_empty() {
                    code_left = None;
                    code_pitch = None;
                }
            }
            // A nested item that opens with its own number is set in at its
            // parent's content column, as a bullet item is.
            if current_line.is_empty()
                && list_depths[idx] > 0
                && Self::is_ordered_list_marker(escaped.trim_start()).is_some()
            {
                current_line.push_str(&" ".repeat(list_depths[idx]));
            }
            // Empty table cells drawn as dashes (`- - 8.2`) begin a line as a
            // run of lone dashes that no item owns: unescaped, the first one
            // reads as a list marker (CommonMark 0.31 §5.2) and the cell values
            // become a list item.
            let placeholder_dash = current_line.is_empty()
                && !inline_code
                && !is_code
                && !block_code
                && !span_starts_with_bullet
                && {
                    let lone = |t: &str| {
                        let mut tokens = t.split_whitespace().peekable();
                        tokens.peek().is_some() && tokens.all(|w| matches!(w, "-" | "+"))
                    };
                    lone(&span.span.text)
                        && sorted.get(idx + 1).is_some_and(|n| {
                            let (a, b) = (&span.span.bbox, &n.span.bbox);
                            let same_line = b.y < a.y + a.height && a.y < b.y + b.height;
                            // Another lone dash on the line: two empty cells.
                            // A dash before text is a list marker whatever
                            // the gap (a hanging indent can be wide).
                            same_line && lone(&n.span.text)
                        })
                };
            // Or one run that opens with two of them (`- - 28M 320K`).
            let opens_with_two_dashes = current_line.is_empty()
                && !inline_code
                && !is_code
                && !block_code
                && !span_starts_with_bullet
                && {
                    let mut words = span.span.text.split_whitespace();
                    let lone = |w: Option<&str>| matches!(w, Some("-" | "+"));
                    lone(words.next()) && lone(words.next())
                };
            if placeholder_dash || opens_with_two_dashes {
                current_line.push('\\');
            }
            // A run's trailing space the next run is drawn over parts nothing.
            if prev_span.is_some_and(|p| super::trailing_space_drawn_over(&p.span, &span.span))
                && current_line.ends_with(' ')
            {
                current_line.pop();
            }
            push_apart_from_a_bang(&mut current_line, &escaped);

            // A ruby annotation is set off its base's line: what follows
            // continues from the base.
            if !super::is_ruby_annotation(span) {
                before_prev = prev_span.map(|p| super::RunEnd::of(&p.span));
                prev_span = Some(span);
            }
        }

        // Close any open formatting before final flushes
        close_formatting(&mut current_line, &mut open_marks);

        // Recover orphaned spans: spans inside a table region whose text does
        // not appear in the rendered table output.
        for (table_idx, skipped) in table_skipped_spans.iter().enumerate() {
            if !tables_rendered[table_idx] || skipped.is_empty() {
                continue;
            }
            // Ask whether the table will already show these glyphs, against
            // the CELL TEXTS rather than against the rendered markdown.
            //
            // Comparing against `table_mds` compared against a string
            // containing the row's `|` delimiters, and a delimiter is not
            // whitespace, so it survived the squash. `EditedbyFoxitPDFEditor`
            // is then not a substring of `|Edited|byFoxit|PDFEditor|` and the
            // span is declared an orphan — which made **every flow span the
            // detector split across two or more cells an orphan by
            // construction**, re-emitted in full below the table it is already
            // inside. `colorspace.pdf` emitted its whole three-line page twice.
            //
            // Bounded to a ROW, because a row is what the reader sees on one
            // line: cells of one row ARE adjacent on the page, so matching
            // across them is right, and matching across the whole table is
            // not — that would let any coincidental occurrence of a short
            // orphan's glyphs anywhere in the table suppress it, and the span
            // would stay lost.
            //
            // `to_html` already did all of this (`html.rs`, the same guard);
            // this converter kept an older copy. The walk itself now lives in
            // `super::cell_plain_text` so there is one implementation rather
            // than two that can drift apart again.
            let row_glyphs = super::RowGlyphs::new(&tables[table_idx]);
            let mut orphans: Vec<&&OrderedTextSpan> = skipped
                .iter()
                .filter(|s| {
                    let trimmed = s.span.text.trim();
                    if trimmed.is_empty() {
                        return false;
                    }
                    let glyphs = super::glyph_sequence(trimmed);
                    !glyphs.is_empty() && !row_glyphs.hold(&glyphs)
                })
                .collect();
            if !orphans.is_empty() {
                // The recovered runs are a paragraph of their own, as the
                // HTML surface writes them: run on from the text before
                // them, the page's last line (a footer still being
                // gathered) was written straight after the last run, with
                // no break between two paragraphs.
                orphans.sort_by_key(|s| s.reading_order);
                let mut recovered = String::new();
                for orphan in orphans {
                    if !recovered.is_empty() && !recovered.ends_with(' ') {
                        recovered.push(' ');
                    }
                    // The span's own text rules apply (a decimal split by its
                    // glyph widths reads "25 10", not "25.10").
                    crate::document::PdfDocument::push_span_text(&mut recovered, &orphan.span);
                }
                let recovered = recovered.trim();
                if !recovered.is_empty() {
                    begin_block(&mut result);
                    if !result.is_empty() && !result.ends_with("\n\n") {
                        result.push('\n');
                    }
                    // Written as any paragraph is: text that reads as
                    // Markdown block syntax (a dash placeholder, `# 3`) is
                    // kept text.
                    push_plain_paragraph(&mut result, recovered, false);
                }
            }
        }

        // Render any tables that weren't matched to spans (e.g., all spans were in tables)
        for (i, table) in tables.iter().enumerate() {
            if !tables_rendered[i] && !table.is_empty() {
                if !current_line.is_empty() {
                    if let Some(level) = current_heading_level {
                        begin_block(&mut result);
                        let prefix = "#".repeat(level as usize);
                        result.push_str(&format!(
                            "{} {}\n\n",
                            prefix,
                            heading_text(
                                &mut heading_originals,
                                current_line.trim(),
                                &mut heading_wraps,
                                &wrapped_titles,
                            )
                        ));
                    } else {
                        push_plain_paragraph(
                            &mut result,
                            Self::flush_code_or_line(&current_line, current_line_all_mono),
                            current_line_all_mono,
                        );
                    }
                    current_line.clear();
                }
                result.push_str(&table_mds[i]);
                result.push('\n');
            }
        }

        // Flush remaining content
        if !current_line.is_empty() {
            if let Some(level) = current_heading_level {
                begin_block(&mut result);
                let prefix = "#".repeat(level as usize);
                result.push_str(&format!(
                    "{} {}\n",
                    prefix,
                    heading_text(
                        &mut heading_originals,
                        current_line.trim(),
                        &mut heading_wraps,
                        &wrapped_titles,
                    )
                ));
            } else if current_line_all_mono {
                // Trailing monospace paragraph — sentinel-wrap so the fence pass
                // fuses it with any preceding code lines.
                result.push(MONO_SENTINEL);
                result.push_str(Self::flush_code_or_line(&current_line, true));
                result.push(MONO_SENTINEL);
                result.push('\n');
            } else {
                let line = Self::flush_line(&current_line);
                if reads_as_block_syntax(line) {
                    result.push('\\');
                }
                result.push_str(line);
                result.push('\n');
            }
        }

        // Final whitespace normalization
        let mut final_result = if config.output.preserve_layout {
            result
        } else {
            let cleaned = result
                .split("\n\n")
                .map(Self::trim_paragraph)
                .filter(|para| !para.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");

            if result.ends_with('\n') && !cleaned.ends_with('\n') {
                format!("{}\n", cleaned)
            } else {
                cleaned
            }
        };

        // Merge key-value pairs that were split across lines due to column-based
        // reading order (e.g. "Grand Total\n$750.00" → "Grand Total $750.00").
        final_result = super::merge_key_value_pairs_except(&final_result, |line| {
            // The value line opens with the run that stood below: a value
            // drawn in one run, as a date or an amount is, or the first of a
            // figure's labels the line goes on with.
            let line = line.trim_matches(['*', '_']).trim();
            stands_below.contains(line)
                || stands_below
                    .iter()
                    .any(|run| line.starts_with(run.as_str()) && line[run.len()..].starts_with(' '))
        });

        // Band-aid post-processing for known extraction-quality issues
        // reported against v0.3.51/v0.3.52 markdown output. The deeper
        // fixes (root-cause changes to the spatial-table detector,
        // heading-fragmentation prevention upstream, font-CMap recovery)
        // happen on follow-up branches; these post-process steps remove
        // the most damaging surface symptoms so downstream consumers
        // (LLM ingestion, RAG pipelines) get usable text now.
        //
        // Step order is deliberate:
        //   1. Pipe escape — clean up stray pipes BEFORE table-block
        //      detection runs again in subsequent steps.
        //   2. Degenerate-table simplification.
        //   3. Heading merge — only after degenerate tables
        //      have been collapsed so leftover heading fragments are
        //      contiguous and visible to the merger.
        //   4. Page-number filter.
        //   5. Bullet glyph normalization.
        //
        // SPEC-ALIGNMENT GATE (ISO 32000-1:2008 §14.8.4). When the
        // document carries an explicit structure tree — any span has a
        // resolved `struct_role` — the heading levels, table cells, and
        // block boundaries are AUTHORITATIVE per the spec
        // (§14.8.4.3.2: each H/H1-H6 is a distinct heading element).
        // In that case we must NOT apply the layout-recovery heuristics
        // that guess at structure, because they could override correct,
        // author-specified tagging (e.g. fuse three legitimately-
        // distinct H1 sections). The heuristic structure recovery is
        // ONLY valid for UNTAGGED documents, where the markdown
        // structure was itself derived heuristically (font-size ratios,
        // spatial grouping) and is therefore fair game to refine.
        let is_tagged = sorted.iter().any(|s| s.struct_role.is_some());

        // Always-safe steps (no semantic structure change): markdown
        // escaping and exact-duplicate paragraph dedup. These run for
        // both tagged and untagged documents.
        final_result = escape_stray_leading_pipes(&final_result);
        // Fuse consecutive monospace (fixed-pitch / code-font) paragraphs into a
        // fenced code block. A `Code` element renders its lines monospace even
        // when the producer left the block untagged.
        final_result = fence_monospace_blocks(&final_result);
        // Tight lists: drop blank lines between consecutive list-item markers.
        // The span flush always appends a blank line, which turns every list
        // into a Markdown "loose" list (each item wrapped in <p>); the golden
        // reference and most renderers expect a "tight" list. CommonMark §5.3.
        final_result = outside_fences(&final_result, tighten_list_items);

        // Structure-recovery heuristics — UNTAGGED documents only.
        // For tagged PDFs the structure tree is authoritative (§14.8.4)
        // so these are skipped.
        if !is_tagged {
            final_result = outside_fences(&final_result, collapse_numeric_heading_runs);
            final_result = outside_fences(&final_result, merge_consecutive_same_level_headings);
            // Line-level heading re-validation: the level is decided per span,
            // before the line's spans are concatenated, so a short promoted span
            // can accrete a body continuation into a long, sentence-like line.
            // Re-apply the heading gate to each COMPLETE line and demote body
            // text back to a paragraph (marker-style block-level classification).
            // Tagged PDFs are skipped — their `/H` tags are authoritative.
            final_result = outside_fences(&final_result, |md| {
                Self::demote_body_like_headings(
                    md,
                    &heading_originals,
                    outline_titles,
                    &confirmed_headings.borrow(),
                    &wrapped_titles.borrow(),
                )
            });
            final_result = outside_fences(&final_result, |md| {
                Self::demote_contents_runs(
                    md,
                    &heading_originals,
                    outline_titles,
                    &confirmed_headings.borrow(),
                )
            });
        }
        // INTENTIONALLY NOT INVOKED — these would damage legitimate
        // content and were removed after they broke real documents:
        //
        //  * simplify_degenerate_tables — flattened a REAL country-
        //    data table (an exported document: countries × Continent
        //    / Capital / Currency / Population) into one prose line,
        //    because legitimate tables can be mostly single-word. A
        //    markdown-layer heuristic cannot reliably tell a spurious
        //    multi-column-prose "table" from a real sparse one. The
        //    correct fix is upstream: stop the spatial-table detector
        //    from firing on prose columns in the first place.
        //  * dedup_consecutive_paragraphs — removed DISTINCT form
        //    widgets that share a label (annotation-button-widget.pdf:
        //    several real radio buttons all labelled "Radio button,
        //    unselected") and collapsed legitimately-repeated headings
        //    (an Arabic CID-keyed TrueType file). "Looks duplicated" != "is an
        //    extraction artifact". The correct fix is upstream: stop
        //    the structured + plaintext paths from double-emitting.
        //  * filter_page_number_lines — dropped real "Page N" text;
        //    correct fix is `/Artifact` handling (§14.8.2.2).
        //  * normalize_bullet_glyphs — rewrote codepoints; correct fix
        //    is ToUnicode-CMap fallback (§9.10).
        //
        // dedup_identical_header_cells is also retired from the active
        // path: blanking "duplicate" header cells assumes the
        // duplication is an artifact, which the same content-
        // preservation principle rejects without upstream certainty.

        // Apply hyphenation reconstruction if enabled
        if config.enable_hyphenation_reconstruction {
            let handler =
                HyphenationHandler::new().with_compounds(config.output.hyphenated_words.clone());
            final_result = handler.process_text(&final_result);
        }

        // RTL emphasis cleanup. The original cleanup also
        // unconditionally re-ordered each RTL line via
        // `reorder_visual_to_logical`, on the assumption that PDF
        // content streams always emit RTL runs in *visual* order. In
        // practice some PDFs (notably a Hebrew reference file drawn right to left
        // test fixture and Arabic CID-TrueType samples) already store
        // text in *logical* order and our blanket reorder reversed
        // them again, breaking previously-correct output (`בנימין` →
        // `ןימינב`, `# heading` → `heading #`). Without a reliable
        // way to detect which order the source uses we drop the
        // reorder step. The other half of it — stripping spurious
        // `**bold**` / `*italic*` markers that the font-weight
        // detector emits around Arabic contextual glyph forms — is
        // safe and stays.
        if crate::text::bidi::looks_rtl(&final_result) {
            // `str::lines()` strips trailing newlines, so `join("\n")` would
            // silently drop a terminal `\n` (or `\n\n`) that the whitespace
            // normalisation step above carefully preserved.  Restore the
            // suffix after reassembly so callers see a consistent document.
            let trailing_newlines: String = final_result
                .chars()
                .rev()
                .take_while(|&c| c == '\n')
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            final_result = final_result
                .lines()
                .map(|line| {
                    if crate::text::bidi::looks_rtl(line) {
                        strip_inline_emphasis_in_rtl(line)
                    } else {
                        line.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            if !trailing_newlines.is_empty() {
                final_result.push_str(&trailing_newlines);
            }
        }

        // Bidi-isolation markers (UAX #9 §2.4 — follow-up).
        //
        // The detector landed the geometric visual-vs-
        // logical RTL classifier in `text::bidi::detect_visual_order_run`
        // and the extractor now reverses content-stream visual-order
        // runs into logical order. That fixed the *codepoint sequence*
        // (Hebrew letters appear in correct reading order).
        //
        // What it did not fix: bidi-rendering contamination at run
        // boundaries. When a markdown viewer (Pandoc, GitHub, VS Code
        // preview, Obsidian) reads a paragraph with mixed LTR + RTL
        // content and applies the Unicode Bidirectional Algorithm, the
        // *neutral* characters at run boundaries (parens, commas,
        // periods, spaces) migrate visually across the boundary
        // because they inherit direction from surrounding strong
        // characters. UAX #9 §2.4 fixes this with explicit isolation
        // markers: U+2067 RLI / U+2069 PDI around an RTL run inside an
        // LTR paragraph, U+2066 LRI / U+2069 PDI around an LTR run
        // inside an RTL paragraph.
        //
        // Markdown ONLY — `extract_text` and `PlainTextConverter` skip
        // this step. Plain-text consumers do not honour UAX #9 and
        // would render the markers as literal garbage. Per the v0.3.55
        // plan `docs/releases/plans/v0.3.55/fix-537-followup-bidi-isolation-markers.md`.
        if crate::text::bidi::looks_rtl(&final_result) {
            final_result = wrap_bidi_isolates_per_line(&final_result);
        }

        // Append confirmed footnote definitions as a trailing block of
        // `[^N]: text` lines, separated from the body by a blank line.
        // Emitted after all body post-processing so the definition
        // markers are never mistaken for table/list syntax. Empty when
        // no footnotes were confirmed (byte-identical output).
        if !footnote_plan.definitions.is_empty() {
            let trailing_nl = final_result
                .chars()
                .rev()
                .take_while(|&c| c == '\n')
                .count();
            for _ in trailing_nl..2 {
                final_result.push('\n');
            }
            for def in &footnote_plan.definitions {
                final_result.push_str(def);
                final_result.push('\n');
            }
        }

        // Join adjacent links that share one target. Done here, over the
        // finished document, because a wrapped link arrives as one annotation
        // per line and the pieces are only side by side once every path —
        // paragraphs, list items, table cells — has laid them into the string.
        // Applied per line so a run can never cross a line break.
        if final_result.contains("](") {
            final_result = final_result
                .split('\n')
                .map(coalesce_adjacent_links)
                .collect::<Vec<_>>()
                .join("\n");
        }

        Ok(final_result)
    }
}

/// A footnote reference token: either a run of digits (`1`, `12`) or a
/// single footnote symbol (`*`, `†`, `‡`, `§`, `¶`). Markers and
/// definitions are matched by the equality of these tokens.
#[derive(Clone, PartialEq, Eq, Hash)]
enum FootnoteToken {
    /// Numeric marker; stored as the raw digit string so `[^12]` keeps
    /// the author's number.
    Number(String),
    /// Symbol marker (`*`/`†`/`‡`/`§`/`¶`).
    Symbol(char),
}

impl FootnoteToken {
    /// String used to match a marker against a definition (`"1"`, `"*"`).
    fn key(&self) -> String {
        match self {
            FootnoteToken::Number(s) => s.clone(),
            FootnoteToken::Symbol(c) => c.to_string(),
        }
    }
}

/// The result of footnote detection over one page's spans.
///
/// All index fields are positions into the `sorted` slice passed to
/// `detect_footnotes` (which is exactly the enumeration index used by
/// the render loop). Every collection is empty when no footnote was
/// confirmed, in which case rendering is byte-for-byte unchanged.
#[derive(Default)]
pub(super) struct FootnotePlan {
    /// span index → inline replacement text (`"[^1]"`).
    pub(super) inline_markers: std::collections::HashMap<usize, String>,
    /// span indices belonging to a confirmed definition block (suppressed
    /// from normal body rendering).
    pub(super) definition_spans: std::collections::HashSet<usize>,
    /// assembled definition lines (`"[^1]: Smith et al. 2019"`), ordered.
    pub(super) definitions: Vec<String>,
    /// The same definitions as (label, marker as printed, text), in the same
    /// order, for a surface that writes them in its own syntax. The text is
    /// in the syntax of the [`NoteRunWriter`] that wrote it.
    pub(super) definition_items: Vec<(String, String, String)>,
}

/// Whether `next` stands a table cell's gap after `prev` on their line: more
/// than two ems of the larger type between the end of the one and the start
/// of the other. A word space, however a justified line stretches it, is a
/// fraction of an em; the gap between two cells of a row, or to a tab stop,
/// is ems wide. A right-to-left row is read from the right, so a pair with
/// right-to-left letters is also measured leftward, from the end of the one
/// before to the start of the next, and its cells part as a left-to-right
/// row's do; a pair of left-to-right letters alone set leftward is a word
/// carried on from the line before, no cell. The pair cannot see its line's
/// direction: two cells of figures in a right-to-left row are measured
/// rightward only.
/// Only upright horizontal runs are compared: a turned run or one set in
/// vertical writing advances along another axis, where an x gap says
/// nothing about its line.
fn stand_a_cell_apart(prev: &TextSpan, next: &TextSpan) -> bool {
    let upright = |s: &TextSpan| s.wmode == 0 && s.rotation_degrees.abs() <= 0.5;
    if !upright(prev) || !upright(next) {
        return false;
    }
    let (a, b) = (prev.page_bbox(), next.page_bbox());
    let em = prev.font_size.abs().max(next.font_size.abs()).max(1.0);
    // Which ways the pair may be read, from its letters' bidirectional
    // class (UAX #9: R and AL, L): leftward when either run holds a
    // right-to-left letter, rightward when either holds a left-to-right one
    // or neither holds a letter (figures). A mixed pair — a Latin code beside
    // a right-to-left word, in a row of either direction — is measured both
    // ways, and its cells part whichever way the row runs; a word carried on
    // from the line before is measured only its own way, and is no cell.
    let has = |rtl: bool| {
        prev.text.chars().chain(next.text.chars()).any(|c| {
            if rtl {
                crate::text::bidi::is_strong_rtl(c)
            } else {
                crate::text::bidi::is_strong_ltr(c)
            }
        })
    };
    let (leftward, rightward) = (has(true), has(false) || !has(true));
    let gap = f32::max(
        if rightward {
            b.x - (a.x + a.width)
        } else {
            f32::NEG_INFINITY
        },
        if leftward {
            a.x - (b.x + b.width)
        } else {
            f32::NEG_INFINITY
        },
    );
    gap.is_finite() && gap > 2.0 * em
}

/// Whether two runs of a note's text, one after the other, are separate
/// words: a space is spelt at their seam; the second starts another line (the
/// boxes share no height, where a raised or lowered script overlaps its base)
/// or, in vertical writing, another column; or the page leaves a word gap
/// between them in their reading direction (§9.4.4). A subscript a producer
/// tags as a run of its own, set where its base ends, stays in its base's
/// word. A run with no extent says nothing about where it lies, so it parts,
/// as a note's runs always did.
fn note_runs_part(prev: &OrderedTextSpan, cur: &OrderedTextSpan) -> bool {
    let (a, b) = (&prev.span, &cur.span);
    let extentless = |r: &crate::layout::TextSpan| r.bbox.width <= 0.0 && r.bbox.height <= 0.0;
    if extentless(a) || extentless(b) {
        return true;
    }
    if a.text.ends_with(char::is_whitespace) || b.text.starts_with(char::is_whitespace) {
        return true;
    }
    if a.wmode == 1 && b.wmode == 1 {
        return super::starts_vertical_column(a, b);
    }
    let share_height = a.bbox.y < b.bbox.y + b.bbox.height && b.bbox.y < a.bbox.y + a.bbox.height;
    if !share_height {
        return true;
    }
    if crate::text::rtl_detector::is_rtl_dominant([a.text.as_str(), b.text.as_str()]) {
        // A right-to-left run steps left: the gap is from its end to the
        // previous run's start.
        return super::ordered_spans_have_gap(None, cur, prev);
    }
    super::ordered_spans_have_gap(None, prev, cur)
}

/// Adds a run of a note's text to what is written of the note, escaped for one
/// output syntax and linked to the run's target, if it has one.
pub(super) type NoteRunWriter = fn(&mut String, &str, Option<&str>);

/// The [`NoteRunWriter`] of Markdown.
fn write_note_run_markdown(out: &mut String, text: &str, link: Option<&str>) {
    let Some(destination) = link.and_then(super::markdown_link_destination) else {
        push_apart_from_a_bang(out, &escape_live_markup(text));
        return;
    };
    let label = text
        .replace('\\', "\\\\")
        .replace('[', "\\[")
        .replace(']', "\\]");
    let label = escape_live_markup(&label);
    push_apart_from_a_bang(out, &format!("[{label}]({destination})"));
}

/// The footnotes of a tagged page, from its structure (ISO 32000-1:2008 Table
/// 338): each `Note` element a `Reference` in the body cites is a definition,
/// its `Lbl` its label (a running number when it has none), and the
/// `Reference` whose text is that label is the marker. The structure is authoritative; nothing is guessed
/// from position or size.
fn tagged_footnotes(spans: &[&OrderedTextSpan], write_run: NoteRunWriter) -> FootnotePlan {
    use std::collections::HashMap;
    let mut plan = FootnotePlan::default();
    // The notes, in reading order: (label, text, span indices, the last run
    // of its text, whether a blank run was drawn since); `at` maps a note's
    // id to its entry.
    let mut notes: Vec<(String, String, Vec<usize>, Option<usize>, bool)> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    // The body references, by their text.
    let mut references: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, s) in spans.iter().enumerate() {
        let text = s.span.text.trim();
        let Some(id) = s.layout.note else {
            if s.layout.reference {
                references.entry(text).or_default().push(i);
            }
            continue;
        };
        let entry = *at.entry(id).or_insert_with(|| {
            notes.push((String::new(), String::new(), Vec::new(), None, false));
            notes.len() - 1
        });
        let entry = &mut notes[entry];
        if s.layout.note_label {
            entry.0.push_str(text);
        } else if text.is_empty() {
            // A run that draws only a space is the space between its
            // neighbours.
            entry.4 |= !s.span.text.is_empty();
        } else {
            if entry
                .3
                .is_some_and(|p| entry.4 || note_runs_part(spans[p], s))
            {
                entry.1.push(' ');
            }
            entry.3 = Some(i);
            entry.4 = false;
            write_run(&mut entry.1, text, s.link_uri.as_deref());
        }
        entry.2.push(i);
    }
    let mut names: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (n, (label, text, members, _, _)) in notes.into_iter().enumerate() {
        let printed = if label.is_empty() {
            (n + 1).to_string()
        } else {
            label
        };
        // The footnote's name is an identifier (it becomes HTML ids and
        // links): letters, digits, `-` and `_` of the printed label.
        let name: String = printed
            .chars()
            .filter(|c| c.is_alphanumeric() || matches!(c, '-' | '_'))
            .collect();
        // A label of symbols (`*`, `†`) has no identifier characters: a name
        // that no printed number can also take.
        let mut name = if name.is_empty() {
            format!("note{}", n + 1)
        } else {
            name
        };
        // Two notes with one label (`*` and `*`, `1` and `[1]`) stay two
        // footnotes.
        while !names.insert(name.clone()) {
            name.push('_');
        }
        // A note no reference in the body cites cannot be linked: it stays in
        // the flow where the page sets it (a producer may tag a page's whole
        // foot, every note together, as one Note with no label).
        let Some(cited) = references.get(printed.as_str()) else {
            continue;
        };
        for &i in cited {
            plan.inline_markers.insert(i, format!("[^{name}]"));
        }
        // A label the note prints at the head of its own text (no `Lbl`
        // element) is the definition's label, not part of its text.
        let text = match text.strip_prefix(printed.as_str()) {
            Some(rest) if rest.starts_with(char::is_whitespace) => rest.trim_start().to_string(),
            _ => text,
        };
        plan.definition_spans.extend(members.iter().copied());
        plan.definitions.push(format!("[^{name}]: {text}"));
        plan.definition_items.push((name, printed, text));
    }
    plan
}

/// Parse a whole span's text as a footnote *marker* token. Accepts a run
/// of 1–3 digits of any script or a single footnote symbol; anything else (letters, an
/// ordinal suffix like `th`, multi-symbol runs) yields `None`.
fn parse_footnote_marker_token(text: &str) -> Option<FootnoteToken> {
    let t = text.trim();
    if t.is_empty() {
        return None;
    }
    if t.chars().count() == 1 {
        let c = t.chars().next().unwrap();
        if matches!(c, '*' | '†' | '‡' | '§' | '¶') {
            return Some(FootnoteToken::Symbol(c));
        }
    }
    // Up to three digits of any script (`1`, `१`, `๑`).
    if t.chars().count() <= 3
        && t.chars()
            .all(|c| crate::text::numerals::digit_value(c).is_some())
    {
        return Some(FootnoteToken::Number(t.to_string()));
    }
    None
}

/// Parse a page-bottom definition line: a leading footnote token, an
/// optional single `.`/`)`/`:` separator, then the definition text. The
/// marker must be followed by whitespace or a separator (so `1st` or
/// `12x` do not falsely parse), and the remaining definition must be
/// non-empty.
fn split_leading_footnote_def(line: &str) -> Option<(FootnoteToken, String)> {
    let t = line.trim_start();
    let first = t.chars().next()?;
    let (token, consumed) = if matches!(first, '*' | '†' | '‡' | '§' | '¶') {
        (FootnoteToken::Symbol(first), first.len_utf8())
    } else if crate::text::numerals::digit_value(first).is_some() {
        let digits: String = t
            .chars()
            .take_while(|&c| crate::text::numerals::digit_value(c).is_some())
            .collect();
        if digits.chars().count() > 3 {
            return None;
        }
        let len = digits.len();
        (FootnoteToken::Number(digits), len)
    } else {
        return None;
    };
    let after = &t[consumed..];
    // Boundary: marker must be delimited from the definition text.
    if !(after.starts_with(char::is_whitespace) || after.starts_with(['.', ')', ':'])) {
        return None;
    }
    let rest = after.strip_prefix(['.', ')', ':']).unwrap_or(after);
    let def = rest.trim();
    if def.is_empty() {
        return None;
    }
    // A footnote definition is prose (a citation or note), not a stray numeric
    // run. Require a few letters so a math/table row like "2 2 1 2" — which
    // happens to lead with a digit token — is not mistaken for a definition.
    // Because a footnote is only emitted when a marker has a MATCHING
    // definition, rejecting the garbage def also suppresses the spurious inline
    // `[^n]` marker (the false-positive seen on math-heavy arXiv text).
    //
    // Counted in display columns (UAX #11), as a heading's words are: an
    // ideograph is a full column pair, so a two-ideograph note carries as
    // much as a three-letter one.
    let letters: String = def.chars().filter(|c| c.is_alphabetic()).collect();
    if crate::text::script_class::display_columns(&letters) < 3 {
        return None;
    }
    Some((token, def.to_string()))
}

/// Find the adjacent body span for a candidate superscript marker at
/// index `i`: the immediate predecessor or successor whose text carries a
/// letter (real prose, not another marker), preferring the larger font.
fn adjacent_body_span(spans: &[&OrderedTextSpan], i: usize) -> Option<usize> {
    let candidates = [i.checked_sub(1), (i + 1 < spans.len()).then_some(i + 1)];
    let mut best: Option<usize> = None;
    for c in candidates.into_iter().flatten() {
        if !spans[c].span.text.chars().any(|ch| ch.is_alphabetic()) {
            continue;
        }
        best = match best {
            Some(b) if spans[b].span.font_size >= spans[c].span.font_size => Some(b),
            _ => Some(c),
        };
    }
    best
}

/// Conservative, high-precision footnote detection (WS2.7).
///
/// A footnote is only emitted when BOTH halves are found and their tokens
/// match: (a) an inline superscript marker in body text — a small, raised
/// digit/symbol span — AND (b) a page-bottom definition line starting with
/// the same token in a smaller-than-body font. Missing either half leaves
/// the text untouched (a false footnote is worse than a missed one).
///
/// Thresholds (chosen for precision): a marker font must be < 0.75× its
/// adjacent body span and its baseline raised by > 0.1× that body font;
/// the definition band is the bottom 18% of the page's baseline range and
/// its leading span must be < 0.92× the body font.
///
/// `write_run` writes the notes' text in the syntax of the surface it is for.
pub(super) fn detect_footnotes(
    spans: &[&OrderedTextSpan],
    base_font_size: f32,
    write_run: NoteRunWriter,
) -> FootnotePlan {
    use std::collections::{HashMap, HashSet};
    if spans.iter().any(|s| s.layout.note.is_some()) {
        let plan = tagged_footnotes(spans, write_run);
        if !plan.definitions.is_empty() {
            return plan;
        }
    }
    let mut plan = FootnotePlan::default();
    if spans.len() < 2 || base_font_size <= 0.0 {
        return plan;
    }

    // Page baseline extent. Higher y = higher on the page.
    let (mut y_min, mut y_max) = (f32::MAX, f32::MIN);
    for s in spans {
        let y = s.span.bbox.y;
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    let y_range = y_max - y_min;
    if y_range <= 0.0 {
        return plan;
    }
    let bottom_cut = y_min + 0.18 * y_range;

    // --- Candidate definitions from the bottom band. ---
    let mut bottom: Vec<usize> = (0..spans.len())
        .filter(|&i| spans[i].span.bbox.y <= bottom_cut)
        .collect();
    bottom.sort_by(|&a, &b| {
        crate::utils::safe_float_cmp(spans[b].span.bbox.y, spans[a].span.bbox.y)
            .then(crate::utils::safe_float_cmp(spans[a].span.bbox.x, spans[b].span.bbox.x))
    });
    // Group bottom-band spans into lines by baseline proximity.
    let mut def_lines: Vec<Vec<usize>> = Vec::new();
    for &i in &bottom {
        let y = spans[i].span.bbox.y;
        if let Some(last) = def_lines.last_mut() {
            let ly = spans[last[0]].span.bbox.y;
            let tol = spans[i].span.font_size.max(1.0) * 0.6;
            if (ly - y).abs() <= tol {
                last.push(i);
                continue;
            }
        }
        def_lines.push(vec![i]);
    }
    // A baseline runs the width of the page, and on a two-column page each
    // column's foot sits on it: the left column's footnote and a line of the
    // right column's small print were one "line", read across the gutter.
    // Cut each baseline group where a gap wider than two ems opens between
    // one run's end and the next run's start; words and a marker never leave
    // one.
    // A piece cut from a line is a definition only if it opens at a
    // column's left edge, as a footnote does: other lines on the page start
    // there too. A display equation cut at its own wide gaps leaves pieces
    // that start mid-line, and one that opens with a digit would otherwise
    // read as a definition (`1 κ sw α`).
    let starts_a_column = |i: usize| {
        let lead = &spans[i].span;
        let em = lead.font_size.max(1.0);
        spans
            .iter()
            .filter(|o| {
                (o.span.bbox.x - lead.bbox.x).abs() <= 1.5
                    && (o.span.bbox.y - lead.bbox.y).abs() > em
            })
            .count()
            >= 2
    };
    // A column gutter runs down the middle of the page; an equation's wide
    // gaps fall anywhere. The page's middle, from its text's extent.
    let (page_left, page_right) = spans.iter().fold((f32::MAX, f32::MIN), |(l, r), o| {
        (l.min(o.span.bbox.x), r.max(o.span.bbox.x + o.span.bbox.width))
    });
    let page_mid = (page_left + page_right) / 2.0;
    let def_lines: Vec<Vec<usize>> = def_lines
        .into_iter()
        .flat_map(|mut line| {
            line.sort_by(|&a, &b| {
                crate::utils::safe_float_cmp(spans[a].span.bbox.x, spans[b].span.bbox.x)
            });
            let mut pieces: Vec<Vec<usize>> = Vec::new();
            for i in line {
                let s = &spans[i].span;
                // A cut at a gap wider than two ems that spans the page's
                // middle, on a line that starts at the page's left margin: a
                // footnote at the foot of the left column, not a centred
                // display equation or the indented rows of a matrix.
                let starts_new = pieces.last().and_then(|p| p.last()).is_none_or(|&prev| {
                    let p = &spans[prev].span;
                    let p_right = p.bbox.x + p.bbox.width;
                    let first = pieces
                        .first()
                        .and_then(|f| f.first())
                        .copied()
                        .unwrap_or(prev);
                    let first_x = spans[first].span.bbox.x;
                    s.bbox.x - p_right > 2.0 * s.font_size.max(1.0)
                        && p_right < page_mid
                        && s.bbox.x > page_mid
                        && (first_x - page_left).abs() <= 1.5
                });
                if starts_new {
                    pieces.push(vec![i]);
                } else if let Some(piece) = pieces.last_mut() {
                    piece.push(i);
                }
            }
            // The line's first piece opens the line; a later one must open
            // a column.
            pieces
                .into_iter()
                .enumerate()
                .filter(|(n, piece)| *n == 0 || starts_a_column(piece[0]))
                .map(|(_, piece)| piece)
                .collect::<Vec<_>>()
        })
        .collect();
    // token, member-span indices, definition text.
    let mut cand_defs: Vec<(FootnoteToken, Vec<usize>, String)> = Vec::new();
    for line in &def_lines {
        let mut ordered = line.clone();
        ordered.sort_by(|&a, &b| {
            crate::utils::safe_float_cmp(spans[a].span.bbox.x, spans[b].span.bbox.x)
        });
        // The leading (marker) span must be in a smaller-than-body font.
        if spans[ordered[0]].span.font_size >= base_font_size * 0.92 {
            continue;
        }
        // And it must open its printed line. The line grouping above compares
        // each span with its group's first span, at a tolerance from the
        // incoming span's own size, so on a two-column page a small exponent
        // can split from its own line and lead a "line" of the rest of an
        // equation: `ds² = dr² + … a well-known result is that` became the
        // definition `2 = dr 2 + …` on a two-column paper. A footnote
        // definition's marker stands at the line's left edge; an exponent has
        // its base glyph ending right beside it on the same baseline.
        let lead = &spans[ordered[0]].span;
        let em = lead.font_size.max(1.0);
        let follows_text_on_its_line = spans.iter().any(|o| {
            let o = &o.span;
            let right = o.bbox.x + o.bbox.width;
            (o.bbox.y - lead.bbox.y).abs() <= em * 0.5
                && o.bbox.x < lead.bbox.x
                && lead.bbox.x - right < em * 0.5
                && o.text.chars().any(|c| c.is_alphanumeric())
        });
        if follows_text_on_its_line {
            continue;
        }
        let mut text = String::new();
        // The runs before the previous one, and the previous one, as the
        // body's seam test reads them.
        let mut before_prev: Option<super::RunEnd> = None;
        let mut prev_run: Option<&OrderedTextSpan> = None;
        for &si in &ordered {
            let ord = spans[si];
            let run = &ord.span;
            let t = run.text.trim();
            if t.is_empty() {
                continue;
            }
            // Runs of one line meet with a space only where the line has
            // one, by the seam test the body's runs are joined by: a space
            // drawn at a run's edge, a word gap, a change of font a word
            // space apart, two labels drawn across each other, or the mark
            // the note opens with. A subscript drawn against its base (`H`
            // then a lowered `2`) is one word, as in the body.
            let spaced = prev_run.is_some_and(|prev| {
                prev.span.text.ends_with(char::is_whitespace)
                    || run.text.starts_with(char::is_whitespace)
                    || (parse_footnote_marker_token(&prev.span.text).is_some()
                        && text.trim() == prev.span.text.trim())
                    || super::ordered_spans_have_gap(before_prev, prev, ord)
            });
            if spaced && !text.ends_with(' ') {
                text.push(' ');
            }
            write_run(&mut text, t, None);
            before_prev = prev_run.map(|p| super::RunEnd::of(&p.span));
            prev_run = Some(ord);
        }
        // A row of a form's boxes is no note: its small box numbers recur
        // along it after the first one, each before its field's value set
        // larger (`12 value 14 value 16 value …`). A note's mark opens its
        // line once; two more numbers of the mark's size, each before a
        // larger run, make it a row of labels (layout heuristic; the spec is
        // silent on reference marks).
        let lead_size = spans[ordered[0]].span.font_size;
        let labels_along = ordered
            .iter()
            .enumerate()
            .skip(1)
            .filter(|&(n, &si)| {
                let r = &spans[si].span;
                // A box's number labels the field value set after it, larger;
                // a note's own text, a page number in it, goes on in the
                // note's size (`See pages 12 and 14`).
                let before_larger = ordered
                    .get(n + 1)
                    .is_some_and(|&next| spans[next].span.font_size >= 1.2 * r.font_size.max(0.1));
                (r.font_size - lead_size).abs() <= 0.1 * lead_size.max(1.0)
                    && before_larger
                    && matches!(
                        parse_footnote_marker_token(&r.text),
                        Some(FootnoteToken::Number(_))
                    )
            })
            .count();
        if labels_along >= 2 {
            continue;
        }
        if let Some((token, def)) = split_leading_footnote_def(&text) {
            cand_defs.push((token, ordered, def));
        } else if let Some((_, members, def)) = cand_defs.last_mut() {
            // A line that opens with no marker, set as the definition before it
            // is and a line pitch under its last line, is that definition's
            // next line: a note wraps like any paragraph.
            let last = &spans[*members.last().unwrap_or(&ordered[0])].span;
            let this = &spans[ordered[0]].span;
            let em = last.font_size.max(1.0);
            let drop = last.bbox.y - this.bbox.y;
            if (this.font_size - last.font_size).abs() <= 0.5
                && drop > 0.0
                && drop <= 1.6 * em
                // A wrapped line starts at the note's own left edge, or a
                // little in from it: text of another column is not its wrap.
                && (this.bbox.x - spans[members[0]].span.bbox.x).abs() <= 3.0 * em
            {
                members.extend(ordered.iter().copied());
                if !def.ends_with(' ') {
                    def.push(' ');
                }
                def.push_str(text.trim());
            }
        }
    }
    if cand_defs.is_empty() {
        return plan;
    }

    // --- Candidate inline markers in body text. ---
    let mut cand_markers: Vec<(usize, FootnoteToken)> = Vec::new();
    for i in 0..spans.len() {
        let s = spans[i];
        if s.span.bbox.y <= bottom_cut {
            continue; // markers live in body text, not the bottom band
        }
        let token = match parse_footnote_marker_token(&s.span.text) {
            Some(t) => t,
            None => continue,
        };
        let adj = match adjacent_body_span(spans, i) {
            Some(a) => a,
            None => continue,
        };
        let body = spans[adj];
        // Meaningfully smaller font.
        if s.span.font_size >= body.span.font_size * 0.75 {
            continue;
        }
        // Baseline raised relative to the body span (superscript), or a rise
        // the run declares itself (`Ts`, §9.3.7): a superscript set against
        // its base is put on the base's baseline before this sees it.
        let declared_raise =
            s.span.text_rise.is_finite() && s.span.text_rise >= super::DECLARED_RISE_RATIO;
        if s.span.bbox.y <= body.span.bbox.y + body.span.font_size * 0.1 && !declared_raise {
            continue;
        }
        // Still on roughly the same line (inline, not a separate row).
        if (s.span.bbox.y - body.span.bbox.y).abs() > body.span.font_size * 1.2 {
            continue;
        }
        // A footnote reference attaches to the end of a WORD ("compressible¹").
        // A raised digit that immediately follows another digit (or a lone
        // variable) is a sub/superscript inside an equation, not a footnote —
        // the false positive in math-heavy academic text, where a math
        // subscript coincidentally matches a real footnote number. Suppress a
        // marker whose immediate predecessor on the same line ends in a digit.
        if let Some(prev) = i.checked_sub(1) {
            let p = spans[prev];
            let same_line =
                (p.span.bbox.y - s.span.bbox.y).abs() <= s.span.font_size.max(1.0) * 1.5;
            if same_line {
                if let Some(last) = p.span.text.trim_end().chars().next_back() {
                    if crate::text::numerals::digit_value(last).is_some() {
                        continue;
                    }
                    // Nor does a note's mark follow a sign or a slash: that
                    // is the exponent or index of the expression.
                    let operator = matches!(
                        last,
                        '+' | '-'
                            | '='
                            | '/'
                            | '<'
                            | '>'
                            | '('
                            | '['
                            | '{'
                            | '^'
                            | '_'
                            | '|'
                            | '\u{00B1}'
                            | '\u{00D7}'
                            | '\u{00F7}'
                            | '\u{2010}'..='\u{2016}'
                    ) || ('\u{2200}'..='\u{22FF}').contains(&last);
                    if operator {
                        continue;
                    }
                }
            }
        }
        cand_markers.push((i, token));
    }
    if cand_markers.is_empty() {
        return plan;
    }

    // --- Confirm tokens present in BOTH sets, assign labels. ---
    let def_tokens: HashSet<String> = cand_defs.iter().map(|(t, _, _)| t.key()).collect();
    // token key → label name used inside `[^ ]` (digits, or a sequential
    // id for symbols in first-appearance order).
    let mut token_name: HashMap<String, String> = HashMap::new();
    let mut symbol_counter: u32 = 0;
    for (i, token) in &cand_markers {
        let key = token.key();
        if !def_tokens.contains(&key) {
            continue;
        }
        let name = token_name
            .entry(key)
            .or_insert_with(|| match token {
                FootnoteToken::Number(s) => s.clone(),
                // A symbol's label is its own: a number would be taken for
                // the numbered note of that number.
                FootnoteToken::Symbol(_) => {
                    symbol_counter += 1;
                    format!("s{symbol_counter}")
                },
            })
            .clone();
        plan.inline_markers.insert(*i, format!("[^{name}]"));
    }
    if plan.inline_markers.is_empty() {
        return plan;
    }

    // --- Emit definitions for confirmed tokens (first line per token). ---
    let mut seen: HashSet<String> = HashSet::new();
    let mut ordered_defs: Vec<(u32, String, (String, String, String))> = Vec::new();
    for (token, indices, def) in &cand_defs {
        let key = token.key();
        let name = match token_name.get(&key) {
            Some(n) => n.clone(),
            None => continue,
        };
        if !seen.insert(key) {
            continue;
        }
        for &si in indices {
            plan.definition_spans.insert(si);
        }
        let order = name.parse::<u32>().unwrap_or(u32::MAX);
        ordered_defs.push((
            order,
            format!("[^{name}]: {def}"),
            (name.clone(), token.key(), def.clone()),
        ));
    }
    ordered_defs.sort_by_key(|(o, _, _)| *o);
    plan.definitions = ordered_defs.iter().map(|(_, s, _)| s.clone()).collect();
    plan.definition_items = ordered_defs.into_iter().map(|(_, _, item)| item).collect();
    plan
}

/// Walk `text` line by line and wrap each line's RTL runs (or LTR
/// runs inside RTL-dominant lines) with Unicode bidi-isolation
/// markers per UAX #9 §2.4. Pure-LTR lines (no RTL chars) are
/// returned unchanged byte-for-byte.
///
/// Block direction is decided per *line* because markdown line
/// breaks (`\n`) implicitly start a new bidi paragraph in every
/// viewer that honours UAX #9. We use
/// [`crate::text::bidi::paragraph_is_rtl`] which follows §3.3.1
/// (first-strong-character rule).
///
/// Trailing newlines are preserved (`str::lines()` would otherwise
/// drop them) so the document-level newline shape stays intact.
fn wrap_bidi_isolates_per_line(text: &str) -> String {
    let trailing_newlines: String = text
        .chars()
        .rev()
        .take_while(|&c| c == '\n')
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::with_capacity(text.len() + 16);
    for (i, line) in lines.iter().enumerate() {
        if crate::text::bidi::looks_rtl(line) {
            let block_is_rtl = crate::text::bidi::paragraph_is_rtl(line);
            out.push_str(&crate::text::bidi::wrap_rtl_isolates(line, block_is_rtl));
        } else {
            out.push_str(line);
        }
        if i + 1 < lines.len() {
            out.push('\n');
        }
    }
    if !trailing_newlines.is_empty() {
        out.push_str(&trailing_newlines);
    }
    out
}

/// Remove markdown `**` and `*` emphasis pairs that surround RTL
/// (Arabic / Hebrew) tokens. Inserted by the bold/italic detector
/// when the source PDF reports a font-weight change between
/// contextual glyph forms (initial / medial / final shapes); they
/// fragment the line into spurious emphasis spans and break bidi
/// reordering. Keeps emphasis around purely LTR runs intact.
///
/// Implementation note: the byte-position search via
/// `find_matching` is safe even on multi-byte UTF-8 because we only
/// look for ASCII `*` (0x2A) which never appears as a continuation
/// byte; matched indices always fall on a UTF-8 boundary. We then
/// build the output by appending UTF-8 string slices between the
/// matched positions, never reinterpreting individual bytes as
/// chars. (Copilot review #3108056051: the previous implementation
/// emitted `bytes[i] as char` for non-marker bytes and corrupted
/// non-ASCII content like `בנימין * world` → `×<ctrl>×<ctrl>... * world`.)
fn strip_inline_emphasis_in_rtl(line: &str) -> String {
    // Cheap path: if there are no asterisks, nothing to do.
    if !line.contains('*') {
        return line.to_string();
    }
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    let mut last_copy = 0;
    while i < bytes.len() {
        // Try to match `**` first.
        if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            if let Some(close) = find_matching(bytes, i + 2, b"**") {
                // Copy any text that came before this `**` token verbatim.
                if i > last_copy {
                    out.push_str(&line[last_copy..i]);
                }
                let inner = &line[i + 2..close];
                if crate::text::bidi::looks_rtl(inner) {
                    out.push_str(inner);
                } else {
                    out.push_str("**");
                    out.push_str(inner);
                    out.push_str("**");
                }
                i = close + 2;
                last_copy = i;
                continue;
            }
        }
        // Then `*` (italic).
        if bytes[i] == b'*' {
            if let Some(close) = find_matching(bytes, i + 1, b"*") {
                if i > last_copy {
                    out.push_str(&line[last_copy..i]);
                }
                let inner = &line[i + 1..close];
                if crate::text::bidi::looks_rtl(inner) {
                    out.push_str(inner);
                } else {
                    out.push('*');
                    out.push_str(inner);
                    out.push('*');
                }
                i = close + 1;
                last_copy = i;
                continue;
            }
        }
        i += 1;
    }
    if last_copy < bytes.len() {
        out.push_str(&line[last_copy..]);
    }
    out
}

fn find_matching(bytes: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    let mut i = from;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Detect a multi-column gutter between two spans on the same baseline.
///
/// Used by the markdown converter to refine its `same_line` gate: two
/// spans at the same y but separated by a large horizontal gap are
/// almost certainly in different columns (newspaper / two-column
/// academic paper). They must NOT be merged into one paragraph even
/// if their `block_id`s suggest a structural transition would be
/// suppressed by the same-line gate.
///
/// Returns true in two distinct shapes:
///
/// 1. **Forward column gap.** The horizontal gap from the right edge
///    of the previous span to the left edge of the current span
///    exceeds `max(3 × font_size, 30 pt)`. 3× font size catches
///    typical body-text columns (12pt body → 36pt gutter); the 30pt
///    floor catches small-font cases where a literal 36pt gap would
///    be too lenient.
///
/// 2. **Backward column wrap (x went backwards on the same baseline).**
///    LTR text on a single visual line always advances x forward; if
///    the current span starts to the left of the previous span by
///    more than `2 × font_size`, that is a column-major reading order
///    wrapping from the end of one column back to the top of the
///    next. A scanned newspaper's struct tree emits content this way:
///    `garden` far right ends a column, `Harbour` far left starts the
///    next, both at the same baseline. Without the backward-wrap
///    detection the converter joins them into the nonsense token
///    `gardenHarbour`.
///
/// Marker wrapped around a fully-monospace plain paragraph at flush time so
/// `fence_monospace_blocks` can recognise and fuse consecutive ones. NUL never
/// occurs in extracted text, so it is unambiguous and is always removed.
const MONO_SENTINEL: char = '\u{0}';

/// `table` with its first `header_rows` rows merged into one header row:
/// each column's header text is the header cells covering it, top to
/// bottom, joined with a space.
fn merge_header_rows(table: &Table, header_rows: usize) -> Table {
    let (placed, width) = table.placements();
    let mut columns: Vec<Vec<String>> = vec![Vec::new(); width.max(table.col_count)];
    /// How many bytes one header may repeat over the columns its cells span.
    const REPEATED_HEADER_BYTES: usize = 64 * 1024;
    let mut allowance = REPEATED_HEADER_BYTES;
    for row in placed.iter().take(header_rows) {
        for &(col, cell) in row {
            let text = cell.text.trim();
            if text.is_empty() {
                continue;
            }
            let mut span = cell.colspan.max(1) as usize;
            // Repeated over a wide span, a long text outgrew the file it came
            // from; past the allowance it is written once.
            let repeated = text.len().saturating_mul(span - 1);
            if repeated > allowance {
                span = 1;
            } else {
                allowance -= repeated;
            }
            for column in columns.iter_mut().skip(col).take(span) {
                column.push(text.to_string());
            }
        }
    }
    let mut header = crate::structure::TableRow::new(true);
    for column in columns {
        header.add_cell(crate::structure::TableCell::new(column.join(" "), true));
    }
    let mut merged = table.clone();
    merged.rows = std::iter::once(header)
        .chain(table.rows[header_rows..].iter().cloned())
        .collect();
    merged.has_header = true;
    merged
}

/// Emit a plain (non-heading, non-list) paragraph, wrapping it in
/// [`MONO_SENTINEL`] markers when it is entirely monospace so the fence pass
/// can fuse a run of them into one code block.
/// Whether `next` is the line after a paragraph's indented first line,
/// `first`: in its type (sizes within a twentieth), its top a line's pitch
/// under the first's top (one and six tenths of the size at most), starting
/// an indent before the first (half a size to three sizes) and ending where
/// the first ends (within a size). A run that holds more lines than one is
/// measured by its top, where its first line stands.
fn goes_on_from_an_indented_first_line(first: &TextSpan, next: &TextSpan) -> bool {
    let size = first.font_size.max(next.font_size).max(1.0);
    let top = |s: &TextSpan| s.bbox.y + s.bbox.height.abs();
    let drop = top(first) - top(next);
    let indent = first.bbox.x - next.bbox.x;
    (first.font_size - next.font_size).abs() <= 0.05 * size
        && drop > 0.0
        && drop <= 1.6 * size
        && indent >= 0.5 * size
        && indent <= 3.0 * size
        && (first.bbox.right() - next.bbox.right()).abs() <= size
}

fn push_plain_paragraph(result: &mut String, line: &str, mono: bool) {
    if mono && !line.is_empty() {
        result.push(MONO_SENTINEL);
        result.push_str(line);
        result.push(MONO_SENTINEL);
    } else {
        if reads_as_block_syntax(line) {
            result.push('\\');
        }
        result.push_str(line);
    }
    result.push_str("\n\n");
}

/// Whether a paragraph line of the page's text would be read as Markdown
/// block syntax: a thematic break or setext underline — a run of `-`, `_`,
/// `*` or `=` and nothing else (CommonMark §4.1, §4.3), such as a form's
/// answer blank — or an ATX heading, one to six `#` then a space or the end
/// (§4.2). A backslash before the first character keeps it text.
fn reads_as_block_syntax(line: &str) -> bool {
    let t = line.trim();
    // A lone `-` or `+` is an empty list item, not the dash the page shows.
    if matches!(t, "-" | "+") {
        return true;
    }
    let mut marks = t.chars().filter(|c| !c.is_whitespace());
    if let Some(first) = marks.next() {
        if matches!(first, '-' | '_' | '=')
            && marks.clone().all(|c| c == first)
            && t.chars().filter(|&c| c == first).count() >= 3
        {
            return true;
        }
    }
    let hashes = t.chars().take_while(|&c| c == '#').count();
    (1..=6).contains(&hashes) && t[hashes..].chars().next().is_none_or(|c| c == ' ')
}

/// Apply a structure pass to the text between fenced code blocks only.
///
/// The passes that recover headings and lists read a line's shape — `# ` at
/// its start, a numeral — and a code block's lines have those shapes for
/// reasons of their own: a shell comment is `# …`. A fence's body is written
/// out as it came.
fn outside_fences(md: &str, pass: impl Fn(&str) -> String) -> String {
    let mut out = String::with_capacity(md.len());
    let mut prose = String::new();
    // The length of the open fence: a longer one closes it, a shorter one is
    // text in it.
    let mut open_fence: Option<usize> = None;
    for line in md.split_inclusive('\n') {
        let ticks = line.trim_start().chars().take_while(|&c| c == '`').count();
        let is_fence = ticks >= 3;
        if let Some(n) = open_fence {
            out.push_str(line);
            if is_fence && ticks >= n && line.trim().chars().all(|c| c == '`') {
                open_fence = None;
            }
        } else if is_fence {
            out.push_str(&pass(&prose));
            prose.clear();
            out.push_str(line);
            open_fence = Some(ticks);
        } else {
            prose.push_str(line);
        }
    }
    out.push_str(&pass(&prose));
    out
}

/// Fuse consecutive monospace paragraphs (each flagged with [`MONO_SENTINEL`])
/// into a single fenced code block, preserving their internal line breaks.
/// A run of one or more sentinel-marked paragraphs becomes:
/// ```text
/// ```
/// line 1
/// line 2
/// ```
/// ```
/// Non-marked paragraphs pass through unchanged; the markers are always
/// stripped (so even a lone inline NUL, which never occurs anyway, is removed).
fn fence_monospace_blocks(s: &str) -> String {
    if !s.contains(MONO_SENTINEL) {
        return s.to_string();
    }
    let paras: Vec<&str> = s.split("\n\n").collect();
    let mut out: Vec<String> = Vec::with_capacity(paras.len());
    let mut code: Vec<String> = Vec::new();
    let flush_code = |code: &mut Vec<String>, out: &mut Vec<String>| {
        if !code.is_empty() {
            let body = code.join("\n");
            // A fence around whitespace-only content carries no information and,
            // on a scanned / blank page (whose only spans are stray whitespace),
            // it would make the page's Markdown non-empty — masking the empty
            // state and suppressing the `[OCR REQUIRED]` annotation. Drop it.
            if body.trim().is_empty() {
                code.clear();
                return;
            }
            // The fence is longer than any run of backticks in the code
            // (CommonMark 0.31 §4.5), which the code then cannot close.
            let longest = body.split(|c| c != '`').map(str::len).max().unwrap_or(0);
            let fence = "`".repeat((longest + 1).max(3));
            out.push(format!("{fence}\n{body}\n{fence}"));
            code.clear();
        }
    };
    for p in paras {
        let trimmed = p.trim();
        if let Some(inner) = trimmed
            .strip_prefix(MONO_SENTINEL)
            .and_then(|t| t.strip_suffix(MONO_SENTINEL))
        {
            code.push(inner.to_string());
        } else {
            flush_code(&mut code, &mut out);
            // Defensive: strip any stray sentinel from a normal paragraph.
            if p.contains(MONO_SENTINEL) {
                out.push(p.replace(MONO_SENTINEL, ""));
            } else {
                out.push(p.to_string());
            }
        }
    }
    flush_code(&mut code, &mut out);
    out.join("\n\n")
}

#[cfg(test)]
fn is_column_gap(prev: &OrderedTextSpan, current: &OrderedTextSpan) -> bool {
    is_column_gap_in(prev, current, &super::PageRhythm::default())
}

/// [`is_column_gap`] on a page whose own line pitch is `rhythm`: a wrap
/// drops by about one line, which on a widely spaced page is more than two
/// sizes.
fn is_column_gap_in(
    prev: &OrderedTextSpan,
    current: &OrderedTextSpan,
    rhythm: &super::PageRhythm,
) -> bool {
    let prev_right = prev.span.bbox.x + prev.span.bbox.width;
    let cur_left = current.span.bbox.x;
    let font_size = current.span.font_size.max(prev.span.font_size);

    // Right-to-left text reads with *decreasing* X, so the backward-X "column
    // wrap" heuristic below (which assumes left-to-right flow) is inverted for
    // it: an RTL line's spans, ordered into logical reading order, step left on
    // every word. Treating that as a column boundary splits the line into one
    // paragraph/heading per word (Arabic/Hebrew titles and prose). The RTL
    // reading-order pass has already placed these spans correctly, so skip the
    // backward-X branch when both sides are RTL.
    // A whitespace / neutral span between two RTL words is part of the RTL
    // flow (it has no direction of its own), so it must not break the RTL
    // context — otherwise every word→space→word step inside a right-to-left
    // line reads as a same-baseline column gap and the line shatters into one
    // paragraph per word. This covers both a pure-space separator and a short
    // neutral-punctuation one (e.g. " ," / " ." between two words): per UAX #9
    // such neutrals inherit the surrounding right-to-left direction, so a span
    // of ≤2 non-alphanumeric chars is RTL-friendly too.
    let rtl_friendly = |t: &str| {
        let s = t.trim();
        crate::text::bidi::looks_rtl(t)
            || s.is_empty()
            || (s.chars().count() <= 2 && !s.chars().any(|c| c.is_alphanumeric()))
    };
    let both_rtl = rtl_friendly(&prev.span.text)
        && rtl_friendly(&current.span.text)
        && (crate::text::bidi::looks_rtl(&prev.span.text)
            || crate::text::bidi::looks_rtl(&current.span.text));

    // Backward wrap: x went meaningfully backwards. This is the signature of
    // BOTH a within-column line wrap (X resets to the column's left margin) and
    // a genuine column transition (X jumps to the next column). They are told
    // apart by Y: a normal line wrap steps DOWN by about one line, whereas a
    // column transition jumps back UP to the next column's top (Y increases) or
    // drops far more than a line. Only the latter is a column boundary —
    // treating a plain wrap as one splits every wrapped line in a narrow column
    // into its own paragraph (multi-column newspaper / journal bodies).
    if !both_rtl && cur_left + font_size * 2.0 < prev.span.bbox.x {
        // A within-column line wrap drops by about ONE line; a column
        // transition either jumps back UP (Y increases), drops far more than a
        // line, or stays on roughly the SAME baseline (a balanced column whose
        // next column resumes at the same height). Only a ~one-line downward
        // step is an ordinary wrap.
        let y_drop = prev.span.bbox.y - current.span.bbox.y;
        if y_drop > font_size * 0.5 && y_drop < rhythm.wrap_drop_limit(&prev.span, font_size) {
            return false; // ordinary line wrap, not a column boundary
        }
        return true;
    }

    // Forward gutter: gap exceeds typical inter-word spacing.
    let gap = cur_left - prev_right;
    if gap <= 0.0 {
        return false;
    }
    // The gap after a run that ends in a leader, to a run on its own baseline,
    // is what the leader leads across: a label and the value it points at (a
    // price list, a contents entry) are one line however far apart they stand.
    if super::ends_with_a_leader(&prev.span.text)
        && (prev.span.bbox.y - current.span.bbox.y).abs() <= 0.2 * font_size
    {
        return false;
    }
    // A form field's value on its label's baseline is that label's value,
    // however far across its field stands (§12.7.3): the label's line. The
    // run before it is page text, its label; another field's value on the
    // same baseline (the next column of a form) is not.
    if crate::document::is_widget_span(&current.span)
        && !crate::document::is_widget_span(&prev.span)
        && (prev.span.bbox.y - current.span.bbox.y).abs() <= 0.2 * font_size
    {
        return false;
    }
    gap > crate::layout::column_thresholds::line_break_gap_pt(font_size)
}

impl Default for MarkdownOutputConverter {
    fn default() -> Self {
        Self::new()
    }
}

/// The entries of a table of contents as a Markdown list: each paragraph is
/// one entry on one line; a block that is already a list, a table, a quote, a
/// heading or a code fence is kept as it is.
fn toc_markdown_entries(body: &str) -> String {
    fn is_block_syntax(line: &str) -> bool {
        let t = line.trim_start();
        t.starts_with('|')
            || t.starts_with("- ")
            || t.starts_with("* ")
            || t.starts_with("> ")
            || t.starts_with('#')
            || t.starts_with("```")
            || is_ordered_marker_line(t)
    }
    fn is_ordered_marker_line(t: &str) -> bool {
        let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
        digits > 0 && t[digits..].starts_with(". ")
    }
    body.trim()
        .split("\n\n")
        .map(|chunk| {
            if chunk.lines().any(is_block_syntax) {
                chunk.to_string()
            } else {
                let line = chunk.split_whitespace().collect::<Vec<_>>().join(" ");
                format!("- {line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

impl OutputConverter for MarkdownOutputConverter {
    fn convert(&self, spans: &[OrderedTextSpan], config: &TextPipelineConfig) -> Result<String> {
        let planned = super::plan_images(spans, config);
        let config = planned.as_ref().unwrap_or(config);
        let mut out = self.render_spans(spans, &[], config)?;
        Self::append_unplaced_images(&mut out, config);
        Ok(out)
    }

    fn convert_with_tables(
        &self,
        spans: &[OrderedTextSpan],
        tables: &[Table],
        config: &TextPipelineConfig,
    ) -> Result<String> {
        let tables = super::tables_without_heading_layouts(spans, tables);
        let planned = super::plan_images(spans, config);
        let config = planned.as_ref().unwrap_or(config);
        let mut out = self.render_spans(spans, &tables, config)?;
        Self::append_unplaced_images(&mut out, config);
        Ok(out)
    }

    fn name(&self) -> &'static str {
        "MarkdownOutputConverter"
    }

    fn mime_type(&self) -> &'static str {
        "text/markdown"
    }
}

#[cfg(test)]
#[path = "_tests/markdown__heading_shape_probe.rs"]
pub(crate) mod heading_shape_probe;

/// What follows a run on its baseline that makes it a contents entry: leaders
/// (a mark repeated toward the page number), or a page number alone at the
/// page's right text edge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct EntryMarks {
    pub(crate) leaders: bool,
    pub(crate) page_number: bool,
}

/// More runs than this within a run's baseline band and the line is not
/// looked over: no contents line holds so many, and a crafted page of
/// thousands of runs on one baseline then costs nothing here.
const MAX_RUNS_NEAR_A_BASELINE: usize = 512;

/// The contents entries of one page, asked run by run: the page's runs
/// grouped by baseline (whole points) once, the right text edge measured
/// once, and each run's answer kept, so a run is looked at against its own
/// line's runs only and at most once.
pub(crate) struct ContentsIndex<'s, 'a> {
    sorted: &'s [&'a OrderedTextSpan],
    bands: std::collections::BTreeMap<i32, Vec<usize>>,
    page_right: f32,
    marks: Vec<std::cell::Cell<Option<EntryMarks>>>,
    leadered: std::cell::Cell<Option<bool>>,
}

impl<'s, 'a> ContentsIndex<'s, 'a> {
    pub(crate) fn new(sorted: &'s [&'a OrderedTextSpan]) -> Self {
        let mut bands: std::collections::BTreeMap<i32, Vec<usize>> = Default::default();
        for (k, o) in sorted.iter().enumerate() {
            if o.span.bbox.y.is_finite() {
                bands
                    .entry(o.span.bbox.y.floor() as i32)
                    .or_default()
                    .push(k);
            }
        }
        ContentsIndex {
            sorted,
            bands,
            page_right: MarkdownOutputConverter::page_right(sorted),
            marks: vec![std::cell::Cell::new(None); sorted.len()],
            leadered: std::cell::Cell::new(None),
        }
    }

    /// The runs whose baselines lie within the band a line of the run at
    /// `at` can reach (three tenths of its em either way), or `None` past
    /// `MAX_RUNS_NEAR_A_BASELINE`.
    fn near(&self, at: usize) -> Option<Vec<usize>> {
        let this = &self.sorted.get(at)?.span;
        let em = this.font_size.max(1.0);
        let reach = 0.3 * em.min(400.0);
        if !this.bbox.y.is_finite() {
            return None;
        }
        let lo = (this.bbox.y - reach).floor() as i32;
        let hi = (this.bbox.y + reach).floor() as i32;
        let mut near = Vec::new();
        for ks in self.bands.range(lo..=hi).map(|(_, v)| v) {
            near.extend_from_slice(ks);
            if near.len() > MAX_RUNS_NEAR_A_BASELINE {
                return None;
            }
        }
        Some(near)
    }

    /// What follows the run at `at` on its baseline.
    pub(crate) fn marks(&self, at: usize) -> EntryMarks {
        let Some(slot) = self.marks.get(at) else {
            return EntryMarks::default();
        };
        if let Some(m) = slot.get() {
            return m;
        }
        let m = self
            .near(at)
            .map(|near| {
                MarkdownOutputConverter::entry_marks(self.sorted, at, near, self.page_right)
            })
            .unwrap_or_default();
        slot.set(Some(m));
        m
    }

    /// Whether some run of the page is followed by leaders: then the page
    /// lists contents, and a page number alone at the right edge ends an
    /// entry too. On a page without leaders a number at the right edge is a
    /// column of figures as often as a page number.
    fn leadered(&self) -> bool {
        if let Some(l) = self.leadered.get() {
            return l;
        }
        let l = (0..self.sorted.len()).any(|k| {
            self.sorted[k].span.text.chars().any(char::is_alphanumeric) && self.marks(k).leaders
        });
        self.leadered.set(Some(l));
        l
    }

    /// Whether the line of the run at `at`, from that run rightward along
    /// its baseline, holds a contents entry: a run there followed by leaders,
    /// or by a page number at the right edge on a page that has leaders. A
    /// part's line whose number is a run of its own (`II`, the title, the
    /// page number) is one entry.
    pub(crate) fn line_holds(&self, at: usize) -> bool {
        let Some(this) = self.sorted.get(at).map(|o| &o.span) else {
            return false;
        };
        let em = this.font_size.max(1.0);
        let Some(near) = self.near(at) else {
            return false;
        };
        near.into_iter().any(|k| {
            let o = &self.sorted[k].span;
            (o.bbox.y - this.bbox.y).abs() < 0.3 * em
                && o.bbox.x >= this.bbox.x - 0.5 * em
                && o.text.chars().any(char::is_alphanumeric)
                && {
                    let m = self.marks(k);
                    m.leaders || m.page_number && self.leadered()
                }
        })
    }
}

#[cfg(test)]
#[path = "_tests/markdown__tests.rs"]
mod tests;
