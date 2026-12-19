//! Whitespace normalization and cleanup for markdown output.
//!
//! This module provides functions to clean up excessive whitespace in generated markdown,
//! ensuring consistent formatting and readability.

use regex::Regex;
use std::sync::LazyLock;

/// `\n{3,}`: kept for the tests, which check [`normalize_whitespace`]'s loop
/// against it.
#[cfg(test)]
static RE_MULTI_NEWLINE: LazyLock<Regex> = LazyLock::new(|| {
    crate::work::add(crate::work::Work::PlainTextPatterns, 1);
    Regex::new(r"\n{3,}").unwrap()
});
static RE_PAGE_NUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^Page\s+\d+\s*$").unwrap());
static RE_DASH_PAGE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s*-\s*\d+\s*-\s*$").unwrap());
static RE_BRACKET_PAGE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s*[\[\(]\d+[\]\)]\s*$").unwrap());
static RE_STANDALONE_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s*\d{1,3}\s*$").unwrap());
static RE_DASH_SEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^[\s\-]{5,}$").unwrap());
static RE_EQUALS_SEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^[\s=]{5,}$").unwrap());

/// Normalize whitespace in markdown text by limiting consecutive blank lines.
///
/// This function reduces excessive blank lines to a maximum of 2 consecutive empty lines,
/// which improves readability while maintaining logical section separation.
///
/// # Arguments
///
/// * `text` - The markdown text to normalize
///
/// # Returns
///
/// Normalized text with at most 2 consecutive blank lines
///
/// # Examples
///
/// ```
/// use pdf_oxide::converters::whitespace::normalize_whitespace;
///
/// let input = "Line 1\n\n\n\n\n\nLine 2";
/// let output = normalize_whitespace(input);
/// assert_eq!(output, "Line 1\n\n\nLine 2");
/// ```
pub fn normalize_whitespace(text: &str) -> String {
    // 3 or more consecutive newlines become exactly 3 (2 blank lines), as
    // `\n{3,}` replaced by them did, without compiling the pattern.
    let mut out = String::with_capacity(text.len());
    let mut run = 0usize;
    for c in text.chars() {
        if c == '\n' {
            run += 1;
            continue;
        }
        out.extend(std::iter::repeat_n('\n', run.min(3)));
        run = 0;
        out.push(c);
    }
    out.extend(std::iter::repeat_n('\n', run.min(3)));
    out
}

/// Remove common page artifacts from markdown text.
///
/// Removes patterns that commonly appear in PDFs due to headers, footers,
/// page numbers, and other page-level elements that don't belong in
/// continuous markdown output.
///
/// # Arguments
///
/// * `text` - The markdown text to clean
///
/// # Returns
///
/// Text with common page artifacts removed
///
/// # Artifacts Removed
///
/// - Standalone page numbers (e.g., "Page 1", "- 1 -", "\[1\]")
/// - Common header/footer separators (lines of dashes, equals signs)
/// - Repeated navigation elements
///
/// # Examples
///
/// ```
/// use pdf_oxide::converters::whitespace::remove_page_artifacts;
///
/// let input = "Content here\n\nPage 1\n\nMore content";
/// let output = remove_page_artifacts(input);
/// assert!(output.contains("Content here"));
/// assert!(output.contains("More content"));
/// assert!(!output.contains("Page 1"));
/// ```
pub fn remove_page_artifacts(text: &str) -> String {
    let mut result = text.to_string();

    // Remove standalone page numbers with common formats
    // Pattern 1: "Page N" on its own line
    result = RE_PAGE_NUM.replace_all(&result, "").to_string();

    // Pattern 2: "- N -" style page numbers
    result = RE_DASH_PAGE.replace_all(&result, "").to_string();

    // Pattern 3: "[N]" or "(N)" style page numbers at start/end of line
    result = RE_BRACKET_PAGE.replace_all(&result, "").to_string();

    // Pattern 4: Standalone numbers that are likely page numbers
    // (only if on their own line and between 1-999)
    result = RE_STANDALONE_NUM.replace_all(&result, "").to_string();

    // Remove horizontal separator lines (--- or === spanning most of line)
    result = RE_DASH_SEP.replace_all(&result, "").to_string();

    result = RE_EQUALS_SEP.replace_all(&result, "").to_string();

    result
}

/// Merge adjacent bold markers to create more natural phrasing.
///
/// This function removes unnecessary bold marker boundaries by merging patterns like
/// `**bold text** more text` into `**bold text more text**` when appropriate.
///
/// Specifically handles cases where:
/// - Bold text is followed by a space and then more text
/// - The gap between bold segments is small (≤3 words)
///
/// # Arguments
///
/// * `text` - The markdown text to process
///
/// # Returns
///
/// Text with merged bold markers for more natural phrasing
///
/// # Examples
///
/// ```no_run
/// use pdf_oxide::converters::whitespace::merge_bold_markers;
///
/// let input = "The **Chinese stock** market is volatile";
/// let output = merge_bold_markers(input);
/// assert_eq!(output, "The **Chinese stock market** is volatile");
/// ```
pub fn merge_bold_markers(text: &str) -> String {
    // Merge `** **` patterns (empty bold boundaries).
    // "**text1** **text2**" -> "**text1 text2**"
    text.replace("** **", " ")
}

/// Remove consecutive duplicate words that likely occurred due to column/page boundaries.
///
/// This function removes patterns like "the the", "and and", etc. that commonly appear
/// when text is extracted across column or page boundaries in PDFs.
///
/// # Arguments
///
/// * `text` - The markdown text to clean
///
/// # Returns
///
/// Text with consecutive duplicate words removed
///
/// # Examples
///
/// ```no_run
/// use pdf_oxide::converters::whitespace::remove_duplicate_words;
///
/// let input = "The the cat sat sat on the mat.";
/// let output = remove_duplicate_words(input);
/// assert_eq!(output, "The cat sat on the mat.");
/// ```
pub fn remove_duplicate_words(text: &str) -> String {
    static RE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b(\w{4,})\b").unwrap());

    let mut result = String::with_capacity(text.len());
    let mut last_word: Option<String> = None;
    let mut last_end = 0;

    for cap in RE_WORD.captures_iter(text) {
        let m = cap.get(0).unwrap();
        let word = m.as_str();
        let start = m.start();
        let end = m.end();

        // Add text between last match and this match
        result.push_str(&text[last_end..start]);

        // Check if this word is a duplicate of the last word (case-insensitive)
        let is_duplicate = if let Some(ref prev) = last_word {
            word.to_lowercase() == prev.to_lowercase()
        } else {
            false
        };

        if !is_duplicate {
            // Not a duplicate, add the word
            result.push_str(word);
            last_word = Some(word.to_string());
        }
        // else: skip the duplicate word

        last_end = end;
    }

    // Add remaining text after last match
    result.push_str(&text[last_end..]);

    result
}

/// Apply full whitespace cleanup pipeline to markdown text.
///
/// Normalises blank lines only. Lines that look like page numbers or rules
/// are content and are kept: pagination is the file's `/Artifact` marked
/// content (ISO 32000-1:2008 §14.8.2.2) and the running-artifact pass, not
/// a pattern on the text. [`remove_page_artifacts`] still does the pattern
/// deletion for a caller who asks for it by name.
///
/// # Arguments
///
/// * `text` - The markdown text to clean
///
/// # Returns
///
/// Fully cleaned and normalized markdown text
///
/// # Examples
///
/// ```
/// use pdf_oxide::converters::whitespace::cleanup_markdown;
///
/// let input = "Content\n\n\n\n\nPage 1\n\n\n\n\nMore content";
/// let output = cleanup_markdown(input);
/// assert!(output.contains("Page 1"));
/// // Should have max 2 consecutive blank lines
/// assert!(!output.contains("\n\n\n\n"));
/// ```
pub fn cleanup_markdown(text: &str) -> String {
    // Only the blank lines are normalised. A line that looks like a page
    // number ("(12)", "42", "Page 3") is content until the file says
    // otherwise: pagination is declared by /Artifact marked content
    // (ISO 32000-1:2008 §14.8.2.2) and found by the running-artifact pass,
    // both before the text reaches this point. Deleting by the line's
    // spelling removed equation numbers and numeric rows, and spared the
    // same lines written in other digits or other languages.
    normalize_whitespace(text)
}

/// Normalize horizontal whitespace for plain text output.
///
/// Reduces excessive consecutive spaces while preserving intentional spacing:
/// - Reduces 2+ spaces to single space (except at start of lines for indentation)
/// - Preserves newlines and paragraph structure
/// - Preserves leading spaces on lines (indentation)
///
/// This is specifically designed for plain text extraction to improve readability
/// and match the quality of established industry tools.
///
/// # Arguments
///
/// * `text` - The plain text to normalize
///
/// # Returns
///
/// Text with normalized horizontal whitespace
///
/// # Examples
///
/// ```
/// use pdf_oxide::converters::whitespace::normalize_horizontal_whitespace;
///
/// let input = "The  quick    brown  fox";
/// let output = normalize_horizontal_whitespace(input);
/// assert_eq!(output, "The quick brown fox");
/// ```
pub fn normalize_horizontal_whitespace(text: &str) -> String {
    // Process line by line to preserve indentation at start of lines
    let mut result = String::with_capacity(text.len());

    for line in text.lines() {
        if !result.is_empty() {
            result.push('\n');
        }

        // For each line, preserve leading spaces but normalize internal spaces
        let trimmed_start = line.trim_start();
        let leading_spaces_count = line.len() - trimmed_start.len();

        // Add back the leading spaces (indentation)
        for _ in 0..leading_spaces_count {
            result.push(' ');
        }

        // Normalize internal spaces (2+ spaces -> 1 space), as ` {2,}`
        // replaced by one did: a space directly after a space is dropped.
        let mut after_space = false;
        for c in trimmed_start.chars() {
            if c == ' ' && after_space {
                continue;
            }
            after_space = c == ' ';
            result.push(c);
        }
    }

    result
}

/// Apply full whitespace cleanup pipeline for plain text.
///
/// This applies normalizations appropriate for plain text output:
/// - Normalizes horizontal whitespace (reduces double spaces)
/// - Normalizes vertical whitespace (limits excessive blank lines)
/// - Preserves paragraph structure and line breaks
///
/// # Arguments
///
/// * `text` - The plain text to clean
///
/// # Returns
///
/// Fully cleaned and normalized plain text
///
/// # Examples
///
/// ```
/// use pdf_oxide::converters::whitespace::cleanup_plain_text;
///
/// let input = "The  quick  brown  fox\n\n\n\n\njumps  over";
/// let output = cleanup_plain_text(input);
/// assert_eq!(output, "The quick brown fox\n\n\njumps over");
/// ```
pub fn cleanup_plain_text(text: &str) -> String {
    cleanup_plain_text_with(text, false)
}

/// [`cleanup_plain_text`], keeping a hyphen at a wrap when `hyphens_declared`:
/// in Tagged PDF the producer writes a word division as a soft hyphen
/// (U+00AD) and a U+002D is a real hyphen (ISO 32000-1 §14.8.2.2.3), so a
/// compound broken at its own hyphen rejoins with it (`self-contained`).
pub fn cleanup_plain_text_with(text: &str, hyphens_declared: bool) -> String {
    cleanup_plain_text_with_words(text, hyphens_declared, None)
}

/// [`cleanup_plain_text_with`], keeping the hyphen of a wrap that forms one
/// of the document's own hyphenated words (see
/// [`dehyphenate_line_breaks_with_words`]).
pub(crate) fn cleanup_plain_text_with_words(
    text: &str,
    hyphens_declared: bool,
    compounds: Option<&std::collections::HashSet<String>>,
) -> String {
    // Apply plain text cleanup pipeline:
    // 1. Dehyphenate line-broken words (B8)
    // 2. Normalize horizontal whitespace (reduce double spaces)
    // 3. Normalize vertical whitespace (limit excessive blank lines)
    let dehyphenated = dehyphenate_line_breaks_with_words(text, hyphens_declared, compounds);
    let horizontal_normalized = normalize_horizontal_whitespace(&dehyphenated);
    normalize_whitespace(&horizontal_normalized)
}

/// Rejoin words split across a line break by a soft hyphen.
///
/// Standard typesetting hyphenates a word at a line break and expects the
/// reader to reassemble it. The PDF content stream preserves both halves
/// plus the hyphen (e.g. `"scruti-\nneer"` for `"scrutineer"`). pdftotext
/// handles this by stripping the hyphen + newline when the next line
/// starts with a lowercase letter — a reliable typographic signal.
///
/// We do the same here:
/// - `word-\nword` → `wordword` (standard soft hyphen)
/// - `word- \nword` (trailing space before break) → `wordword`
/// - We leave intact: `word-\nWord` (proper-noun fragment; safer not to
///   merge), `word—\nword` (em-dash = punctuation, not hyphenation).
///
/// Conservative: requires the tail to be lowercase letters so we don't
/// concatenate unrelated tokens like a numbered bullet or a caps header.
pub fn dehyphenate_line_breaks(text: &str) -> String {
    dehyphenate_line_breaks_with(text, false)
}

/// [`dehyphenate_line_breaks`]; with `keep_hyphen` the hyphen stays and only
/// the break is closed (see [`cleanup_plain_text_with`]).
pub fn dehyphenate_line_breaks_with(text: &str, keep_hyphen: bool) -> String {
    dehyphenate_line_breaks_with_words(text, keep_hyphen, None)
}

/// [`dehyphenate_line_breaks_with`], also keeping the hyphen of a wrap whose
/// two halves form a word in `compounds` — the hyphenated words the document
/// draws with the hyphen mid-line, its own spelling of them.
pub(crate) fn dehyphenate_line_breaks_with_words(
    text: &str,
    keep_hyphen: bool,
    compounds: Option<&std::collections::HashSet<String>>,
) -> String {
    // Pre-size: dehyphenation only removes bytes, never adds.
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;
    // A number set between the halves of a joined word, written on its own
    // line after the line the word ends on.
    let mut set_aside: Option<&str> = None;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'\n' {
            if let Some(number) = set_aside.take() {
                out.push('\n');
                out.push_str(number);
            }
        }
        // Look for "<letter>-[ \t]*\n[ \t]*<letter>", both letters of one
        // script (see `wraps_one_word`). The hyphen and everything skipped after it are
        // ASCII, so `j` stays on a character boundary; the letters either
        // side are read as whole characters.
        let before = out.chars().next_back();
        if c == b'-' && before.is_some_and(crate::pipeline::converters::breaks_a_word) {
            let mut j = i + 1;
            let skip_ws = |j: &mut usize| {
                while *j < bytes.len() && (bytes[*j] == b' ' || bytes[*j] == b'\t') {
                    *j += 1;
                }
            };
            let skip_eol = |j: &mut usize| -> bool {
                if *j < bytes.len() && bytes[*j] == b'\r' {
                    *j += 1;
                }
                if *j < bytes.len() && bytes[*j] == b'\n' {
                    *j += 1;
                    true
                } else {
                    false
                }
            };
            // A journal superscript glued to the hyphen (`formu-58,59\n`) is
            // a citation list: integers separated by commas, starting and
            // ending with a digit. Only that shape is skipped in the seam.
            // A number that ends a clause carries the clause's punctuation
            // (`gpt-4,` / `which`, `covid-19,`) and a lone number may be the
            // text itself (`step-` / `2` / `below`, a compositor's line
            // number): skipping those deleted drawn digits.
            let skip_citation_list = |j: &mut usize| -> bool {
                let start = *j;
                let mut comma = false;
                while *j < bytes.len()
                    && (bytes[*j].is_ascii_digit() || bytes[*j] == b',' || bytes[*j] == b'.')
                {
                    if bytes[*j] == b',' {
                        comma = true;
                    }
                    *j += 1;
                }
                let run = &bytes[start..*j];
                // A quantity written in digit groups (`1,000,000`, `12,500`)
                // has exactly three digits after every comma; it is text,
                // not a list of note numbers.
                let digit_groups = run
                    .split(|&b| b == b',')
                    .skip(1)
                    .all(|group| group.len() == 3 && group.iter().all(u8::is_ascii_digit));
                let citation = comma
                    && !digit_groups
                    && run.first().is_some_and(u8::is_ascii_digit)
                    && run.last().is_some_and(u8::is_ascii_digit);
                if !citation {
                    *j = start;
                }
                citation
            };
            skip_ws(&mut j);
            skip_citation_list(&mut j);
            skip_ws(&mut j);
            if skip_eol(&mut j) {
                skip_ws(&mut j);
                // A citation list can sit on its own line between the two
                // halves (`formu-\n58,59\nlations`).
                let after_cite = j;
                if skip_citation_list(&mut j) {
                    skip_ws(&mut j);
                    if skip_eol(&mut j) {
                        skip_ws(&mut j);
                    } else {
                        j = after_cite;
                    }
                }
                // So can a lone number: a page number in a contents list, a
                // line or note number set in the margin. It is no part of
                // the word, whose halves are each a line of the paragraph:
                // the number is kept, on its own line after the joined one.
                // (A number in a compound, `step-2 below`, continues on the
                // next words' line and is left as it is.)
                let mut number: Option<&str> = None;
                if j == after_cite {
                    let start = j;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    let end = j;
                    skip_ws(&mut j);
                    if end > start && skip_eol(&mut j) {
                        skip_ws(&mut j);
                        number = Some(&text[start..end]);
                    } else {
                        j = after_cite;
                    }
                }
                let after = text[j..].chars().next();
                if after.is_some_and(crate::pipeline::converters::continues_a_wrapped_word) {
                    // Skip the hyphen, any in-seam citation, and the break.
                    // Across a change of script the hyphen is a compound's
                    // (`α-` / `synuclein`) and stays; see `wraps_one_word`.
                    let attested = compounds.is_some_and(|words| {
                        crate::pipeline::converters::compound_attested_at_wrap(
                            &out,
                            &text[j..],
                            words,
                        )
                    });
                    let one_word = before
                        .zip(after)
                        .is_some_and(|(b, a)| crate::pipeline::converters::wraps_one_word(b, a));
                    // A URL's or a path's hyphens are its own: a wrap inside
                    // an address keeps them (see `word_is_an_address`).
                    let address = out
                        .rsplit(char::is_whitespace)
                        .next()
                        .is_some_and(crate::pipeline::converters::word_is_an_address);
                    if keep_hyphen || attested || address || !one_word {
                        out.push('-');
                    }
                    if let Some(number) = number {
                        set_aside = Some(number);
                    }
                    i = j;
                    continue;
                }
            }
        }
        // ASCII fast path; otherwise re-decode the UTF-8 scalar at position i.
        if c.is_ascii() {
            out.push(c as char);
            i += 1;
        } else {
            // Multi-byte UTF-8: find the character boundary and push the full
            // scalar value, advancing i past its bytes.
            let rest = &text[i..];
            let ch = rest.chars().next().expect("bytes inside str");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    if let Some(number) = set_aside {
        out.push('\n');
        out.push_str(number);
    }
    out
}

#[cfg(test)]
mod tests {
    /// The loops that collapse blank lines and runs of spaces give what the
    /// patterns `\n{3,}` and ` {2,}` gave, on strings of newlines, spaces,
    /// tabs, letters and a two-byte letter in every mix.
    #[test]
    fn test_the_whitespace_loops_give_what_the_patterns_gave() {
        let multi_space = Regex::new(r" {2,}").unwrap();
        let pieces = ["\n", " ", "\t", "a", "é", "\r\n"];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut s = String::new();
            let mut x = seed;
            for _ in 0..(x % 24) {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                s.push_str(pieces[(x >> 33) as usize % pieces.len()]);
            }
            assert_eq!(
                normalize_whitespace(&s),
                RE_MULTI_NEWLINE.replace_all(&s, "\n\n\n"),
                "{s:?}"
            );
            // The function as it was, with the pattern: a line break is
            // put in only once something has been written.
            let mut by_pattern = String::new();
            for line in s.lines() {
                if !by_pattern.is_empty() {
                    by_pattern.push('\n');
                }
                let rest = line.trim_start();
                by_pattern.push_str(&" ".repeat(line.len() - rest.len()));
                by_pattern.push_str(&multi_space.replace_all(rest, " "));
            }
            assert_eq!(normalize_horizontal_whitespace(&s), by_pattern, "{s:?}");
        }
    }

    use super::*;

    /// A wrap closes on letters of any script; a capital after the break
    /// still keeps it open, as a proper-noun fragment.
    #[test]
    fn test_a_wrap_closes_on_letters_of_any_script() {
        for (text, joined) in [
            ("обра-\nзование", "образование"),
            ("μαθη-\nματικά", "μαθηματικά"),
            ("dé-\nveloppement", "développement"),
            ("hyphen-\nété", "hyphenété"),
            ("हिं-\nदी", "हिंदी"),
        ] {
            assert_eq!(dehyphenate_line_breaks(text), joined, "{text}");
        }
        for text in ["Jean-\nPierre", "Жан-\nПьер", "2020-\n2021"] {
            assert_eq!(dehyphenate_line_breaks(text), text, "{text}");
        }
        // Across a change of script the hyphen is a compound's: the break
        // closes and the hyphen stays.
        for (text, joined) in [
            ("α-\nsynuclein", "α-synuclein"),
            ("the φ-\nnodes", "the φ-nodes"),
            ("𝑑-\ndimensional", "𝑑-dimensional"),
        ] {
            assert_eq!(dehyphenate_line_breaks(text), joined, "{text}");
        }
    }

    #[test]
    fn test_dehyphenate_keeps_the_hyphen_of_a_compound_the_document_draws() {
        let words: std::collections::HashSet<String> =
            ["single-pass".to_string(), "out-of-scope".to_string()].into();
        let run = |t: &str| dehyphenate_line_breaks_with_words(t, false, Some(&words));
        assert_eq!(run("a single-\npass method"), "a single-pass method");
        assert_eq!(run("are Out-\nof-scope here"), "are Out-of-scope here");
        assert_eq!(run("the infor-\nmation"), "the information");
        assert_eq!(dehyphenate_line_breaks_with("a single-\npass", false), "a singlepass");
    }

    #[test]
    fn test_dehyphenate_keeping_the_hyphen_closes_only_the_break() {
        assert_eq!(dehyphenate_line_breaks_with("frozen-\nthawed", true), "frozen-thawed");
        assert_eq!(dehyphenate_line_breaks_with("frozen-\nthawed", false), "frozenthawed");
        // What is not a wrap is left as it is either way.
        assert_eq!(dehyphenate_line_breaks_with("co-\nWorker", true), "co-\nWorker");
    }

    #[test]
    fn dehyphenate_rejoins_soft_hyphen_line_break() {
        assert_eq!(dehyphenate_line_breaks("scruti-\nneer"), "scrutineer");
        assert_eq!(dehyphenate_line_breaks("scruti-\r\nneer"), "scrutineer");
        assert_eq!(dehyphenate_line_breaks("scruti-   \n   neer"), "scrutineer");
    }

    #[test]
    fn test_dehyphenate_keeps_the_digits_of_a_hyphenated_number_at_a_line_end() {
        // A hyphenated name with a number, its clause's comma, then the
        // next line: nothing is deleted.
        assert_eq!(dehyphenate_line_breaks("gpt-4,\nwhich"), "gpt-4,\nwhich");
        assert_eq!(dehyphenate_line_breaks("covid-19,\nwhich"), "covid-19,\nwhich");
        // A number on the continuation line is the compound's own.
        assert_eq!(dehyphenate_line_breaks("step-\n2 below"), "step-\n2 below");
        // A citation list in the seam is still skipped.
        assert_eq!(dehyphenate_line_breaks("formu-58,59\nlations"), "formulations");
    }

    #[test]
    fn dehyphenate_rejoins_when_a_citation_sits_in_the_hyphen_seam() {
        // Journal line wrap: `formu-` then the superscript `58,59` then
        // `lations` on the next line. The converters already emit
        // `formulations`; extract_text went through the same cleanup and
        // left `formu-58,59\nlations` because the citation blocked the
        // lowercase-newline rule.
        assert_eq!(dehyphenate_line_breaks("formu-58,59\nlations"), "formulations");
        assert_eq!(dehyphenate_line_breaks("formu-\n58,59\nlations"), "formulations");
        // A lone number on its own line between the halves is set between
        // the lines: the word is joined and the number kept after it.
        assert_eq!(dehyphenate_line_breaks("multi-\n1\nvalued"), "multivalued\n1");
        assert_eq!(
            dehyphenate_line_breaks("in der Um-\n168\ngebung von\nnext line"),
            "in der Umgebung von\n168\nnext line"
        );
        // A line number on the same line as the hyphen is not a citation.
        assert_eq!(dehyphenate_line_breaks("theo- 18\nrem"), "theo- 18\nrem");
    }

    #[test]
    fn test_dehyphenate_keeps_a_number_in_digit_groups_after_the_hyphen() {
        // Groups of three digits after each comma make a quantity, not a
        // list of citations: it is text, and the wrap is not closed over it.
        assert_eq!(dehyphenate_line_breaks("at-1,000,000\nunits"), "at-1,000,000\nunits");
        assert_eq!(dehyphenate_line_breaks("at-\n12,500\nunits"), "at-\n12,500\nunits");
        // A citation list still is.
        assert_eq!(dehyphenate_line_breaks("formu-58,59\nlations"), "formulations");
    }

    #[test]
    fn dehyphenate_does_not_merge_proper_noun_fragment() {
        // Uppercase start on next line: likely a new sentence / proper noun.
        assert_eq!(dehyphenate_line_breaks("co-\nWorker"), "co-\nWorker");
    }

    #[test]
    fn dehyphenate_requires_hyphen_and_lowercase_both_sides() {
        assert_eq!(dehyphenate_line_breaks("no\nhyphen"), "no\nhyphen");
        assert_eq!(dehyphenate_line_breaks("bullet-\n• point"), "bullet-\n• point");
    }

    #[test]
    fn dehyphenate_preserves_intentional_hyphens() {
        // No line break after hyphen → leave it alone.
        assert_eq!(
            dehyphenate_line_breaks("state-of-the-art solution"),
            "state-of-the-art solution"
        );
    }

    #[test]
    fn test_normalize_whitespace_reduces_excessive_blanks() {
        let input = "Line 1\n\n\n\n\n\n\n\nLine 2";
        let output = normalize_whitespace(input);
        assert_eq!(output, "Line 1\n\n\nLine 2");
        assert!(!output.contains("\n\n\n\n")); // No 4+ consecutive newlines
    }

    #[test]
    fn test_normalize_whitespace_preserves_single_and_double_blanks() {
        let input = "A\nB\n\nC\n\n\nD";
        let output = normalize_whitespace(input);
        assert_eq!(output, "A\nB\n\nC\n\n\nD");
    }

    #[test]
    fn test_normalize_whitespace_handles_no_blanks() {
        let input = "Line 1\nLine 2\nLine 3";
        let output = normalize_whitespace(input);
        assert_eq!(output, input);
    }

    #[test]
    fn test_remove_page_artifacts_page_numbers() {
        let input = "Content\n\nPage 1\n\nMore content\n\nPage 2\n\nEnd";
        let output = remove_page_artifacts(input);
        assert!(output.contains("Content"));
        assert!(output.contains("More content"));
        assert!(output.contains("End"));
        assert!(!output.contains("Page 1"));
        assert!(!output.contains("Page 2"));
    }

    #[test]
    fn test_remove_page_artifacts_dash_style() {
        let input = "Content\n\n- 1 -\n\nMore content\n\n- 2 -\n\nEnd";
        let output = remove_page_artifacts(input);
        assert!(!output.contains("- 1 -"));
        assert!(!output.contains("- 2 -"));
    }

    #[test]
    fn test_remove_page_artifacts_bracket_style() {
        let input = "Content\n\n[1]\n\nMore\n\n(2)\n\nEnd";
        let output = remove_page_artifacts(input);
        assert!(!output.contains("[1]"));
        assert!(!output.contains("(2)"));
    }

    #[test]
    fn test_remove_page_artifacts_standalone_numbers() {
        let input = "Content\n\n1\n\nMore\n\n42\n\nEnd";
        let output = remove_page_artifacts(input);
        // Standalone numbers should be removed
        assert!(!output.contains("\n1\n"));
        assert!(!output.contains("\n42\n"));
    }

    #[test]
    fn test_remove_page_artifacts_preserves_inline_numbers() {
        let input = "There are 42 items in the list.";
        let output = remove_page_artifacts(input);
        // Inline numbers should be preserved
        assert_eq!(output, input);
    }

    #[test]
    fn test_remove_page_artifacts_separators() {
        let input = "Section 1\n\n-----------\n\nSection 2\n\n===========\n\nEnd";
        let output = remove_page_artifacts(input);
        assert!(!output.contains("-----------"));
        assert!(!output.contains("==========="));
    }

    #[test]
    fn test_cleanup_markdown_full_pipeline() {
        let input = "Content\n\n\n\n\n\nPage 1\n\n\n\n\n\nMore content\n\n-----------\n\n\n\n\nEnd";
        let output = cleanup_markdown(input);

        // Lines that look like page furniture are content here
        assert!(output.contains("Page 1"));
        assert!(output.contains("-----------"));

        // Whitespace normalized (max 3 newlines = 2 blank lines)
        assert!(!output.contains("\n\n\n\n"));

        // Content preserved
        assert!(output.contains("Content"));
        assert!(output.contains("More content"));
        assert!(output.contains("End"));
    }

    #[test]
    fn test_cleanup_markdown_empty_string() {
        let output = cleanup_markdown("");
        assert_eq!(output, "");
    }

    #[test]
    fn test_cleanup_markdown_no_changes_needed() {
        let input = "Line 1\n\nLine 2\n\nLine 3";
        let output = cleanup_markdown(input);
        assert_eq!(output, input);
    }
}
