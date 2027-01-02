//! Content stream parser.
//!
//! This module parses PDF content streams into a sequence of operators.
//! Content streams are fundamentally different from the main PDF structure:
//! they use a postfix notation where operands come before operators.
//!
//! Example content stream:
//! ```text
//! BT
//!   /F1 12 Tf
//!   100 700 Td
//!   (Hello, World!) Tj
//! ET
//! ```

use crate::content::operators::{Operator, TextElement};
use crate::error::Result;
use crate::extractors::warnings::note_content_left_unread;
use crate::limits::name_in_state;
use crate::object::Object;
use crate::parser::parse_object;
use nom::bytes::complete::take_while1;
use nom::character::complete::multispace0;
use nom::IResult;
use nom::Parser;
use smallvec::SmallVec;
use std::collections::HashMap;

/// Default maximum number of operators to parse from a single content
/// stream. Prevents pathological inputs (e.g., Isartor 6.1.12) from
/// consuming unbounded time and memory.
///
/// Callers can override via [`set_max_ops_per_stream`] to raise the
/// cap (or set `usize::MAX` for effectively unbounded — use with
/// caution on adversarial PDFs).
const MAX_OPERATORS: usize = 1_000_000;

/// Global cap override for content-stream operator count. `0`
/// means "use [`MAX_OPERATORS`] default"; any other value is the
/// effective cap. Atomic so it's safe to set from one thread while
/// extraction runs on another (e.g. parallel-page extraction).
static MAX_OPERATORS_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Set the global content-stream operator cap. `None` keeps the
/// default of `MAX_OPERATORS` (1,000,000). `Some(n)` overrides to `n`
/// — pass `Some(usize::MAX)` for effectively unbounded.
///
/// Returns the previous override (or `None` if the default was active).
/// The override is process-global; setting it on one thread affects all
/// concurrent extractions.
///
/// **Use case**: large technical PDFs (textbooks, ISO standards) that
/// have legitimate content streams exceeding 1,000,000 operators. The
/// default cap exists to bound the cost of adversarial inputs; raise
/// it when you know the inputs are trusted.
pub fn set_max_ops_per_stream(limit: Option<usize>) -> Option<usize> {
    let new = limit.unwrap_or(0);
    let prev = MAX_OPERATORS_OVERRIDE.swap(new, std::sync::atomic::Ordering::SeqCst);
    if prev == 0 {
        None
    } else {
        Some(prev)
    }
}

/// Current effective operator cap. Reads the override if set; otherwise
/// returns [`MAX_OPERATORS`]. Internal hot-path helper.
#[inline]
pub(crate) fn effective_max_operators() -> usize {
    let override_val = MAX_OPERATORS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if override_val == 0 {
        MAX_OPERATORS
    } else {
        override_val
    }
}

/// Whether a failed operator parse consumed its operands to the end of the
/// data.
///
/// `parse_operator_with_operands` reports `Eof` when the operands run out of
/// input before an operator arrives. Nothing follows, so the one-byte-skip
/// recovery can only re-read the same tail from one byte further on: with an
/// unterminated string in a corrupt tail — one string to the end of the data,
/// by the lexer's rule — every `(` in the tail was rescanned to the end in
/// turn, quadratic in its length, 55 s on one 425 KB file. The
/// callers stop at the end of the data instead.
fn operands_ran_to_end(e: &nom::Err<nom::error::Error<&[u8]>>) -> bool {
    let ran_out = match e {
        nom::Err::Error(err) | nom::Err::Failure(err) => {
            err.code == nom::error::ErrorKind::Eof && err.input.is_empty()
        },
        nom::Err::Incomplete(_) => false,
    };
    if ran_out {
        note_content_left_unread();
    }
    ran_out
}

/// Skip the run of bytes at the start of `input` that no operand or operator
/// can start with, after an operator parse failed there: control bytes other
/// than white space, bytes outside ASCII, and the closing delimiters
/// `) ] } { >` (ISO 32000-1:2008 §7.2.2 gives them no role at the start of an
/// object). Retrying the parse at each of those bytes fails every time, at
/// the cost of a full operator parse; the answer is the same as skipping the
/// whole run at once.
///
/// A run of `<` is skipped up to its last two, the only ones that can begin a
/// valid dictionary (`<<`) or hex string. This is not the same as retrying at
/// each: the dictionary parser tolerates garbage, so an earlier `<<` of the
/// run could swallow the operators after it as one junk dictionary, and each
/// retry that fails costs a descent to the nesting limit.
///
/// A run of `[` is skipped up to the nesting limit's reach, which is the same
/// as retrying at each.
fn skip_unreadable_bytes(input: &[u8]) -> &[u8] {
    let run = input
        .iter()
        .take_while(|&&b| {
            (b < 0x20 && !matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D))
                || b >= 0x7F
                || matches!(b, b')' | b']' | b'}' | b'{' | b'>')
        })
        .count();
    if run > 0 {
        return &input[run..];
    }
    let opens = input.iter().take_while(|&&b| b == b'<').count();
    if opens > 0 {
        return &input[opens.saturating_sub(2).max(1).min(input.len())..];
    }
    // A `[` followed by more than the nesting limit of `[` fails on that limit
    // before it has read anything else, so those positions can be skipped
    // together; the last few can still close, and are retried.
    let arrays = input.iter().take_while(|&&b| b == b'[').count();
    let reach = crate::parser::MAX_OBJECT_DEPTH + 2;
    &input[arrays.saturating_sub(reach).max(1).min(input.len())..]
}

/// Where reading resumes after an operator parse failed at the start of
/// `input`.
///
/// When the failure is the object nesting limit, the parse has read up to the
/// opener that exceeded it; reading resumes there, as a single-pass reader
/// does, instead of one byte after the start. Retrying one byte on descends
/// the same nested openers again from each of them, and a few kilobytes of
/// `[ [ [ …` took half a minute. Otherwise the run of bytes that cannot start
/// anything is skipped (see [`skip_unreadable_bytes`]).
fn resume_after_failed_parse<'a>(
    input: &'a [u8],
    failure: &nom::Err<nom::error::Error<&'a [u8]>>,
) -> &'a [u8] {
    note_content_left_unread();
    if let nom::Err::Error(err) = failure {
        if err.code == OPERANDS_WITHOUT_OPERATOR && err.input.len() < input.len() {
            // The operands before the unreadable one were read once; reading
            // resumes at it, dropping them (an operand with no operator).
            return skip_unreadable_bytes(err.input);
        }
    }
    let skipped = skip_unreadable_bytes(input);
    if let nom::Err::Failure(err) = failure {
        if err.code == nom::error::ErrorKind::TooLarge
            && err.input.len() < input.len()
            && err.input.len() < skipped.len()
        {
            return err.input;
        }
    }
    skipped
}

/// Emit the operator-cap-exceeded warning at the actual *effective* cap
/// (which may have been overridden via `set_max_ops_per_stream`). PDF
/// Spec Annex C documents implementation limits; the cap exists to
/// bound parser cost on adversarial inputs.
#[inline]
fn push_operator_cap_warning() {
    let cap = effective_max_operators();
    let msg = format!("Content stream exceeded {cap} operators, truncating");
    log::warn!("{msg}");
    note_content_left_unread();
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::OperatorCapExceeded,
        page: None,
        message: msg,
        spec_section: Some("Annex C"),
    });
}

/// Report a text object with no `ET`. §9.4 ends a text object with `ET` and
/// allows no path construction inside one, so the content after such a `BT`
/// is malformed. The parsers that skip text objects whole read on past the
/// `BT` instead, as the full parser and the renderer do, rather than drop
/// every operator after it.
fn report_unended_text_object() {
    let msg = "Content stream has a text object (BT) with no ET; the operators after it \
               are read as they stand"
        .to_string();
    log::warn!("{msg}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::SpecViolation,
        page: None,
        message: msg,
        spec_section: Some("9.4"),
    });
}

/// Where [`parse_content_stream`] stops on `data` because of the operator
/// cap: the offset just past the cap-th operator, or `None` when the stream
/// holds no more operators than the cap.
///
/// The text parsers read only the operators that can carry text, so their
/// own counts never reach the cap on a stream the renderer truncates, and
/// extraction returned text drawn after the point where the page stopped
/// painting. Cutting the stream here first makes the two layers end at the
/// same operator. Tokens are counted the way [`parse_operator_with_operands`]
/// reads them: a keyword outside an array or dictionary is an operator, and
/// an inline image `BI … ID … EI` is one.
fn operator_cap_cut(data: &[u8]) -> Option<usize> {
    let cap = effective_max_operators();
    if !may_pass_operator_bound(data.len()) {
        return None;
    }
    // A page's stream is walked for its text, its paths and its images, and
    // each walk asks this of the same bytes: the answer is kept for the last
    // few streams, known by their length and a seeded hash of their bytes,
    // which reads them a word at a time rather than token by token.
    const KEPT: usize = 4;
    type Kept = [Option<(usize, u64, usize, Option<usize>)>; KEPT];
    thread_local! {
        static CUTS: std::cell::RefCell<(Kept, usize)> =
            const { std::cell::RefCell::new(([None; KEPT], 0)) };
    }
    let digest = {
        use std::hash::{BuildHasher, Hasher};
        let mut h = crate::fonts::int_hash::IntHashBuilder::default().build_hasher();
        h.write(data);
        h.finish()
    };
    let known = CUTS.with(|c| {
        c.borrow()
            .0
            .iter()
            .flatten()
            .find(|&&(len, hash, at_cap, _)| len == data.len() && hash == digest && at_cap == cap)
            .map(|&(_, _, _, cut)| cut)
    });
    if let Some(cut) = known {
        return cut;
    }
    let cut = operator_cap_cut_scan(data, cap);
    CUTS.with(|c| {
        let mut c = c.borrow_mut();
        let next = c.1;
        c.0[next] = Some((data.len(), digest, cap, cut));
        c.1 = (next + 1) % KEPT;
    });
    cut
}

#[cfg(test)]
thread_local! {
    /// How many times this thread scanned a stream for the operator cap.
    static CAP_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The scan behind [`operator_cap_cut`], for a stream long enough to reach
/// `cap`.
fn operator_cap_cut_scan(data: &[u8], cap: usize) -> Option<usize> {
    #[cfg(test)]
    CAP_SCANS.with(|n| n.set(n.get() + 1));
    fn is_delim(b: u8) -> bool {
        b.is_ascii_whitespace()
            || matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
    }
    let len = data.len();
    let mut count = 0usize;
    // Nesting of `[`/`<<`: a keyword inside is an operand (`true`, `null`).
    let mut nesting = 0usize;
    let mut i = 0;
    while i < len {
        let b = data[i];
        match b {
            b'%' => {
                while i < len && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            },
            b'(' => {
                let mut depth = 0usize;
                while i < len {
                    match data[i] {
                        b'\\' => i += 1,
                        b'(' => depth += 1,
                        b')' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        },
                        _ => {},
                    }
                    i += 1;
                }
                i += 1;
            },
            b'<' if data.get(i + 1) == Some(&b'<') => {
                nesting += 1;
                i += 2;
            },
            b'>' if data.get(i + 1) == Some(&b'>') => {
                nesting = nesting.saturating_sub(1);
                i += 2;
            },
            b'<' => {
                i += memchr::memchr(b'>', &data[i..]).map_or(len - i, |n| n + 1);
            },
            b'[' => {
                nesting += 1;
                i += 1;
            },
            b']' => {
                nesting = nesting.saturating_sub(1);
                i += 1;
            },
            b'/' => {
                i += 1;
                while i < len && !is_delim(data[i]) {
                    i += 1;
                }
            },
            _ if b.is_ascii_whitespace() || is_delim(b) => i += 1,
            _ if b.is_ascii_alphabetic() || matches!(b, b'\'' | b'"' | b'*') => {
                let start = i;
                while i < len && !is_delim(data[i]) {
                    i += 1;
                }
                if nesting > 0 {
                    continue;
                }
                if &data[start..i] == b"BI" {
                    // The image data runs to the first `EI` standing alone.
                    let mut j = i;
                    i = len;
                    while j + 1 < len {
                        if data[j] == b'E'
                            && data[j + 1] == b'I'
                            && data[j - 1].is_ascii_whitespace()
                            && (j + 2 >= len || is_delim(data[j + 2]))
                        {
                            i = j + 2;
                            break;
                        }
                        j += 1;
                    }
                }
                count += 1;
                if count == cap {
                    let rest = skip_ws_and_comments(&data[i.min(len)..]);
                    return (!rest.is_empty()).then_some(i);
                }
            },
            _ => {
                while i < len && !is_delim(data[i]) {
                    i += 1;
                }
            },
        }
    }
    None
}

/// Parse a content stream into a sequence of operators.
///
/// Content streams use postfix notation where operands precede the operator.
/// For example: `100 200 Td` means "move text position to (100, 200)".
///
/// Includes a safety limit: stops after `MAX_OPERATORS` operators. A byte that
/// is no operand and no operator is skipped, and reading resumes at the next
/// operator, however long the run of such bytes.
/// Advance past whitespace **and `%` comments**, per ISO 32000-1:2008 §7.2.3
/// *Comments* (`docs/spec/pdf.md:1413`):
///
/// > Any occurrence of the PERCENT SIGN (25h) outside a string or stream
/// > introduces a *comment*. The comment consists of all characters after the
/// > PERCENT SIGN and up to but not including the end of the line … A
/// > conforming reader shall ignore comments, and treat them as single
/// > white-space characters.
///
/// "Treat them as single white-space characters" is why this skips whitespace
/// and comments together and loops: a comment is a token *separator*, so
/// whitespace either side of it collapses with it.
///
/// The content parsers skipped whitespace only. On a `%` the operator parse
/// failed, the loop's error recovery dropped **one byte**, and the rest of the
/// comment was then parsed as operators. A commented-out operator therefore
/// ran: `pdfium_tests/fx/shading/2_shading_type5_h.pdf` ends its content
/// stream with
///
/// ```text
/// /SH5 sh
///
/// %/Pattern cs
/// %0 0 700 600 re
/// %f
/// ```
///
/// and we painted a 700x600 black rectangle over a correctly rendered mesh —
/// the page came out solid black where all four reference engines paint a
/// gradient. The mesh itself was never at fault; sampling the pixmap inside
/// the shading code showed the right colours, and sampling it again after the
/// operator loop showed black.
///
/// Safe to call only **between** operators, which is where all three callers
/// use it: a `%` inside a string is an ordinary character, and
/// `parse_operator_with_operands` consumes strings whole, so no `%` this
/// function sees can be inside one.
///
/// A comment may be followed by more whitespace and another comment, so the
/// two skips alternate until neither advances.
fn skip_ws_and_comments(mut input: &[u8]) -> &[u8] {
    loop {
        let before = input.len();
        // By the file format's own list, which holds the null byte that
        // `u8::is_ascii_whitespace` leaves out. Left to the object parser, a
        // null ran it over the whole run of white space to fail there, and
        // recovery then did the same from the next byte.
        while matches!(input.first(), Some(&b) if is_whitespace(b)) {
            input = &input[1..];
        }
        if input.first() == Some(&b'%') {
            let mut i = 1;
            while i < input.len() && input[i] != b'\n' && input[i] != b'\r' {
                i += 1;
            }
            input = &input[i..];
        }
        if input.len() == before {
            return input;
        }
    }
}

thread_local! {
    /// Component counts of the named colour-space resources in force for the
    /// current parse, keyed by resource name (`CS1` → 1). Set for the duration
    /// of [`parse_content_stream_with_inline_image_colour_spaces`] and read by
    /// the inline-image sizing in `inline_image_sample_bytes`; empty otherwise,
    /// so the plain entry points behave as before.
    static INLINE_IMAGE_COLOUR_SPACES: std::cell::RefCell<HashMap<String, u64>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Parse a content stream with the page's named colour spaces in scope for
/// inline-image sizing.
///
/// §8.9.7 pins an unfiltered inline image's data to its declared sample count,
/// `ceil(W × BPC × components / 8) × H`, and that count needs the colour
/// space's component number. For `/CS /G` or `/RGB` the parser knows it; for
/// `/CS /CS1`, a name in the page's `/Resources /ColorSpace`, only the caller
/// does. `components` maps each such name to its component count; a name it
/// does not carry leaves that image on the run-consuming path exactly as
/// [`parse_content_stream`] does. Nested parses (a form XObject's stream)
/// install their own scope and restore this one when they return.
pub fn parse_content_stream_with_inline_image_colour_spaces(
    data: &[u8],
    components: &HashMap<String, u64>,
) -> Result<Vec<Operator>> {
    with_inline_image_colour_spaces(components, || parse_content_stream(data))
}

/// Run `parse` — any of this module's entry points — with `components` as the
/// named colour spaces in scope for inline-image sizing; see
/// [`parse_content_stream_with_inline_image_colour_spaces`]. The previous
/// scope is restored when `parse` returns, so a nested form's parse cannot
/// leak its names into the page's.
pub fn with_inline_image_colour_spaces<T>(
    components: &HashMap<String, u64>,
    parse: impl FnOnce() -> T,
) -> T {
    struct Restore(HashMap<String, u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = std::mem::take(&mut self.0);
            INLINE_IMAGE_COLOUR_SPACES.with(|c| *c.borrow_mut() = previous);
        }
    }
    let previous = INLINE_IMAGE_COLOUR_SPACES
        .with(|c| std::mem::replace(&mut *c.borrow_mut(), components.clone()));
    let _restore = Restore(previous);
    parse()
}

/// Parse a content stream into its operators (ISO 32000-1:2008 §7.8.2).
pub fn parse_content_stream(data: &[u8]) -> Result<Vec<Operator>> {
    parse_content_stream_noting_recovery(data).map(|(operators, _)| operators)
}

/// [`parse_content_stream`], and whether it read `data` with no recovery:
/// `false` when some bytes failed to parse and were stepped over, or an
/// operator's operands ran to the end of the stream. The text parser
/// recovers from such bytes on paths of its own, so only a stream read
/// cleanly is known to give both parsers the same operators.
pub(crate) fn parse_content_stream_noting_recovery(data: &[u8]) -> Result<(Vec<Operator>, bool)> {
    crate::work::add(crate::work::Work::ContentStreamParses, 1);
    let estimated_capacity = data.len() / 20;
    let mut operators = Vec::with_capacity(estimated_capacity.min(100_000));
    let clean = each_operator(data, |op| {
        operators.push(op);
        Ok(())
    })?;
    Ok((operators, clean))
}

/// Hand each operator of `data` to `sink` as it is parsed, by the rules of
/// [`parse_content_stream`] (the same loop: its recovery, its operator bound
/// and the bound's warning), and say whether the stream was read with no
/// recovery. An error from `sink` stops the walk.
pub(crate) fn each_operator(
    data: &[u8],
    mut sink: impl FnMut(Operator) -> Result<()>,
) -> Result<bool> {
    let mut clean = true;
    let mut count = 0usize;
    let mut input = data;

    // Parse until we consume all input
    while !input.is_empty() {
        // Skip whitespace and comments (§7.2.3). Skipping only whitespace is
        // what let a commented-out operator run; see `skip_ws_and_comments`.
        input = skip_ws_and_comments(input);

        // Check if we're done
        if input.is_empty() {
            break;
        }

        // Parse one operator with its operands
        match parse_operator_with_operands(input) {
            Ok((rest, op)) => {
                sink(op)?;
                count += 1;
                input = rest;

                if count >= effective_max_operators() {
                    push_operator_cap_warning();
                    break;
                }
            },
            Err(e) => {
                clean = false;
                if operands_ran_to_end(&e) {
                    break;
                }
                // If we can't parse, skip the problematic bytes and continue
                // This makes us more resilient to malformed streams
                if input.len() > 1 {
                    input = resume_after_failed_parse(input, &e);
                } else {
                    break;
                }
            },
        }
    }

    Ok(clean)
}

/// Whether a content stream of `len` bytes may hold more operators than the
/// bound [`parse_content_stream`] stops at: each operator takes a byte at
/// least, so a shorter stream cannot reach it, and its operators can be run
/// as they are parsed without moving the bound's warning.
pub(crate) fn may_reach_operator_bound(len: usize) -> bool {
    len >= effective_max_operators()
}

/// The operators of `data` whose names `wanted` accepts, in order, each as
/// [`parse_content_stream`] reads it, the operators between them read only
/// as far as the lexical rules of §7.2 need to find where each ends.
///
/// A reader that acts on a few operators — `q`, `Q`, `cm` and `Do`, say —
/// need not build every path and
/// colour operator of the stream to find them. The tokens between are
/// skipped (strings, arrays and dictionaries whole), and each wanted
/// operator is parsed from the start of its operands by the parser
/// [`parse_content_stream`] uses, with that parser's recovery, so it comes
/// out as that parser gives it. An inline image (`BI … ID … EI`, §8.9.7) is
/// always read by the image parser's rules ([`inline_image_extent`]), which
/// alone know where its data ends, and is handed over whether or not
/// `wanted` accepts `BI`: with the dictionary entries that decide where it
/// ends (its size, depth, colour space, mask flag and filters) and no
/// samples, which no caller of this walk reads. The stream is cut
/// for the operator bound where the text parsers cut it
/// ([`operator_cap_cut`]), whose count can differ from
/// [`parse_content_stream`]'s on malformed tokens; the two agree on any
/// stream within the bound.
///
/// `handler` may also be given an operator `wanted` does not accept, when a
/// malformed run of operands reads differently under the full parser, so it
/// matches on the operators it acts on.
///
/// Returns how the stream ends, for a caller that adds to it.
pub(crate) fn for_each_wanted_operator(
    data: &[u8],
    wanted: impl Fn(&[u8]) -> bool,
    mut handler: impl FnMut(Operator),
) -> ContentEnd {
    #[cfg(test)]
    LEAN_SCANS.with(|n| n.set(n.get() + 1));
    let cut = operator_cap_cut(data);
    // Where the operands begin of which one has no end.
    let mut unended: Option<usize> = None;
    // Whether what comes after one was read nevertheless, as it makes no operand.
    let mut is_broken = false;
    let end_of = |unended: Option<usize>, is_broken: bool| match unended {
        Some(at) => ContentEnd::WithinOperand(at),
        None if is_broken => ContentEnd::AfterBrokenOperand,
        None if cut.is_some() => ContentEnd::PastTheBound,
        None => ContentEnd::Whole,
    };
    let data = &data[..cut.unwrap_or(data.len())];
    let len = data.len();
    let mut i = 0usize;
    // Where the last `]` and the last `>>` are, and the next `>` after a `<`, once asked.
    let mut last_ends: [Option<Option<usize>>; 2] = [None; 2];
    let mut next_end: Option<Option<usize>> = None;
    // Where the operands of the next operator begin.
    let mut operands_at = 0usize;
    while i < len {
        let b = data[i];
        if is_whitespace(b) {
            i += 1;
            continue;
        }
        match b {
            b'%' => {
                while i < len && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            },
            b'(' => match skip_literal_string_raw(data, i) {
                Some(end) if end < len => i = end,
                // A string that reaches the end of the data, which it may do
                // unterminated: how the full parser recovers decides what
                // the rest of the stream reads as, so the rest is read by it.
                _ => {
                    if takes_in_what_follows(&data[i..], |from| {
                        skip_literal_string_raw(from, 0).map(|end| &from[end..])
                    }) {
                        unended.get_or_insert(operands_at);
                    }
                    parse_through(data, operands_at, len, &mut handler);
                    return end_of(unended, is_broken);
                },
            },
            b'<' if data.get(i + 1) != Some(&b'<') => {
                let end = match next_end {
                    Some(end) if end.is_none_or(|end| end > i) => end,
                    _ => memchr::memchr(b'>', &data[i + 1..]).map(|p| i + 1 + p),
                };
                next_end = Some(end);
                let plain = end.is_some_and(|end| {
                    data[i + 1..end]
                        .iter()
                        .all(|&c| c.is_ascii_hexdigit() || is_whitespace(c))
                });
                match end {
                    Some(end) if plain => i = end + 1,
                    // Not a hexadecimal string the full parser reads as one.
                    _ => {
                        if end.is_none() {
                            unended.get_or_insert(operands_at);
                        }
                        i = parse_through(data, operands_at, i + 1, &mut handler);
                        operands_at = i;
                    },
                }
            },
            b'[' | b'<' => match crate::parser::parse_object(&data[i..]) {
                // One without an end is read as far as the data goes.
                Ok(([], _)) => {
                    if takes_in_what_follows(&data[i..], |from| {
                        Some(crate::parser::parse_object(from).ok()?.0)
                    }) {
                        unended.get_or_insert(operands_at);
                    }
                    i = len;
                },
                // An array or a dictionary, read as the full parser reads
                // its operands: their syntax errors are recovered from in
                // ways a skip would not reproduce.
                Ok((rest, _)) => i = len - rest.len(),
                Err(_) => {
                    let end: &[u8] = if b == b'[' { b"]" } else { b">>" };
                    let last = &mut last_ends[usize::from(b == b'<')];
                    let last = last.get_or_insert_with(|| memchr::memmem::rfind(data, end));
                    is_broken |= last.is_none_or(|last| last < i);
                    i = parse_through(data, operands_at, i + 1, &mut handler);
                    operands_at = i;
                },
            },
            b'/' => i = skip_name_raw(data, i),
            b')' | b'>' | b']' | b'{' | b'}' => i += 1,
            _ => {
                let start = i;
                while i < len && !is_whitespace_or_delimiter(data[i]) {
                    i += 1;
                }
                let token = &data[start..i];
                if is_plain_number(token) || matches!(token, b"true" | b"false" | b"null") {
                    // An operand.
                    continue;
                }
                let plain_operator = is_operator_start(token[0])
                    && token
                        .iter()
                        .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'\'' | b'"' | b'*'))
                    // `R` ends an indirect reference when two integers
                    // precede it, which is an operand.
                    && token != b"R";
                if token == b"BI" {
                    // An inline image is read past without copying its samples:
                    // the handler gets its dictionary, the entries that decide
                    // where it ends (its filters among them), and no data.
                    match inline_image_extent(&data[i..], Some(inline_image_key_decides_end)) {
                        Ok((rest, (dict, _))) => {
                            // One without an `EI` has all that follows as its samples.
                            let is_unended = rest.is_empty()
                                && takes_in_what_follows(&data[i..], |from| {
                                    Some(inline_image_extent(from, None).ok()?.0)
                                });
                            if is_unended {
                                unended.get_or_insert(operands_at);
                            }
                            handler(Operator::InlineImage {
                                dict: Box::new(dict),
                                data: Vec::new(),
                            });
                            i = data.len() - rest.len();
                        },
                        Err(_) => {
                            is_broken = true;
                            i = parse_through(data, operands_at, i, &mut handler);
                        },
                    }
                } else if !plain_operator || wanted(token) {
                    // A wanted operator, or a token whose reading depends on
                    // the full parser's rules (a reference, bytes no token
                    // starts with): read by that parser from the operands on.
                    i = parse_through(data, operands_at, i, &mut handler);
                }
                operands_at = i;
            },
        }
    }
    end_of(unended, is_broken)
}

/// How a content stream ends ([`for_each_wanted_operator`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ContentEnd {
    /// With its last operator, or an operand that has an end.
    Whole,
    /// Within a string, an array, a dictionary or an inline image, which has no end:
    /// what is added to the stream is a part of it. The operands it is among begin here.
    WithinOperand(usize),
    /// After an array, a dictionary or an inline image which has no end and could not be read.
    /// What follows it was read all the same, and another reader may take it for a part of it.
    AfterBrokenOperand,
    /// Past the operator bound: what comes after that was not read.
    PastTheBound,
}

/// Whether what `read` reads at the start of `data`, which goes as far as `data` does, would
/// go on into what follows `data`. It gives what it leaves.
fn takes_in_what_follows(data: &[u8], read: impl Fn(&[u8]) -> Option<&[u8]>) -> bool {
    let followed = [data, b" Q"].concat();
    !read(&followed).is_some_and(|rest| rest.trim_ascii() == b"Q")
}

/// Whether a stream of `len` bytes can have more operators than are read: every one but the
/// last needs a byte after it to end it, so a shorter one need not be scanned.
pub(crate) fn may_pass_operator_bound(len: usize) -> bool {
    let cap = effective_max_operators();
    cap > 0 && len >= cap.saturating_mul(2).saturating_sub(1)
}

/// Whether the operators of `data` are so many that the last are not read.
pub(crate) fn passes_operator_bound(data: &[u8]) -> bool {
    operator_cap_cut(data).is_some()
}

/// Whether `token` is a number as §7.3.3 writes one: an optional sign, then
/// digits with at most one period among or before them.
fn is_plain_number(token: &[u8]) -> bool {
    let digits = match token.first() {
        Some(b'+' | b'-') => &token[1..],
        _ => token,
    };
    digits.iter().any(u8::is_ascii_digit)
        && digits.iter().all(|&c| c.is_ascii_digit() || c == b'.')
        && digits.iter().filter(|&&c| c == b'.').count() <= 1
}

#[cfg(test)]
thread_local! {
    /// How many streams [`for_each_wanted_operator`] has read on this
    /// thread, for the tests that count a reader's passes.
    pub(crate) static LEAN_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Read `data` from `from` as [`parse_content_stream`] does, handing each
/// operator to `handler`, until the read has passed `until`; the position
/// it stopped at.
fn parse_through(
    data: &[u8],
    from: usize,
    until: usize,
    handler: &mut impl FnMut(Operator),
) -> usize {
    let mut input = &data[from..];
    loop {
        input = skip_ws_and_comments(input);
        let at = data.len() - input.len();
        if input.is_empty() || at >= until {
            return at;
        }
        match parse_operator_with_operands(input) {
            Ok((rest, op)) => {
                handler(op);
                input = rest;
            },
            Err(e) => {
                if operands_ran_to_end(&e) || input.len() <= 1 {
                    return data.len();
                }
                input = resume_after_failed_parse(input, &e);
            },
        }
    }
}

/// The operators Annex A (Table A.1) defines.
const ANNEX_A_OPERATORS: &[&str] = &[
    "b", "B", "b*", "B*", "BDC", "BI", "BMC", "BT", "BX", "c", "cm", "CS", "cs", "d", "d0", "d1",
    "Do", "DP", "EI", "EMC", "ET", "EX", "f", "F", "f*", "G", "g", "gs", "h", "i", "ID", "j", "J",
    "K", "k", "l", "m", "M", "MP", "n", "q", "Q", "re", "RG", "rg", "ri", "s", "S", "SC", "sc",
    "SCN", "scn", "sh", "T*", "Tc", "Td", "TD", "Tf", "Tj", "TJ", "TL", "Tm", "Tr", "Ts", "Tw",
    "Tz", "v", "w", "W", "W*", "y", "'", "\"",
];

/// Whether `operand` is, or an array with, a whole number that an integer does not hold. It is
/// read as the largest one, where a reader may take it for a real number (§7.3.3).
fn is_beyond_an_integer(operand: &Object) -> bool {
    let is_beyond = |number: &Object| matches!(number, Object::Integer(i64::MIN | i64::MAX));
    is_beyond(operand)
        || operand
            .as_array()
            .is_some_and(|items| items.iter().any(is_beyond))
}

/// How many values `operand`, the object read last, holds with itself.
fn values_of(operand: &Object) -> usize {
    match operand {
        Object::Array(_) | Object::Dictionary(_) => 1 + crate::parser::values_kept(),
        _ => 1,
    }
}

/// Check a content stream against Annex A, as a strict reader must read it
/// (ISO 32000-1:2008 §7.8.2): every operator is one Table A.1 defines, unless
/// it lies in a compatibility section (`BX` … `EX`, Table 32), where an
/// unrecognised operator "shall be ignored without error"; the sections
/// balance; each operator with a fixed operand count has it; no whole number
/// is larger than 64 bits hold; and no operator has more operands than are kept
/// of them. The parse
/// [`parse_content_stream`] does is lenient and reports none of this.
pub fn validate_content_stream(data: &[u8]) -> Result<()> {
    let mut input = data;
    let mut depth: usize = 0;
    loop {
        input = skip_ws_and_comments(input);
        if input.is_empty() {
            break;
        }
        let mut operands: Vec<Object> = Vec::new();
        let mut held = 0;
        let (rest, name) = loop {
            input = skip_ws_and_comments(input);
            if input.is_empty() {
                return Err(crate::error::Error::InvalidPdf(format!(
                    "content stream ends with {} operand(s) and no operator",
                    operands.len()
                )));
            }
            if is_operator_start(input[0]) {
                let (rest, name) = parse_operator_name(input).map_err(|_| {
                    crate::error::Error::InvalidPdf(
                        "content stream has an unreadable operator".to_string(),
                    )
                })?;
                break (rest, name);
            }
            let (rest, operand) = parse_object(input).map_err(|_| {
                crate::error::Error::InvalidPdf(
                    "content stream has an unreadable operand".to_string(),
                )
            })?;
            if is_beyond_an_integer(&operand) {
                return Err(crate::error::Error::InvalidPdf(
                    "content stream has a whole number of more than 64 bits".to_string(),
                ));
            }
            held += values_of(&operand);
            if held > crate::parser::MAX_VALUES_OF_AN_OBJECT {
                return Err(crate::error::Error::InvalidPdf(
                    "content stream has an operator with more operands than are read".to_string(),
                ));
            }
            operands.push(operand);
            input = rest;
        };
        input = rest;
        match name {
            "BX" => depth += 1,
            "EX" => {
                depth = depth.checked_sub(1).ok_or_else(|| {
                    crate::error::Error::InvalidPdf(
                        "EX with no compatibility section open".to_string(),
                    )
                })?;
            },
            "BI" => {
                // The inline image runs to its EI (§8.9.7). Reading takes the
                // rest of a stream with no EI as the image's data; a strict
                // check refuses it.
                if find_ei_operator(input).is_err() {
                    return Err(crate::error::Error::InvalidPdf(
                        "content stream has an inline image with no EI".to_string(),
                    ));
                }
                let (rest, ()) = skip_inline_image(input).map_err(|_| {
                    crate::error::Error::InvalidPdf(
                        "content stream has an unreadable inline image".to_string(),
                    )
                })?;
                input = rest;
                continue;
            },
            _ => {},
        }
        if ANNEX_A_OPERATORS.contains(&name) {
            Operator::validate_operands_for_raw_operator(name, &operands)?;
        } else if depth == 0 {
            return Err(crate::error::Error::InvalidPdf(format!(
                "operator '{name}' is not defined, outside a compatibility section"
            )));
        }
    }
    if depth != 0 {
        return Err(crate::error::Error::InvalidPdf(format!(
            "{depth} compatibility section(s) left open at the end of the content stream"
        )));
    }
    Ok(())
}

/// One path-stream token. Curve operators stay out of [`Operator`] until a
/// caller asks for the vec form: a figure form is ~10⁵ curves, and building
/// that enum just to throw the points away dominates text extraction.
#[derive(Debug)]
pub(crate) enum PathToken {
    /// Any operator other than `c` / `v` / `y`.
    Op(Operator),
    /// `c`: six operands, current point then two controls then the end.
    Curve([f32; 6]),
    /// `v`: four operands, second control then the end.
    CurveV([f32; 4]),
    /// `y`: four operands, first control then the end.
    CurveY([f32; 4]),
}

impl PathToken {
    fn into_operator(self) -> Operator {
        match self {
            PathToken::Op(op) => op,
            PathToken::Curve(f) => Operator::CurveTo {
                x1: f[0],
                y1: f[1],
                x2: f[2],
                y2: f[3],
                x3: f[4],
                y3: f[5],
            },
            PathToken::CurveV(f) => Operator::CurveToV {
                x2: f[0],
                y2: f[1],
                x3: f[2],
                y3: f[3],
            },
            PathToken::CurveY(f) => Operator::CurveToY {
                x1: f[0],
                y1: f[1],
                x3: f[2],
                y3: f[3],
            },
        }
    }
}

/// Whether a content stream may draw a path: whether it holds, as an
/// operator, one that begins or extends a path (`m`, `l`, `c`, `v`, `y`,
/// `re`, §8.5.2) or one that paints a form or an image (`Do`, §8.8, §8.10),
/// whose own content may draw one. Every path a page draws is built from
/// those, so a stream with none of them draws no path and need not be
/// parsed for one.
///
/// The answer leans to `true`: a token is read as an operator unless it is
/// plainly inside a string, a name, a comment or an inline image's data,
/// and a string or an image left open to the end of the stream answers
/// `true`.
pub(crate) fn may_draw_a_path(data: &[u8]) -> bool {
    let is_delimiter =
        |b: u8| matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%');
    let is_white = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' | 0);
    let n = data.len();
    let mut i = 0;
    while i < n {
        let b = data[i];
        if is_white(b) {
            i += 1;
        } else if b == b'%' {
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
        } else if b == b'(' {
            // A literal string: balanced parentheses, a backslash escapes
            // the byte after it (§7.3.4.2).
            let mut depth = 0usize;
            loop {
                if i >= n {
                    return true;
                }
                match data[i] {
                    b'\\' => i += 1,
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    },
                    _ => {},
                }
                i += 1;
            }
        } else if b == b'<' && data.get(i + 1) == Some(&b'<') {
            i += 2;
        } else if b == b'<' {
            // A hexadecimal string (§7.3.4.3).
            match data[i..].iter().position(|&c| c == b'>') {
                Some(end) => i += end + 1,
                None => return true,
            }
        } else if b == b'/' {
            // A name: its bytes are not an operator.
            i += 1;
            while i < n && !is_white(data[i]) && !is_delimiter(data[i]) {
                i += 1;
            }
        } else if is_delimiter(b) {
            i += 1;
        } else {
            let start = i;
            while i < n && !is_white(data[i]) && !is_delimiter(data[i]) {
                i += 1;
            }
            match &data[start..i] {
                b"m" | b"l" | b"c" | b"v" | b"y" | b"re" | b"Do" => return true,
                b"ID" => {
                    // An inline image's data runs to `EI` set apart by white
                    // space (§8.9.7); its bytes are not operators.
                    let mut k = i + 1;
                    loop {
                        if k + 2 > n {
                            return true;
                        }
                        if data[k] == b'E'
                            && data[k + 1] == b'I'
                            && is_white(data[k - 1])
                            && (k + 2 == n || is_white(data[k + 2]))
                        {
                            break;
                        }
                        k += 1;
                    }
                    i = k + 2;
                },
                _ => {},
            }
        }
    }
    false
}

/// Pull parser for [`parse_content_stream_paths_only`].
///
/// Yields one token at a time so a caller can feed a path extractor without
/// holding every curve operator of a multi-megabyte form in a vec. `s`
/// (close and stroke) yields `ClosePath` then `Stroke`, matching the vec
/// parser, which has no single operator for it.
pub(crate) struct PathOpReader<'a> {
    data: &'a [u8],
    i: usize,
    operand_start: usize,
    pending: Option<Operator>,
    emitted: usize,
    /// Set once a scan for `ET` from this offset found none: no later `BT`
    /// can find one either, so each is read past without scanning again,
    /// which keeps a run of unended `BT`s linear rather than quadratic.
    no_et_from: Option<usize>,
    /// The byte ranges of the colour and line-state operators (with their
    /// operands) of the text object being read, last first. The text object is
    /// scanned once; only these ranges are read, and the reader then goes on
    /// after its `ET`, so a text object costs one pass over it and the state
    /// operators it holds, and a `BT` inside it is never seen.
    text_ranges: Vec<(usize, usize)>,
    /// Where the range being read ends (None outside a text object).
    range_end: Option<usize>,
    /// Where the reader goes on when the ranges of the text object are read.
    text_resume: usize,
}

impl<'a> PathOpReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            i: 0,
            operand_start: 0,
            pending: None,
            emitted: 0,
            no_et_from: None,
            text_ranges: Vec::new(),
            range_end: None,
            text_resume: 0,
        }
    }

    pub(crate) fn next_token(&mut self) -> Option<PathToken> {
        if let Some(op) = self.pending.take() {
            return Some(PathToken::Op(op));
        }
        self.pull()
    }

    fn pull(&mut self) -> Option<PathToken> {
        let data = self.data;
        let len = data.len();
        loop {
            // The range of a state operator in a text object has been read: go to
            // the next one, or on after the text object.
            if self.range_end.is_some_and(|end| self.i >= end) {
                match self.text_ranges.pop() {
                    Some((start, end)) => {
                        self.i = start;
                        self.operand_start = start;
                        self.range_end = Some(end);
                    },
                    None => {
                        self.i = self.text_resume;
                        self.operand_start = self.i;
                        self.range_end = None;
                    },
                }
                continue;
            }
            // Bulk-skip whitespace, digits, dots, signs
            // Whitespace, then a `%` comment to end-of-line, alternating until
            // neither advances (§7.2.3 — see `skip_ws_and_comments`). This loop is
            // between operators, so a `%` here cannot be inside a string.
            loop {
                let before = self.i;
                while self.i < len && BYTE_CLASS[data[self.i] as usize] == SCAN_SKIP {
                    self.i += 1;
                }
                if self.i < len && data[self.i] == b'%' {
                    while self.i < len && data[self.i] != b'\n' && data[self.i] != b'\r' {
                        self.i += 1;
                    }
                }
                if self.i == before {
                    break;
                }
            }
            if self.i >= len {
                return None;
            }
            if self.emitted >= effective_max_operators() {
                push_operator_cap_warning();
                return None;
            }

            match BYTE_CLASS[data[self.i] as usize] {
                SCAN_ALPHA => {
                    let first_byte = data[self.i];
                    let second_is_non_alpha =
                        self.i + 1 >= len || BYTE_CLASS[data[self.i + 1] as usize] != SCAN_ALPHA;

                    // Fast path: zero-operand single-char operators
                    if second_is_non_alpha {
                        let operands = &data[self.operand_start..self.i];
                        let token = match first_byte {
                            // Path painting (zero operands)
                            b'S' => Some(PathToken::Op(Operator::Stroke)),
                            b'n' => Some(PathToken::Op(Operator::EndPath)),
                            b'h' => Some(PathToken::Op(Operator::ClosePath)),
                            // Graphics state (zero operands)
                            b'q' => Some(PathToken::Op(Operator::SaveState)),
                            b'Q' => Some(PathToken::Op(Operator::RestoreState)),
                            // Path construction (numeric operands)
                            b'm' => parse_floats::<2>(operands)
                                .map(|f| PathToken::Op(Operator::MoveTo { x: f[0], y: f[1] })),
                            b'l' => parse_floats::<2>(operands)
                                .map(|f| PathToken::Op(Operator::LineTo { x: f[0], y: f[1] })),
                            b'c' => parse_floats::<6>(operands).map(PathToken::Curve),
                            b'v' => parse_floats::<4>(operands).map(PathToken::CurveV),
                            b'y' => parse_floats::<4>(operands).map(PathToken::CurveY),
                            // Line style (single numeric operand)
                            b'w' => parse_floats::<1>(operands)
                                .map(|f| PathToken::Op(Operator::SetLineWidth { width: f[0] })),
                            b'J' => parse_floats::<1>(operands).map(|f| {
                                PathToken::Op(Operator::SetLineCap {
                                    cap_style: line_style(f[0]),
                                })
                            }),
                            b'j' => parse_floats::<1>(operands).map(|f| {
                                PathToken::Op(Operator::SetLineJoin {
                                    join_style: line_style(f[0]),
                                })
                            }),
                            b'M' => parse_floats::<1>(operands)
                                .map(|f| PathToken::Op(Operator::SetMiterLimit { limit: f[0] })),
                            // Color (single float)
                            b'g' => parse_floats::<1>(operands)
                                .map(|f| PathToken::Op(Operator::SetFillGray { gray: f[0] })),
                            b'G' => parse_floats::<1>(operands)
                                .map(|f| PathToken::Op(Operator::SetStrokeGray { gray: f[0] })),
                            // Fill (zero operands) — f and F
                            b'f' | b'F' => Some(PathToken::Op(Operator::Fill)),
                            // Fill+stroke (zero operands)
                            b'B' => Some(PathToken::Op(Operator::FillStroke)),
                            b'b' => Some(PathToken::Op(Operator::CloseFillStroke)),
                            // s = close path + stroke (not a named variant). The
                            // vec parser emits ClosePath then Stroke; the second
                            // is held so the cap still sees both.
                            b's' => {
                                self.pending = Some(Operator::Stroke);
                                self.emitted += 1;
                                Some(PathToken::Op(Operator::ClosePath))
                            },
                            // Clip (zero operands)
                            b'W' => Some(PathToken::Op(Operator::ClipNonZero)),
                            // Flatness
                            b'i' => {
                                self.operand_start = self.i + 1;
                                self.i += 1;
                                continue;
                            },
                            _ => None,
                        };
                        if let Some(token) = token {
                            self.emitted += 1;
                            self.i += 1;
                            self.operand_start = self.i;
                            return Some(token);
                        }
                    }

                    // Multi-char operator: read full name
                    let op_start = self.i;
                    while self.i < len
                        && (data[self.i].is_ascii_alphanumeric()
                            || data[self.i] == b'\''
                            || data[self.i] == b'"'
                            || data[self.i] == b'*')
                    {
                        self.i += 1;
                    }
                    let op = &data[op_start..self.i];

                    // Keyword operands
                    if op == b"true" || op == b"false" || op == b"null" {
                        continue;
                    }

                    let operands = &data[self.operand_start..op_start];

                    // Skip BT/ET text blocks, except for the colour and line-state
                    // operators they hold: those are not scoped to the text object
                    // (§8.6.8, §9.1), so they are read, each with its operands,
                    // and the reader goes on after the block's `ET`.
                    if op == b"BT" {
                        // Inside a text object whose ranges are being read there is
                        // no opener: text objects do not nest, and a `BT` the scan
                        // did not see as an operator (`1BT`) would start a scan to
                        // the same `ET` again.
                        if self.range_end.is_none()
                            && self.no_et_from.is_none_or(|from| self.i < from)
                        {
                            let base = self.i;
                            match scan_text_object(&data[base..]) {
                                (Some(rest), ranges) => {
                                    self.text_resume = len - rest.len();
                                    self.i = self.text_resume;
                                    if !ranges.is_empty() {
                                        self.text_ranges = ranges
                                            .into_iter()
                                            .rev()
                                            .map(|(s, e)| (base + s, base + e))
                                            .collect();
                                        // Read the first range at the next turn.
                                        self.range_end = Some(0);
                                        self.i = 0;
                                    }
                                },
                                (None, _) => {
                                    report_unended_text_object();
                                    self.no_et_from = Some(self.i);
                                },
                            }
                        }
                        self.operand_start = self.i;
                        continue;
                    }

                    // An inline image is no path (§8.9.7): read past it, its
                    // samples uncopied, and go on with the operators after it.
                    // It counts as one operator toward the cap, as it did when
                    // it was parsed and handed on.
                    if op == b"BI" {
                        let limit = self.range_end.map_or(len, |end| end.clamp(self.i, len));
                        if let Ok((rest, ())) = skip_inline_image(&data[self.i..limit]) {
                            self.i = limit - rest.len();
                            self.emitted += 1;
                        }
                        self.operand_start = self.i;
                        continue;
                    }

                    // Fast-path multi-char operators with numeric operands
                    let fast_op = match op {
                        b"cm" => parse_six_floats(operands).map(|(a, b, c, d, e, f)| {
                            PathToken::Op(Operator::Cm { a, b, c, d, e, f })
                        }),
                        b"re" => parse_floats::<4>(operands).map(|f| {
                            PathToken::Op(Operator::Rectangle {
                                x: f[0],
                                y: f[1],
                                width: f[2],
                                height: f[3],
                            })
                        }),
                        b"rg" => parse_floats::<3>(operands).map(|f| {
                            PathToken::Op(Operator::SetFillRgb {
                                r: f[0],
                                g: f[1],
                                b: f[2],
                            })
                        }),
                        b"RG" => parse_floats::<3>(operands).map(|f| {
                            PathToken::Op(Operator::SetStrokeRgb {
                                r: f[0],
                                g: f[1],
                                b: f[2],
                            })
                        }),
                        b"k" => parse_floats::<4>(operands).map(|f| {
                            PathToken::Op(Operator::SetFillCmyk {
                                c: f[0],
                                m: f[1],
                                y: f[2],
                                k: f[3],
                            })
                        }),
                        b"K" => parse_floats::<4>(operands).map(|f| {
                            PathToken::Op(Operator::SetStrokeCmyk {
                                c: f[0],
                                m: f[1],
                                y: f[2],
                                k: f[3],
                            })
                        }),
                        b"f*" => Some(PathToken::Op(Operator::FillEvenOdd)),
                        b"B*" => Some(PathToken::Op(Operator::FillStrokeEvenOdd)),
                        b"b*" => Some(PathToken::Op(Operator::CloseFillStrokeEvenOdd)),
                        b"W*" => Some(PathToken::Op(Operator::ClipEvenOdd)),
                        // Colour spaces, colours in them and graphics states:
                        // a single plain name, or plain numbers, are read from the
                        // bytes; anything else (extra operands, an escaped name, a
                        // pattern name) goes to the full parser, which binds the
                        // operands as §7.8.2 says and reports what it skips.
                        b"cs" => plain_name_operand(operands)
                            .map(name_in_state)
                            .map(|name| PathToken::Op(Operator::SetFillColorSpace { name })),
                        b"CS" => plain_name_operand(operands)
                            .map(name_in_state)
                            .map(|name| PathToken::Op(Operator::SetStrokeColorSpace { name })),
                        b"gs" => plain_name_operand(operands)
                            .map(|dict_name| PathToken::Op(Operator::SetExtGState { dict_name })),
                        b"sc" => plain_number_operands(operands)
                            .map(|components| PathToken::Op(Operator::SetFillColor { components })),
                        b"SC" => plain_number_operands(operands).map(|components| {
                            PathToken::Op(Operator::SetStrokeColor { components })
                        }),
                        b"scn" => plain_number_operands(operands).map(|components| {
                            PathToken::Op(Operator::SetFillColorN {
                                components,
                                name: None,
                            })
                        }),
                        b"SCN" => plain_number_operands(operands).map(|components| {
                            PathToken::Op(Operator::SetStrokeColorN {
                                components,
                                name: None,
                            })
                        }),
                        // Skip text and shading operators that don't affect paths.
                        // `cs`, `CS`, `sc`, `SC`, `scn` and `SCN` do: they set the
                        // colour a path is painted in (§8.6.8), so they go to the
                        // full parser below.
                        b"ET" | b"Tc" | b"Tw" | b"Tz" | b"TL" | b"Tf" | b"Tr" | b"Ts" | b"Td"
                        | b"TD" | b"Tm" | b"Tj" | b"TJ" | b"T*" | b"'" | b"\"" | b"ri" | b"sh"
                        | b"EI" => {
                            self.operand_start = self.i;
                            continue;
                        },
                        _ => None,
                    };

                    if let Some(token) = fast_op {
                        self.emitted += 1;
                        self.operand_start = self.i;
                        return Some(token);
                    }

                    // Slow path: fall back to full nom parser for complex operators
                    // (Do, gs, d, BI/ID/EI, etc.)
                    // Inside a text object it reads no further than the range.
                    let limit = self
                        .range_end
                        .map_or(len, |end| end.clamp(self.operand_start, len));
                    match parse_operator_with_operands(&data[self.operand_start..limit]) {
                        Ok((rest, op)) => {
                            self.emitted += 1;
                            self.i = limit - rest.len();
                            self.operand_start = self.i;
                            return Some(PathToken::Op(op));
                        },
                        Err(_) => {
                            self.operand_start = self.i;
                        },
                    }
                },

                SCAN_PAREN => match skip_literal_string_raw(data, self.i) {
                    Some(end) => {
                        self.i = end;
                    },
                    None => {
                        self.i += 1;
                    },
                },
                SCAN_ANGLE => {
                    if self.i + 1 < len && data[self.i + 1] == b'<' {
                        // Dictionary — skip (shouldn't appear in content streams)
                        self.i += 2;
                    } else {
                        match skip_hex_string_raw(data, self.i) {
                            Some(end) => {
                                self.i = end;
                            },
                            None => {
                                self.i += 1;
                            },
                        }
                    }
                },
                SCAN_BRACKET => {
                    // Array — skip to matching ']'
                    self.i += 1;
                    let mut depth = 1u32;
                    while self.i < len && depth > 0 {
                        match data[self.i] {
                            b'[' => depth += 1,
                            b']' => depth -= 1,
                            b'(' => {
                                if let Some(end) = skip_literal_string_raw(data, self.i) {
                                    self.i = end;
                                    continue;
                                }
                            },
                            _ => {},
                        }
                        self.i += 1;
                    }
                },
                SCAN_SLASH => {
                    // Name token — skip
                    self.i = skip_name_raw(data, self.i);
                },
                SCAN_PERCENT => {
                    // Comment — skip to end of line
                    while self.i < len && data[self.i] != b'\n' && data[self.i] != b'\r' {
                        self.i += 1;
                    }
                },
                _ => {
                    self.i += 1;
                },
            }
        }
    }
}

/// Parse a content stream for path extraction, skipping BT/ET text blocks.
///
/// This is a performance-optimized variant of [`parse_content_stream`] that:
/// 1. Skips text object blocks (BT…ET) at the byte level
/// 2. Parses common path/state/color operators at the byte level using fast
///    float parsing — no nom overhead, no Object heap allocation
/// 3. Falls back to full `parse_operator_with_operands` only for complex
///    operators (Do, gs, d, inline images)
///
/// # Performance
///
/// For graphics-heavy pages (e.g., 15 MB of vector paths with 50K cm operators),
/// this is 2–4× faster than the full parser because it avoids allocating
/// `Object::Real` for each numeric operand. Common operators like `m`, `l`, `c`,
/// `re`, `cm`, `rg` are parsed entirely from raw bytes.
pub fn parse_content_stream_paths_only(data: &[u8]) -> Result<Vec<Operator>> {
    let estimated_capacity = data.len() / 20;
    let mut operators = Vec::with_capacity(estimated_capacity.min(100_000));
    let mut reader = PathOpReader::new(data);
    while let Some(token) = reader.next_token() {
        operators.push(token.into_operator());
    }
    Ok(operators)
}

/// Parse a content stream for text extraction, skipping pure graphics operators.
///
/// This is a performance-optimized variant of [`parse_content_stream`] that
/// avoids constructing `Object` operands for operators that only affect paths,
/// clipping, and non-text graphics state. Inside BT/ET text blocks, parsing is
/// identical to the full parser.
///
/// # Performance
///
/// For graphics-heavy pages (e.g., 1–12 MB of path data), this can be 3–5x
/// faster than full parsing while producing identical text extraction results.
/// The speedup comes from byte-level operand skipping (no `f64` parsing, no
/// heap allocation) and discarding path/clipping operators entirely.
///
/// # Safety limits
///
/// Same as [`parse_content_stream`]: stops after `MAX_OPERATORS` operators and
/// skips unreadable bytes without a limit on their number.
#[deprecated(
    since = "0.3.78",
    note = "not equivalent to `parse_and_execute_text_only`, which reconstructs the graphics \
            state around >256KB text regions by a different route; extraction no longer calls \
            this parser"
)]
pub fn parse_content_stream_text_only(data: &[u8]) -> Result<Vec<Operator>> {
    // Stop where the renderer stops (see `operator_cap_cut`).
    let data = match operator_cap_cut(data) {
        Some(cut) => {
            push_operator_cap_warning();
            &data[..cut]
        },
        None => data,
    };
    let estimated_capacity = data.len() / 40;
    let mut operators = Vec::with_capacity(estimated_capacity.min(50_000));
    let mut input = data;
    let mut inside_text = false;

    while !input.is_empty() {
        // §7.2.3 — see `skip_ws_and_comments`.
        input = skip_ws_and_comments(input);
        if input.is_empty() {
            break;
        }

        if operators.len() >= effective_max_operators() {
            push_operator_cap_warning();
            break;
        }

        if inside_text {
            // Inside BT/ET: full parse, identical to parse_content_stream
            match parse_operator_with_operands(input) {
                Ok((rest, op)) => {
                    if matches!(op, Operator::EndText) {
                        inside_text = false;
                    }
                    operators.push(op);
                    input = rest;
                },
                Err(e) => {
                    if operands_ran_to_end(&e) {
                        break;
                    }
                    if input.len() > 1 {
                        input = resume_after_failed_parse(input, &e);
                    } else {
                        break;
                    }
                },
            }
        } else {
            // Outside BT/ET: byte-level scan — skip operands and graphics
            // operators using raw index arithmetic (no nom IResult overhead).
            match scan_graphics_region(input) {
                ScanResult::EndOfData => break,
                ScanResult::FoundBT { rest } => {
                    operators.push(Operator::BeginText);
                    input = rest;
                    inside_text = true;
                },
                ScanResult::InlineImage { rest } => match skip_inline_image(rest) {
                    Ok((rest2, ())) => input = rest2,
                    Err(_) => input = rest,
                },
                ScanResult::NeedFullParse {
                    operand_start,
                    after_op,
                } => match parse_operator_with_operands(operand_start) {
                    Ok((rest2, op)) => {
                        operators.push(op);
                        input = rest2;
                    },
                    Err(_) => input = after_op,
                },
                ScanResult::DeferredThenText {
                    deferred_start,
                    trigger_start,
                } => {
                    // Re-parse the deferred q/cm/Q region to emit CTM-affecting ops.
                    // The trigger (BT/BI/Do/etc.) is NOT included — the next iteration
                    // of the outer loop re-enters scan_graphics_region which returns
                    // the trigger via FoundBT / InlineImage / NeedFullParse.
                    let mut remaining = deferred_start;
                    while remaining.len() > trigger_start.len() {
                        match parse_operator_with_operands(remaining) {
                            Ok((rest2, op)) => {
                                operators.push(op);
                                remaining = rest2;
                            },
                            Err(e) => {
                                if operands_ran_to_end(&e) {
                                    break;
                                }
                                if remaining.len() > 1 {
                                    remaining = resume_after_failed_parse(remaining, &e);
                                } else {
                                    break;
                                }
                            },
                        }
                    }
                    input = trigger_start;
                },
                ScanResult::SimpleOp { op, rest } => {
                    operators.push(op);
                    input = rest;
                },
                ScanResult::ClipPath { path, rest } => {
                    emit_clip_path(path, &mut |op| {
                        operators.push(op);
                        Ok(())
                    })?;
                    input = rest;
                },
            }
        }
    }

    Ok(operators)
}

/// Graphics state snapshot captured at a text position by [`forward_scan_ctm`].
#[derive(Debug)]
struct PrescanState {
    /// Accumulated CTM components (a, b, c, d, e, f).
    ctm: (f32, f32, f32, f32, f32, f32),
    /// Current font name and size from the most recent `Tf` operator, if any.
    font: Option<(std::sync::Arc<str>, f32)>,
    /// The text state and fill colour in force, where the stream set them.
    text: PrescanTextState,
    /// The region the clips in force leave visible, as upright rectangles
    /// in the stream's own space (see [`PrescanClip`]); `None` when no clip
    /// the text reader judges is in force.
    clip: PrescanRegion,
}

/// A visible region, shared between the states that have it.
type PrescanRegion = Option<std::sync::Arc<Vec<[f32; 4]>>>;

/// The most rectangles a clip or a visible region is followed in, as the
/// text reader follows them: past this a clip is not judged, and a
/// further clip leaves the region as it was.
const PRESCAN_MAX_CLIP_RECTS: usize = 64;

/// A clip a region inherits from the stream before it, read where `W` or
/// `W*` made it a clip (§8.5.4): a path of upright rectangles is its
/// rectangles; any other path, one of more than [`PRESCAN_MAX_CLIP_RECTS`]
/// rectangles, or an even-odd clip of overlapping ones is the box of its
/// points, as the text reader judges it.
struct PrescanClip;

impl PrescanClip {
    /// The rectangles of the clip the path in `path` (its construction
    /// operators, then `W` or `W*`) makes under `ctm`: the path's own when
    /// it is upright rectangles alone, else the box of its points.
    fn read(path: &[u8], ctm: &crate::content::graphics_state::Matrix) -> Option<Vec<[f32; 4]>> {
        let upright = ctm.b.abs() <= 1e-6 * ctm.a.abs().max(ctm.d.abs())
            && ctm.c.abs() <= 1e-6 * ctm.a.abs().max(ctm.d.abs());
        let mut rects = Vec::new();
        let mut even_odd = false;
        let mut exact = upright;
        // The box of every point, control points included: the bound of
        // whatever region the path makes.
        let mut bounds: Option<[f32; 4]> = None;
        let mut extend = |x: f32, y: f32| {
            let p = ctm.transform_point(x, y);
            if p.x.is_finite() && p.y.is_finite() {
                bounds = Some(match bounds {
                    None => [p.x, p.y, p.x, p.y],
                    Some(b) => [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)],
                });
            }
        };
        emit_clip_path(path, &mut |op| {
            match op {
                Operator::Rectangle {
                    x,
                    y,
                    width,
                    height,
                } => {
                    for (px, py) in [
                        (x, y),
                        (x + width, y),
                        (x, y + height),
                        (x + width, y + height),
                    ] {
                        extend(px, py);
                    }
                    if rects.len() < PRESCAN_MAX_CLIP_RECTS {
                        let p = ctm.transform_point(x, y);
                        let q = ctm.transform_point(x + width, y + height);
                        rects.push([p.x.min(q.x), p.y.min(q.y), p.x.max(q.x), p.y.max(q.y)]);
                    } else {
                        exact = false;
                    }
                },
                Operator::MoveTo { x, y } | Operator::LineTo { x, y } => {
                    extend(x, y);
                    exact = false;
                },
                Operator::CurveTo {
                    x1,
                    y1,
                    x2,
                    y2,
                    x3,
                    y3,
                } => {
                    extend(x1, y1);
                    extend(x2, y2);
                    extend(x3, y3);
                    exact = false;
                },
                Operator::CurveToV { x2, y2, x3, y3 }
                | Operator::CurveToY {
                    x1: x2,
                    y1: y2,
                    x3,
                    y3,
                } => {
                    extend(x2, y2);
                    extend(x3, y3);
                    exact = false;
                },
                Operator::ClosePath => {},
                Operator::ClipNonZero => even_odd = false,
                Operator::ClipEvenOdd => even_odd = true,
                _ => exact = false,
            }
            Ok(())
        })
        .ok()?;
        let overlap = |a: &[f32; 4], b: &[f32; 4]| {
            a[0].max(b[0]) < a[2].min(b[2]) && a[1].max(b[1]) < a[3].min(b[3])
        };
        if exact
            && even_odd
            && rects
                .iter()
                .enumerate()
                .any(|(i, a)| rects[i + 1..].iter().any(|b| overlap(a, b)))
        {
            exact = false;
        }
        if exact && !rects.is_empty() {
            Some(rects)
        } else {
            bounds.map(|b| vec![b])
        }
    }

    /// The region `region` leaves visible once a clip of `rects` is added:
    /// the intersection, or `region` unchanged where the intersection would
    /// take more rectangles than are followed.
    fn intersect(region: &PrescanRegion, rects: Vec<[f32; 4]>) -> PrescanRegion {
        let Some(current) = region else {
            return Some(std::sync::Arc::new(rects));
        };
        let mut out = Vec::new();
        for a in current.iter() {
            for b in &rects {
                let r = [
                    a[0].max(b[0]),
                    a[1].max(b[1]),
                    a[2].min(b[2]),
                    a[3].min(b[3]),
                ];
                if r[2] >= r[0] && r[3] >= r[1] {
                    if out.len() == PRESCAN_MAX_CLIP_RECTS {
                        return region.clone();
                    }
                    out.push(r);
                }
            }
        }
        Some(std::sync::Arc::new(out))
    }

    /// The operators that make the visible region `rects` again, in the
    /// stream's own space: an empty region is a clip of no area.
    fn operators(rects: &[[f32; 4]]) -> Vec<Operator> {
        let mut ops: Vec<Operator> = rects
            .iter()
            .map(|r| Operator::Rectangle {
                x: r[0],
                y: r[1],
                width: r[2] - r[0],
                height: r[3] - r[1],
            })
            .collect();
        if ops.is_empty() {
            ops.push(Operator::Rectangle {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
            });
        }
        ops.push(Operator::ClipNonZero);
        ops.push(Operator::EndPath);
        ops
    }
}

/// The clips put in force ahead of the text regions of a stream read region
/// by region, counted against the cap the stream's own operators are held
/// to. Past the cap the regions are read without their clips, which hides
/// nothing, and the cap is reported once.
struct ClipInjection {
    injected: usize,
    cap: usize,
    spent: bool,
}

impl ClipInjection {
    fn new(cap: usize) -> Self {
        Self {
            injected: 0,
            cap,
            spent: false,
        }
    }

    /// The operators that put `region` in force, or none once the cap is
    /// reached.
    fn operators(&mut self, region: &PrescanRegion) -> Vec<Operator> {
        let Some(rects) = region else {
            return Vec::new();
        };
        if self.spent {
            return Vec::new();
        }
        let ops = PrescanClip::operators(rects);
        if self.injected.saturating_add(ops.len()) > self.cap {
            self.spent = true;
            push_operator_cap_warning();
            return Vec::new();
        }
        self.injected += ops.len();
        ops
    }
}

/// The text state parameters (§9.3.1) and the fill colour a region inherits
/// from the stream before it. Each is `None` until the stream sets it, so a
/// region on a stream that never touches a parameter has nothing injected
/// for it. Saved and restored with the CTM on `q`/`Q`, as the graphics state
/// they belong to.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct PrescanTextState {
    char_space: Option<f32>,
    word_space: Option<f32>,
    hscale: Option<f32>,
    leading: Option<f32>,
    rise: Option<f32>,
    render: Option<u8>,
    fill: Option<PrescanFill>,
}

/// A device-space fill colour set with `g`, `rg` or `k`. A colour set
/// through `cs`/`sc`/`scn` names a resource the scan cannot resolve and is
/// not carried.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PrescanFill {
    Gray(f32),
    Rgb(f32, f32, f32),
    Cmyk(f32, f32, f32, f32),
}

impl PrescanTextState {
    /// The operators that put this state in force, for injection ahead of
    /// a region.
    fn operators(&self) -> Vec<Operator> {
        let mut ops = Vec::new();
        if let Some(char_space) = self.char_space {
            ops.push(Operator::Tc { char_space });
        }
        if let Some(word_space) = self.word_space {
            ops.push(Operator::Tw { word_space });
        }
        if let Some(scale) = self.hscale {
            ops.push(Operator::Tz { scale });
        }
        if let Some(leading) = self.leading {
            ops.push(Operator::TL { leading });
        }
        if let Some(rise) = self.rise {
            ops.push(Operator::Ts { rise });
        }
        if let Some(render) = self.render {
            ops.push(Operator::Tr { render });
        }
        match self.fill {
            Some(PrescanFill::Gray(gray)) => ops.push(Operator::SetFillGray { gray }),
            Some(PrescanFill::Rgb(r, g, b)) => ops.push(Operator::SetFillRgb { r, g, b }),
            Some(PrescanFill::Cmyk(c, m, y, k)) => ops.push(Operator::SetFillCmyk { c, m, y, k }),
            None => {},
        }
        ops
    }
}

/// Lightweight forward scan that tracks graphics state across the full content stream.
///
/// Scans the stream recognizing only `q`, `Q`, `cm`, and `Tf` operators, skipping
/// all path, color, and text operators. Records the accumulated CTM and font state
/// at each position in `text_positions`.
///
/// This is much cheaper than full parsing. Numeric operands are tracked in a
/// rolling buffer so `cm` operands are always available when the operator is
/// encountered.
///
/// # Arguments
///
/// * `data` - Raw content stream bytes
/// * `text_positions` - Byte offsets of BT/Do operators to record state at
///
/// # Returns
///
/// One [`PrescanState`] per entry in `text_positions` (same order).
/// Returns `None` if the scan encounters unrecoverable problems.
/// How many `q` saves the prescan keeps. Each costs a state; a stream of
/// nothing but `q` would otherwise hold one for every byte pair.
const PRESCAN_MAX_SAVE_DEPTH: usize = 4096;

/// If `data[i..]` is a run of numbers whose operator does not read the
/// prescan's rolling buffer and does not change the CTM, text state, or
/// fill colour, the index just past that operator. Otherwise the index where
/// the run ends, as the error, and the caller parses the numbers up to there
/// the way it always has: asked again at each of them, the run would be
/// walked once for every number in it.
///
/// The number grammar matches the scan below: an optional sign or a leading
/// dot, then digits and dots only. An exponent is left for the caller, as
/// is any comment, string, or name between the numbers and the operator.
fn skip_inert_graphics_run(data: &[u8], mut i: usize) -> std::result::Result<usize, usize> {
    let len = data.len();
    let start = i;
    loop {
        while i < len && data[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            return Err(len);
        }
        let b = data[i];
        let is_num = b.is_ascii_digit()
            || b == b'+'
            || b == b'-'
            || (b == b'.' && i + 1 < len && data[i + 1].is_ascii_digit());
        if !is_num {
            break;
        }
        crate::utils::work_count::note();
        i += 1;
        while i < len && (data[i].is_ascii_digit() || data[i] == b'.') {
            i += 1;
        }
    }
    let op_start = i;
    if i == start || !data[i].is_ascii_alphabetic() {
        return Err(op_start);
    }
    i += 1;
    while i < len && (data[i].is_ascii_alphabetic() || data[i] == b'*') {
        i += 1;
    }
    // `g` / `rg` / `k` and `cm` / `Tf` / `Tc`… are absent: the prescan
    // records them. `q` / `Q` never reach here (they have no operands).
    let inert = matches!(
        &data[op_start..i],
        b"m" | b"l"
            | b"c"
            | b"v"
            | b"y"
            | b"h"
            | b"re"
            | b"S"
            | b"s"
            | b"f"
            | b"F"
            | b"n"
            | b"b"
            | b"B"
            | b"f*"
            | b"B*"
            | b"b*"
            | b"w"
            | b"J"
            | b"j"
            | b"M"
            | b"d"
            | b"i"
            | b"G"
            | b"RG"
            | b"K"
            | b"cs"
            | b"CS"
            | b"sc"
            | b"SC"
            | b"scn"
            | b"SCN"
            | b"ri"
            | b"sh"
    );
    if inert {
        Ok(i)
    } else {
        Err(op_start)
    }
}

fn forward_scan_ctm(data: &[u8], text_positions: &[usize]) -> Option<Vec<PrescanState>> {
    use crate::content::graphics_state::Matrix;

    if text_positions.is_empty() {
        return Some(Vec::new());
    }

    /// The longest name a PDF has (ISO 32000-1:2008 Annex C, Table C.1). Each
    /// region is given the font it inherits by name: a longer one for very many
    /// regions is left to the scan that reads the stream once.
    const LONGEST_NAME: usize = 127;
    let mut font: Option<(std::sync::Arc<str>, f32)> = None;
    type Saved = (Matrix, Option<(std::sync::Arc<str>, f32)>, PrescanTextState, PrescanRegion);
    let mut ctm_stack: Vec<Saved> = Vec::with_capacity(32);
    let mut clip: PrescanRegion = None;
    // `q`s past `PRESCAN_MAX_SAVE_DEPTH` whose `Q` has not come yet.
    let mut unsaved_depth: usize = 0;
    let mut ctm = Matrix::identity();
    let mut text_state = PrescanTextState::default();

    // Rolling buffer of recent numeric operands (for cm's 6 floats)
    let mut num_buf: [f32; 6] = [0.0; 6];
    let mut num_count: usize = 0;

    // Track last name operand for Tf (font name like /F1)
    let mut last_name: Option<String> = None;

    // Sort positions so we can walk forward and match them in order
    let mut sorted_positions: Vec<(usize, usize)> =
        text_positions.iter().copied().enumerate().collect();
    sorted_positions.sort_by_key(|&(_, pos)| pos);
    let mut next_tp_idx = 0;

    // Results in original order
    let mut results: Vec<PrescanState> = (0..text_positions.len())
        .map(|_| PrescanState {
            ctm: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            font: None,
            text: PrescanTextState::default(),
            clip: None,
        })
        .collect();

    let len = data.len();
    let mut i = 0;
    // Up to here each number is read: what follows them is no operator that
    // is skipped with its operands.
    let mut end_of_operands = 0;

    while i < len {
        // Record state at any text positions we've passed
        while next_tp_idx < sorted_positions.len() && sorted_positions[next_tp_idx].1 <= i {
            let (orig_idx, _) = sorted_positions[next_tp_idx];
            results[orig_idx] = PrescanState {
                ctm: (ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f),
                font: font.clone(),
                text: text_state,
                clip: clip.clone(),
            };
            next_tp_idx += 1;
        }

        if next_tp_idx >= sorted_positions.len() {
            break; // All text positions recorded
        }

        let b = data[i];

        // Skip whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Parse numeric tokens into the rolling buffer.
        // A figure form is megabytes of `c`/`m`/`f` whose numbers the CTM
        // scan would otherwise parse one by one, and the text those numbers
        // lead to is often at the end of the stream. Operators that only
        // clear the buffer and do not change the CTM, the text state, or
        // the fill colour are skipped as a run.
        if b.is_ascii_digit()
            || b == b'-'
            || b == b'+'
            || (b == b'.' && i + 1 < len && data[i + 1].is_ascii_digit())
        {
            if i >= end_of_operands {
                match skip_inert_graphics_run(data, i) {
                    Ok(end) => {
                        i = end;
                        num_count = 0;
                        continue;
                    },
                    Err(end) => end_of_operands = end,
                }
            }
            let start = i;
            i += 1;
            while i < len && (data[i].is_ascii_digit() || data[i] == b'.') {
                i += 1;
            }
            if let Some(val) = parse_number_bytes(&data[start..i]) {
                // Shift buffer left and append
                if num_count < 6 {
                    num_buf[num_count] = val;
                    num_count += 1;
                } else {
                    num_buf.rotate_left(1);
                    num_buf[5] = val;
                }
            }
            continue;
        }

        // Operator detection — only care about q, Q, cm
        if b.is_ascii_alphabetic() {
            let op_start = i;
            i += 1;
            while i < len
                && (data[i].is_ascii_alphabetic()
                    || data[i] == b'*'
                    || data[i] == b'\''
                    || data[i] == b'"')
            {
                i += 1;
            }
            let op = &data[op_start..i];

            match op {
                b"BI" => {
                    // Inline image (§8.9.7): `BI key/val pairs ID
                    // <binary data> EI`. The binary image bytes can
                    // contain stray q/Q/cm-shaped ASCII sequences
                    // that would corrupt the CTM stack if parsed as
                    // operators. Skip the whole block by scanning
                    // to the first whitespace-bounded `EI` (`EI`
                    // embedded inside the binary data is tolerated
                    // because the surrounding bytes are unlikely to
                    // be whitespace).
                    num_count = 0;
                    let mut j = i;
                    while j + 1 < len {
                        if data[j] == b'E' && data[j + 1] == b'I' {
                            let before_ok = j == 0 || data[j - 1].is_ascii_whitespace();
                            let after_ok = j + 2 >= len
                                || data[j + 2].is_ascii_whitespace()
                                || matches!(data[j + 2], b'(' | b'<' | b'[' | b'/' | b'%');
                            if before_ok && after_ok {
                                j += 2;
                                break;
                            }
                        }
                        j += 1;
                    }
                    i = j;
                    continue;
                },
                b"q" => {
                    // A stream can nest `q` far deeper than any page draws;
                    // past the cap only the depth is counted, so the matching
                    // `Q`s still pair up.
                    if ctm_stack.len() < PRESCAN_MAX_SAVE_DEPTH {
                        ctm_stack.push((ctm, font.clone(), text_state, clip.clone()));
                    } else {
                        unsaved_depth += 1;
                    }
                    num_count = 0;
                },
                b"Q" if unsaved_depth > 0 => {
                    unsaved_depth -= 1;
                    num_count = 0;
                },
                b"Q" => {
                    if let Some((saved_ctm, saved_font, saved_text, saved_clip)) = ctm_stack.pop() {
                        ctm = saved_ctm;
                        font = saved_font;
                        text_state = saved_text;
                        clip = saved_clip;
                    }
                    num_count = 0;
                },
                // A clip bounds the text drawn after it (§8.5.4): carried
                // to the regions it is in force at, with the CTM it was made
                // under applied.
                b"W" | b"W*" => {
                    let (built, ended) = clip_path_end(data, i);
                    if let Some(rects) = clip_path_start(data, op_start)
                        .filter(|_| ended.is_some())
                        .and_then(|start| PrescanClip::read(&data[start..built], &ctm))
                    {
                        clip = PrescanClip::intersect(&clip, rects);
                    }
                    i = ended.unwrap_or(built);
                    num_count = 0;
                },
                b"cm" => {
                    if num_count >= 6 {
                        let base = num_count - 6;
                        let new_ctm = Matrix {
                            a: num_buf[base],
                            b: num_buf[base + 1],
                            c: num_buf[base + 2],
                            d: num_buf[base + 3],
                            e: num_buf[base + 4],
                            f: num_buf[base + 5],
                        };
                        ctm = new_ctm.multiply(&ctm);
                    }
                    num_count = 0;
                },
                b"Tf" => {
                    // Font set: last_name has font name, last num has size
                    if num_count >= 1 {
                        let size = num_buf[num_count - 1];
                        if let Some(ref name) = last_name {
                            if name.len() > LONGEST_NAME {
                                return None;
                            }
                            font = Some((name.as_str().into(), size));
                        }
                    }
                    num_count = 0;
                    last_name = None;
                },
                // The text state parameters (§9.3.1) and the device fill
                // colours, which persist across BT/ET like the CTM and are
                // lost the same way when a region is wrapped. Each
                // takes its operands from the tail of the rolling buffer.
                b"Tc" if num_count >= 1 => {
                    text_state.char_space = Some(num_buf[num_count - 1]);
                    num_count = 0;
                },
                b"Tw" if num_count >= 1 => {
                    text_state.word_space = Some(num_buf[num_count - 1]);
                    num_count = 0;
                },
                b"Tz" if num_count >= 1 => {
                    text_state.hscale = Some(num_buf[num_count - 1]);
                    num_count = 0;
                },
                b"TL" if num_count >= 1 => {
                    text_state.leading = Some(num_buf[num_count - 1]);
                    num_count = 0;
                },
                // `tx ty TD` sets the leading to −ty as well (§9.4.2).
                b"TD" if num_count >= 2 => {
                    text_state.leading = Some(-num_buf[num_count - 1]);
                    num_count = 0;
                },
                b"Ts" if num_count >= 1 => {
                    text_state.rise = Some(num_buf[num_count - 1]);
                    num_count = 0;
                },
                b"Tr" if num_count >= 1 => {
                    let render = num_buf[num_count - 1];
                    if (0.0..=7.0).contains(&render) && render.fract() == 0.0 {
                        text_state.render = Some(render as u8);
                    }
                    num_count = 0;
                },
                b"g" if num_count >= 1 => {
                    text_state.fill = Some(PrescanFill::Gray(num_buf[num_count - 1]));
                    num_count = 0;
                },
                b"rg" if num_count >= 3 => {
                    let base = num_count - 3;
                    text_state.fill =
                        Some(PrescanFill::Rgb(num_buf[base], num_buf[base + 1], num_buf[base + 2]));
                    num_count = 0;
                },
                b"k" if num_count >= 4 => {
                    let base = num_count - 4;
                    text_state.fill = Some(PrescanFill::Cmyk(
                        num_buf[base],
                        num_buf[base + 1],
                        num_buf[base + 2],
                        num_buf[base + 3],
                    ));
                    num_count = 0;
                },
                _ => {
                    num_count = 0;
                },
            }
            continue;
        }

        // Skip string literals to avoid false matches
        if b == b'(' {
            i += 1;
            let mut depth = 1u32;
            while i < len && depth > 0 {
                match data[i] {
                    b'\\' => i += 1, // skip escaped char
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {},
                }
                i += 1;
            }
            num_count = 0;
            continue;
        }
        if b == b'<' {
            if i + 1 < len && data[i + 1] == b'<' {
                // Dict << >> — skip to matching >>
                i += 2;
                let mut depth = 1u32;
                while i + 1 < len && depth > 0 {
                    if data[i] == b'<' && data[i + 1] == b'<' {
                        depth += 1;
                        i += 2;
                    } else if data[i] == b'>' && data[i + 1] == b'>' {
                        depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            } else {
                // Hex string <...>
                i += 1;
                while i < len && data[i] != b'>' {
                    i += 1;
                }
                if i < len {
                    i += 1;
                }
            }
            num_count = 0;
            continue;
        }

        // Names (/Foo) — track for Tf font name
        if b == b'/' {
            let name_start = i + 1;
            i += 1;
            while i < len
                && !data[i].is_ascii_whitespace()
                && !matches!(
                    data[i],
                    b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
                )
            {
                i += 1;
            }
            last_name = Some(crate::lexer::decode_name_bytes(&data[name_start..i]));
            num_count = 0;
            continue;
        }
        if b == b'%' {
            // Comment — skip to end of line
            while i < len && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            continue;
        }

        i += 1;
    }

    // Record state for any remaining text positions
    while next_tp_idx < sorted_positions.len() {
        let (orig_idx, _) = sorted_positions[next_tp_idx];
        results[orig_idx] = PrescanState {
            ctm: (ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f),
            font: font.clone(),
            text: text_state,
            clip: clip.clone(),
        };
        next_tp_idx += 1;
    }

    Some(results)
}

/// Result of pre-scanning a content stream for text regions.
#[derive(Debug)]
enum PrescanResult {
    /// No text operators in the stream.
    Empty,
    /// Text regions found with complete CTM context from backward scan alone.
    Regions(Vec<(usize, usize)>),
    /// Text regions with graphics state from a forward CTM scan.
    ///
    /// Used when the backward scan hit the 4KB limit for at least one BT,
    /// meaning outer CTM context may be missing. Each region is paired with
    /// the full graphics state at its BT/Do position.
    RegionsWithCtm {
        regions: Vec<(usize, usize)>,
        /// One entry per region, in the same order as `regions`.
        region_states: Vec<PrescanState>,
    },
}

impl PrescanResult {
    /// Get the regions from any variant (for testing).
    #[cfg(test)]
    fn regions(&self) -> &[(usize, usize)] {
        match self {
            PrescanResult::Empty => &[],
            PrescanResult::Regions(r) => r,
            PrescanResult::RegionsWithCtm { regions, .. } => regions,
        }
    }
}

/// Whether a text-showing operator stands outside the text objects of `data`,
/// where it shall not (ISO 32000-1:2008 §9.4.3). `text_positions` are those of
/// `BT` and `Do`, `et_index` the ends of `ET` ([`et_ends`]).
fn shows_text_outside_text_objects(
    data: &[u8],
    text_positions: &[usize],
    et_index: &[usize],
) -> bool {
    let shows = |from: usize, to: usize| {
        crate::document::PdfDocument::has_text_showing_operator(&data[from..to])
    };
    let mut after_last = 0;
    for &position in text_positions {
        if data[position] != b'B' || position < after_last {
            continue;
        }
        if shows(after_last, position) {
            return true;
        }
        after_last = next_et_end(et_index, position + 2).unwrap_or(data.len());
    }
    shows(after_last, data.len())
}

/// SIMD-accelerated pre-scan to identify text-bearing regions in a content stream.
///
/// Finds BT/Do operators via memchr, then for each one determines the region
/// boundaries and required graphics state. When the backward scan can capture
/// all enclosing `q`/`cm` context within 4KB, returns [`PrescanResult::Regions`].
/// Otherwise, runs a lightweight forward CTM scan to capture the full graphics
/// state and returns [`PrescanResult::RegionsWithCtm`].
///
/// # Arguments
///
/// * `data` - Raw content stream bytes
///
/// # Returns
///
/// Returns `None` if the forward scan fails, or text is shown outside a text
/// object, signaling the caller to fall back to full stream parsing.
fn prescan_text_regions(data: &[u8]) -> Option<PrescanResult> {
    fn is_boundary(b: u8) -> bool {
        b.is_ascii_whitespace()
            || matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
    }

    let len = data.len();
    // Collect positions of BT and Do operators (text-bearing operators)
    let mut text_positions: Vec<usize> = Vec::new();
    let mut offset = 0;

    // Use memchr to find 'B' and 'D' candidates (SIMD-accelerated)
    loop {
        match memchr::memchr2(b'B', b'D', &data[offset..]) {
            None => break,
            Some(rel_pos) => {
                let pos = offset + rel_pos;
                offset = pos + 1;

                // Check for "BT" at boundary
                #[allow(clippy::if_same_then_else)]
                if data[pos] == b'B' && pos + 1 < len && data[pos + 1] == b'T' {
                    let before_ok = pos == 0 || is_boundary(data[pos - 1]);
                    let after_ok = pos + 2 >= len || is_boundary(data[pos + 2]);
                    if before_ok && after_ok {
                        text_positions.push(pos);
                    }
                }
                // Check for "Do" at boundary
                else if data[pos] == b'D' && pos + 1 < len && data[pos + 1] == b'o' {
                    let before_ok = pos == 0 || is_boundary(data[pos - 1]);
                    let after_ok = pos + 2 >= len || is_boundary(data[pos + 2]);
                    if before_ok && after_ok {
                        text_positions.push(pos);
                    }
                }
            },
        }
    }

    let et_index = et_ends(data);
    if shows_text_outside_text_objects(data, &text_positions, &et_index) {
        return None;
    }

    if text_positions.is_empty() {
        return Some(PrescanResult::Empty);
    }

    // `Do` dominating `BT` means chart/figure graphics whose regions would
    // merge across the whole stream, defeating the pre-scan. Give up and let
    // the caller parse the stream in full: the invocations cannot simply be
    // dropped, because a Form XObject is where a page's text lives whenever a
    // producer draws through re-used blocks — a CAD sheet keeps its schedules,
    // notes and title block there, and discarding those positions reports the
    // page as having no text regions at all.
    let bt_count = text_positions
        .iter()
        .filter(|&&p| p + 1 < len && data[p] == b'B')
        .count();
    let do_count = text_positions.len() - bt_count;
    if do_count > 50 && do_count > bt_count * 10 {
        return None;
    }

    // For each text position, scan backwards to find the nearest unmatched 'q'
    // to capture CTM state (cm operators between q and BT/Do).
    let mut regions: Vec<(usize, usize)> = Vec::new();
    let mut needs_forward_ctm = false;

    let starts = find_region_starts(data, &text_positions);
    for (&tp, &(region_start, hit_limit)) in text_positions.iter().zip(&starts) {
        // Region start: the nearest unmatched q before the text position.

        if hit_limit {
            needs_forward_ctm = true;
        }

        // Find region end: for BT, find matching ET; for Do, end after "Do"
        let region_end = if data[tp] == b'B' {
            // Find matching ET
            next_et_end(&et_index, tp + 2).unwrap_or(len)
        } else {
            // Do operator: include operands before and the operator itself
            tp + 2
        };

        let end = region_end.min(len);
        regions.push((region_start, end));
    }

    // Merge overlapping/adjacent regions
    if regions.is_empty() {
        return Some(PrescanResult::Empty);
    }

    if needs_forward_ctm {
        // At least one BT was too far from the start of the stream for the
        // backward scan to capture all enclosing CTM context. Run a lightweight
        // forward scan to get the full graphics state at each BT/Do position.
        //
        // Each region is extended back over a preceding BDC/BMC and forward
        // over the following EMC, so marked-content operators survive in
        // tagged PDFs. That extension makes the region start EARLIER than the
        // BT/Do it was found from, which constrains the injected state in two
        // ways — both of them defects when ignored, and both routinely hit by
        // CAD/plan-sheet streams, which are one long line of `cm`-scaled
        // marked-content blocks:
        //
        //  * The state must be the one in force at the REGION START, not at
        //    the BT. Anything between the two (typically `q`/`cm` inside the
        //    marked-content block) is replayed when the region is parsed, so
        //    taking the state at the BT applies those operators twice — an
        //    AutoCAD sheet drawn at `0.12` scale inside an `8.3333333` block
        //    lands its text ~69x off, outside the MediaBox, where the
        //    off-page filter then drops it.
        //
        //  * The extension must not swallow an unbalanced `Q`. The region is
        //    wrapped in SaveState/RestoreState, so a restore with no matching
        //    save inside the region pops THAT save and discards the injected
        //    state entirely. When the window carries one, keep the region
        //    starting at the BT/Do and give up the marked-content context
        //    rather than the geometry.
        let region_starts: Vec<usize> = text_positions
            .iter()
            .map(|&tp| {
                let mc = find_preceding_marked_content(data, tp);
                let start = if has_unbalanced_restore(data, mc, tp) {
                    tp
                } else {
                    mc
                };
                // A `Do` region must contain the XObject NAME as well as the
                // operator: `region_end` is `tp + 2`, which covers only the
                // `Do` token, so the operand can only come from the start. It
                // normally does, because the marked-content extension reaches
                // back past it — but a producer that emits `... cm /Fm0 Do Q`
                // with no enclosing BDC/BMC leaves `start == tp`, and the
                // region replays a bare `Do` with an empty operand stack. The
                // form is then never invoked and every glyph it draws is lost.
                // Widening to the operand costs nothing when the extension
                // already covered it.
                if data[tp] != b'B' && start >= tp {
                    find_name_operand_start(data, tp)
                } else {
                    start
                }
            })
            .collect();

        // The forward scan also tracks font state, so BT blocks that inherit
        // a font from a prior scope get the correct Tf injected.
        let states = forward_scan_ctm(data, &region_starts)?;

        let mut ctm_regions: Vec<(usize, usize)> = Vec::new();
        for (&tp, &region_start) in text_positions.iter().zip(&region_starts) {
            let region_end = if data[tp] == b'B' {
                let et_end = next_et_end(&et_index, tp + 2).unwrap_or(len);
                // The forward extension obeys the same rule as the backward
                // one: a `Q` before the `EMC` that closes a `q` from before
                // the region would restore a state the region never saved,
                // so the text that follows it in a merged region keeps the
                // inner `cm` and loses the outer one.
                // Only the lead-in before the BT (at most the backward
                // window) and the tail after the ET (at most the EMC search
                // window) are counted, so the check costs the same for every
                // BT however far away its ET is; `q`/`Q` are not allowed
                // between BT and ET.
                let emc_end = find_following_emc(data, et_end);
                let crosses = save_depth_after(data, region_start, tp, 0)
                    .and_then(|lead| save_depth_after(data, et_end, emc_end, lead))
                    .is_none();
                if crosses {
                    et_end
                } else {
                    emc_end
                }
            } else {
                tp + 2
            };
            ctm_regions.push((region_start, region_end.min(len)));
        }

        // Merge overlapping regions and track which state goes with each.
        let mut indexed: Vec<((usize, usize), PrescanState)> =
            ctm_regions.into_iter().zip(states).collect();
        indexed.sort_by_key(|&(r, _)| r.0);

        let mut merged: Vec<(usize, usize)> = Vec::new();
        let mut merged_states: Vec<PrescanState> = Vec::new();

        for (r, state) in indexed {
            if let Some(last) = merged.last_mut() {
                if r.0 <= last.1 {
                    last.1 = last.1.max(r.1);
                    continue; // Merged — keep the state from the first region
                }
            }
            merged.push(r);
            merged_states.push(state);
        }

        return Some(PrescanResult::RegionsWithCtm {
            regions: merged,
            region_states: merged_states,
        });
    }

    regions.sort_unstable_by_key(|r| r.0);
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for r in regions {
        if let Some(last) = merged.last_mut() {
            if r.0 <= last.1 {
                last.1 = last.1.max(r.1);
                continue;
            }
        }
        merged.push(r);
    }

    Some(PrescanResult::Regions(merged))
}

/// Scan backwards from `pos` to find the start of the graphics state context.
///
/// Looks for the nearest unmatched `q` operator within a 4KB window,
/// handling nested `q`/`Q` pairs.
///
/// # Arguments
///
/// * `data` - Full content stream bytes
/// * `pos` - Byte offset to scan backwards from (typically a BT/Do position)
///
/// # Returns
///
/// `(offset, hit_limit)` where `offset` is the position of the nearest
/// unmatched `q` (or `pos` if none found), and `hit_limit` is true if the
/// 4KB scan window didn't reach the beginning of the data. When `hit_limit`
/// is true, there may be additional enclosing `q`/`cm` operators beyond
/// the window that affect the CTM.
/// What a backward scan from `pos` toward the window start `window` saw,
/// stopping at `stop` (`window <= stop <= pos`): the nearest unmatched `q`,
/// the `Q`s left unmatched when it stopped, and the latest `cm` outside any
/// bracket it walked over.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BackScan {
    unmatched_q: Option<usize>,
    open_restores: i32,
    latest_cm: Option<usize>,
}

/// The backward scan of [`find_region_start`], over `data[stop..pos]`, with
/// operator boundaries judged as in the window `data[window..pos]`.
#[cfg(test)]
fn scan_back(data: &[u8], window: usize, pos: usize, stop: usize) -> BackScan {
    let region = &data[window..pos];
    // The byte before the window, for the boundary test of an operator that
    // starts at the window's first byte: the window is a limit on how far to
    // look, not an operator boundary.
    let before_window = window.checked_sub(1).map(|i| data[i]);
    let mut q_depth: i32 = 0;
    let mut latest_cm = None;
    let mut i = region.len();
    while i > stop - window {
        i -= 1;
        let b = region[i];

        // Look for 'q' or 'Q' at operator boundaries
        if b == b'q' || b == b'Q' {
            let abs_pos = window + i;
            // Verify it's a standalone operator (boundary check)
            let prev = if i == 0 {
                before_window
            } else {
                Some(region[i - 1])
            };
            let before_ok =
                prev.is_none_or(|p| p.is_ascii_whitespace() || matches!(p, b')' | b'>' | b']'));
            let after_ok = i + 1 >= region.len() || {
                let next = region[i + 1];
                next.is_ascii_whitespace()
                    || matches!(next, b'(' | b'<' | b'[' | b'/' | b'%')
                    || next.is_ascii_digit()
                    || next == b'-'
                    || next == b'.'
            };

            if before_ok && after_ok {
                if b == b'Q' {
                    q_depth += 1;
                } else if q_depth > 0 {
                    q_depth -= 1;
                } else {
                    // Unmatched q — this is the region start
                    return BackScan {
                        unmatched_q: Some(abs_pos),
                        open_restores: 0,
                        latest_cm,
                    };
                }
            }
        } else if b == b'm' && i > 0 && region[i - 1] == b'c' && q_depth == 0 {
            // A standalone 'cm' operator (2-byte token) at q_depth == 0 —
            // not nested inside an already-matched (skipped-over) q/Q pair.
            let tok_start = i - 1;
            let prev = if tok_start == 0 {
                before_window
            } else {
                Some(region[tok_start - 1])
            };
            let before_ok =
                prev.is_none_or(|p| p.is_ascii_whitespace() || matches!(p, b')' | b'>' | b']'));
            let after_ok = i + 1 >= region.len() || {
                let next = region[i + 1];
                next.is_ascii_whitespace() || next == b'%'
            };
            if before_ok && after_ok && latest_cm.is_none() {
                latest_cm = Some(window + tok_start);
            }
        }
    }
    BackScan {
        unmatched_q: None,
        open_restores: q_depth,
        latest_cm,
    }
}

/// How far back from a text position the region-start scan looks.
const REGION_START_WINDOW: usize = 4096;

/// The region start of one position, scanned on its own: the reference
/// [`find_region_starts`] is held to.
#[cfg(test)]
fn find_region_start(data: &[u8], pos: usize) -> (usize, bool) {
    // Simple backward scan: find the nearest unmatched 'q' or the beginning
    // of data, looking back at most `REGION_START_WINDOW` bytes.
    //
    // A `cm` operator encountered while `q_depth == 0` sits outside any
    // enclosing `q`/`Q` bracket this scan can see — a common CAD-exporter
    // pattern is a single top-level `cm` right at the start of the stream
    // (no `q` at all) establishing a scale/offset for everything after it.
    // Tracking only `q`/`Q`, the scan would report `pos` (nothing found)
    // and, if it also reached byte 0, no limit — silently discarding that
    // transform.
    let window = pos.saturating_sub(REGION_START_WINDOW);
    let scan = scan_back(data, window, pos, window);
    // We can only guarantee complete CTM context if we scanned all the way
    // to the beginning of the data. Even if we found an unmatched 'q' within
    // the window, there may be additional enclosing q/cm operators before it
    // that establish scaling transforms we're missing. A top-level `cm`
    // visible in the scanned window but outside any `q`/`Q` this function
    // tracks needs the same fallback, even when the scan reached byte 0.
    let hit_limit = window > 0 || scan.latest_cm.is_some();
    (scan.unmatched_q.unwrap_or(pos), hit_limit)
}

/// [`find_region_start`] for every position of `positions` (ascending), in
/// one pass over the stream.
///
/// Scanning back from every position read each byte once per position whose
/// window covered it, so a stream with a text operator every few bytes cost
/// the window times its length. Walking forward instead, a stack of the
/// `q`s still open (each with the latest `cm` seen while it was the
/// innermost) answers each position at once: the innermost open `q` is the
/// one the backward scan stops at, provided it lies inside the position's
/// window, and a `cm` outside any bracket the backward scan would walk over
/// is the innermost frame's latest one, again inside the window. Operators
/// are recognised by the same boundary tests, so the answers are the
/// backward scan's.
fn find_region_starts(data: &[u8], positions: &[usize]) -> Vec<(usize, bool)> {
    let before_ok = |i: usize| {
        i == 0 || {
            let p = data[i - 1];
            p.is_ascii_whitespace() || matches!(p, b')' | b'>' | b']')
        }
    };
    // (q position, latest cm in this frame); frame 0 is the stream's own.
    let mut frames: Vec<(Option<usize>, Option<usize>)> = vec![(None, None)];
    let mut out = Vec::with_capacity(positions.len());
    let mut i = 0usize;
    for &pos in positions {
        // Every operator ending before `pos` is in the stack.
        while i < pos {
            let b = data[i];
            if (b == b'q' || b == b'Q') && before_ok(i) {
                // The backward scan judges the byte after against the end of
                // its region, `pos`; one at `pos - 1` cannot be an operator,
                // as a text position follows a delimiter.
                let after_ok = i + 1 >= pos || {
                    let next = data[i + 1];
                    next.is_ascii_whitespace()
                        || matches!(next, b'(' | b'<' | b'[' | b'/' | b'%')
                        || next.is_ascii_digit()
                        || next == b'-'
                        || next == b'.'
                };
                if after_ok {
                    if b == b'q' {
                        frames.push((Some(i), None));
                    } else if frames.len() > 1 {
                        frames.pop();
                    } else if let Some(stream) = frames.first_mut() {
                        // A `Q` with nothing open to restore: looking back
                        // from later, every `cm` before it lies inside a
                        // bracket it would close.
                        stream.1 = None;
                    }
                }
            } else if b == b'm' && i > 0 && data[i - 1] == b'c' && before_ok(i - 1) {
                let after_ok = i + 1 >= pos || {
                    let next = data[i + 1];
                    next.is_ascii_whitespace() || next == b'%'
                };
                if after_ok {
                    if let Some(top) = frames.last_mut() {
                        top.1 = Some(i - 1);
                    }
                }
            }
            i += 1;
        }
        let window = pos.saturating_sub(REGION_START_WINDOW);
        let (q, cm) = *frames.last().expect("the stream's own frame");
        let start = q.filter(|&q| q >= window);
        let saw_cm = cm.is_some_and(|c| c >= window);
        out.push((start.unwrap_or(pos), window > 0 || saw_cm));
    }
    out
}

/// Scan backward from `pos` to find any immediately preceding BDC/BMC operator.
/// Returns the position of the BDC/BMC if found within 256 bytes, otherwise `pos`.
fn find_preceding_marked_content(data: &[u8], pos: usize) -> usize {
    let scan_start = pos.saturating_sub(256);
    let mut i = pos;
    while i > scan_start {
        i -= 1;
        // Look for 'C' which ends BDC or BMC
        if data[i] == b'C'
            && i >= 2
            && data[i - 2] == b'B'
            && (data[i - 1] == b'D' || data[i - 1] == b'M')
        {
            let op_start = i - 2;
            // Verify operator boundary
            let before_ok = op_start == 0 || !data[op_start - 1].is_ascii_alphanumeric();
            let after_ok = i + 1 >= data.len() || !data[i + 1].is_ascii_alphanumeric();
            if before_ok && after_ok {
                // For BDC, scan further back to include the tag and properties dict
                // e.g., "/Span << /MCID 0 >> BDC"
                // Find the start of the line/command
                let mut line_start = op_start;
                while line_start > scan_start
                    && data[line_start - 1] != b'\n'
                    && data[line_start - 1] != b'\r'
                {
                    line_start -= 1;
                }
                let found_line_break = line_start > scan_start
                    || (line_start == 0)
                    || matches!(data[line_start - 1], b'\n' | b'\r');
                if found_line_break {
                    return line_start;
                }
                // No line break within the window: a stream written on one
                // line. `scan_start` is then an arbitrary byte, often inside a
                // number or a name, and a region starting there reads that
                // token cut in two. Start at the operands instead: `/Tag BMC`,
                // `/Tag <<…>> BDC` or `/Tag /Name BDC` (ISO 32000-1:2008
                // §14.6), whose tag's `/` is a token boundary. When they can't
                // be read back within the window, the region starts at `pos`,
                // so a malformed stream can't widen it.
                return marked_content_operands_start(
                    data,
                    op_start,
                    data[i - 1] == b'D',
                    scan_start,
                )
                .unwrap_or(pos);
            }
        }
    }
    pos
}

/// Start of the operands of the marked-content operator at `op_start`: the
/// `/` of its tag, preceded for `BDC` by the property list, an inline
/// dictionary `<<…>>` (nested dictionaries allowed) or a `/Name` of the
/// page's `/Properties`. `None` when the tokens before `op_start` are not
/// those operands, or reach back past `floor`.
fn marked_content_operands_start(
    data: &[u8],
    op_start: usize,
    has_properties: bool,
    floor: usize,
) -> Option<usize> {
    fn is_regular(b: u8) -> bool {
        !b.is_ascii_whitespace()
            && !matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
    }
    let skip_ws = |mut i: usize| {
        while i > floor && data[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        i
    };
    // One `/Name` token ending at `end`: the index of its `/`.
    let name_start = |end: usize| {
        let mut i = end;
        while i > floor && is_regular(data[i - 1]) {
            i -= 1;
        }
        (i > floor && i < end && data[i - 1] == b'/').then(|| i - 1)
    };
    let mut i = skip_ws(op_start);
    if has_properties {
        if i >= floor + 2 && data[i - 1] == b'>' && data[i - 2] == b'>' {
            // An inline dictionary: walk back to its matching `<<`.
            let mut depth = 0usize;
            let mut j = i;
            loop {
                if j < floor + 2 {
                    return None;
                }
                if data[j - 1] == b'>' && data[j - 2] == b'>' {
                    depth += 1;
                    j -= 2;
                } else if data[j - 1] == b'<' && data[j - 2] == b'<' {
                    depth -= 1;
                    j -= 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    j -= 1;
                }
            }
            i = skip_ws(j);
        } else {
            i = skip_ws(name_start(i)?);
        }
    }
    name_start(i)
}

/// Start of the `/Name` operand immediately preceding the operator at `pos`.
///
/// Walks back over inter-token whitespace and then over one regular-character
/// run to the `/` before it, which ends the token before as any delimiter does
/// (§7.2.2). Falls back to `pos` when the preceding token is not a name, so a
/// malformed stream cannot widen a region arbitrarily.
fn find_name_operand_start(data: &[u8], pos: usize) -> usize {
    fn is_regular(b: u8) -> bool {
        !b.is_ascii_whitespace()
            && !matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
    }
    let mut i = pos;
    while i > 0 && data[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    while i > 0 && is_regular(data[i - 1]) {
        i -= 1;
    }
    if i > 0 && data[i - 1] == b'/' {
        i - 1
    } else {
        pos
    }
}

/// Whether `data[start..end]` contains a `Q` with no matching `q` before it.
///
/// Such a restore would pop the SaveState that wraps an injected pre-scan
/// region, so a region containing one cannot carry injected graphics state.
/// Errs toward `true`: a `q`/`Q` appearing inside a string operand is counted
/// as an operator, which at worst costs the region its marked-content context.
fn has_unbalanced_restore(data: &[u8], start: usize, end: usize) -> bool {
    save_depth_after(data, start, end, 0).is_none()
}

/// The `q` nesting depth after `data[start..end]`, entered at `depth`, or
/// `None` once a `Q` would take it below zero. Counts operators by their
/// delimiters alone, with the bias [`has_unbalanced_restore`] describes.
fn save_depth_after(data: &[u8], start: usize, end: usize, mut depth: i32) -> Option<i32> {
    fn is_delim(b: u8) -> bool {
        b.is_ascii_whitespace()
            || matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
    }
    let end = end.min(data.len());
    for i in start.min(end)..end {
        if !matches!(data[i], b'q' | b'Q') {
            continue;
        }
        let before_ok = i == 0 || is_delim(data[i - 1]);
        let after_ok = i + 1 >= data.len() || is_delim(data[i + 1]);
        if !before_ok || !after_ok {
            continue;
        }
        if data[i] == b'q' {
            depth += 1;
        } else {
            depth -= 1;
            if depth < 0 {
                return None;
            }
        }
    }
    Some(depth)
}

/// Scan forward from `pos` to find any immediately following EMC operator.
/// Returns the position after the EMC if found within 256 bytes, otherwise `pos`.
fn find_following_emc(data: &[u8], pos: usize) -> usize {
    let scan_end = (pos + 256).min(data.len());
    let mut i = pos;
    while i + 2 < scan_end {
        if data[i] == b'E' && data[i + 1] == b'M' && data[i + 2] == b'C' {
            let before_ok = i == 0 || data[i - 1].is_ascii_whitespace();
            let after_ok = i + 3 >= data.len() || data[i + 3].is_ascii_whitespace();
            if before_ok && after_ok {
                return i + 3;
            }
        }
        i += 1;
    }
    pos
}

/// Every `ET` in `data`, as the position after it, in order: each `BT`'s
/// matching `ET` is then a binary search. Searching forward from every `BT`
/// instead scanned the rest of the stream once per `BT` that had none.
fn et_ends(data: &[u8]) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut from = 0;
    while let Some(end) = find_matching_et(data, from) {
        ends.push(end);
        from = end - 1;
    }
    ends
}

/// The position after the first `ET` at or after `start`, from [`et_ends`].
fn next_et_end(ends: &[usize], start: usize) -> Option<usize> {
    ends.get(ends.partition_point(|&end| end - 2 < start))
        .copied()
}

/// Find the position after matching "ET" for a BT starting at `start`.
fn find_matching_et(data: &[u8], start: usize) -> Option<usize> {
    let mut offset = start;
    let len = data.len();
    // Use memchr to find 'E' candidates
    loop {
        let rel = memchr::memchr(b'E', &data[offset..])?;
        let pos = offset + rel;
        offset = pos + 1;
        if pos + 1 < len && data[pos + 1] == b'T' {
            let before_ok = pos == 0
                || data[pos - 1].is_ascii_whitespace()
                || matches!(data[pos - 1], b')' | b'>' | b']' | b'}' | b'/' | b'%');
            let after_ok = pos + 2 >= len || {
                let next = data[pos + 2];
                next.is_ascii_whitespace() || matches!(next, b'(' | b'<' | b'[' | b'/' | b'%')
            };
            if before_ok && after_ok {
                return Some(pos + 2);
            }
        }
    }
}

/// Streams longer than this are prescanned for their text regions by
/// [`parse_and_execute_text_only`].
const TEXT_PRESCAN_MIN_BYTES: usize = 256 * 1024;

/// Streaming text-only parser: parse operators and call handler immediately.
///
/// Each operator is passed to `handler` as soon as it's parsed, eliminating the
/// intermediate operator vector (which can be 16MB+ for graphics-heavy pages).
///
/// Not equivalent to [`parse_content_stream_text_only`]: for streams over 256KB
/// this parser prescans for text regions and reconstructs the graphics state
/// around each one by injecting synthetic `q`/`cm`/`Tf`/`Q` operators, while the
/// vec-building parser walks the whole stream sequentially. The two can emit the
/// same text operators and still leave the handler with a different CTM, and
/// they truncate differently on hostile bytes between text regions. Extraction
/// must route every mode through this parser (see
/// `TextExtractor::run_content_stream`).
pub fn parse_and_execute_text_only<F>(data: &[u8], mut handler: F) -> Result<()>
where
    F: FnMut(Operator) -> Result<()>,
{
    // Stop where the renderer stops (see `operator_cap_cut`).
    let data = match operator_cap_cut(data) {
        Some(cut) => {
            push_operator_cap_warning();
            &data[..cut]
        },
        None => data,
    };
    // For large streams (>256KB), use SIMD pre-scan to identify text regions.
    // This avoids byte-by-byte scanning of megabytes of path/color operators.
    if data.len() > TEXT_PRESCAN_MIN_BYTES {
        if let Some(result) = prescan_text_regions(data) {
            match result {
                PrescanResult::Empty => return Ok(()),
                PrescanResult::Regions(regions) => {
                    for (start, end) in &regions {
                        parse_region_balanced(&data[*start..*end], &mut handler, false)?;
                    }
                    return Ok(());
                },
                PrescanResult::RegionsWithCtm {
                    regions,
                    region_states,
                } => {
                    // Inject the correct graphics state before each BT region.
                    // Each region is wrapped in SaveState/RestoreState so state
                    // from one region doesn't leak into the next.
                    let mut clips = ClipInjection::new(effective_max_operators());
                    for (i, (start, end)) in regions.iter().enumerate() {
                        let state = &region_states[i];
                        let (a, b, c, d, e, f) = state.ctm;
                        handler(Operator::SaveState)?;
                        // The region the clips leave visible, in the stream's
                        // own space, before the region's CTM is put in force.
                        for op in clips.operators(&state.clip) {
                            handler(op)?;
                        }
                        handler(Operator::Cm { a, b, c, d, e, f })?;
                        // Inject font state if the forward scan tracked one.
                        // This handles BT blocks that inherit Tf from a prior
                        // scope instead of setting their own.
                        if let Some((ref font_name, font_size)) = state.font {
                            handler(Operator::Tf {
                                font: font_name.to_string(),
                                size: font_size,
                            })?;
                        }
                        // And the text state and fill colour in force there:
                        // graphics state a prior region set and the wrap
                        // below would otherwise have thrown away.
                        for op in state.text.operators() {
                            handler(op)?;
                        }
                        parse_region_balanced(&data[*start..*end], &mut handler, true)?;
                        handler(Operator::RestoreState)?;
                    }
                    return Ok(());
                },
            }
        }
        // Fallback: pre-scan inconclusive, use full scan below
    }

    let mut input = data;
    let mut inside_text = false;
    let mut op_count: usize = 0;

    while !input.is_empty() {
        // Skip leading white space and comments (§7.2.3) — both fast parser
        // and scan_graphics also handle them, but this covers the initial
        // entry and error recovery paths without nom overhead.
        input = skip_ws_and_comments(input);
        if input.is_empty() {
            break;
        }

        if op_count >= effective_max_operators() {
            push_operator_cap_warning();
            break;
        }

        if inside_text {
            // Try fast path first (3-5x faster for common text operators)
            if let Some((rest, op)) = parse_text_operator_fast(input) {
                if matches!(op, Operator::EndText) {
                    inside_text = false;
                }
                handler(op)?;
                op_count += 1;
                input = rest;
            } else {
                // Fall back to generic nom-based parser
                match parse_operator_with_operands(input) {
                    Ok((rest, op)) => {
                        if matches!(op, Operator::EndText) {
                            inside_text = false;
                        }
                        handler(op)?;
                        op_count += 1;
                        input = rest;
                    },
                    Err(e) => {
                        if operands_ran_to_end(&e) {
                            break;
                        }
                        if input.len() > 1 {
                            input = resume_after_failed_parse(input, &e);
                        } else {
                            break;
                        }
                    },
                }
            }
        } else {
            match scan_graphics_region(input) {
                ScanResult::EndOfData => break,
                ScanResult::FoundBT { rest } => {
                    handler(Operator::BeginText)?;
                    op_count += 1;
                    input = rest;
                    inside_text = true;
                },
                ScanResult::InlineImage { rest } => match skip_inline_image(rest) {
                    Ok((rest2, ())) => input = rest2,
                    Err(_) => input = rest,
                },
                ScanResult::NeedFullParse {
                    operand_start,
                    after_op,
                } => match parse_operator_with_operands(operand_start) {
                    Ok((rest2, op)) => {
                        handler(op)?;
                        op_count += 1;
                        input = rest2;
                    },
                    Err(_) => {
                        note_content_left_unread();
                        input = after_op;
                    },
                },
                ScanResult::DeferredThenText {
                    deferred_start,
                    trigger_start,
                } => {
                    let mut remaining = deferred_start;
                    while remaining.len() > trigger_start.len() {
                        match parse_operator_with_operands(remaining) {
                            Ok((rest2, op)) => {
                                handler(op)?;
                                op_count += 1;
                                remaining = rest2;
                            },
                            Err(e) => {
                                if operands_ran_to_end(&e) {
                                    break;
                                }
                                if remaining.len() > 1 {
                                    remaining = resume_after_failed_parse(remaining, &e);
                                } else {
                                    break;
                                }
                            },
                        }
                    }
                    input = trigger_start;
                },
                ScanResult::SimpleOp { op, rest } => {
                    handler(op)?;
                    op_count += 1;
                    input = rest;
                },
                ScanResult::ClipPath { path, rest } => {
                    emit_clip_path(path, &mut handler)?;
                    op_count += 1;
                    input = rest;
                },
            }
        }
    }

    Ok(())
}

/// Parse a sub-region of a content stream for text operators.
/// Used by the pre-scan path to parse only identified text-bearing regions.
///
/// Each region is bracketed in `SaveState`/`RestoreState` by the caller, and
/// CTM/font state is injected fresh per region — but the marked-content
/// stack gets no such treatment, and a scope this region *opens* (BDC/BMC)
/// without also *closing* (EMC) before the region ends would otherwise leak
/// into every subsequent region indefinitely. A scope that suppresses
/// content (an excluded optional-content layer) would then discard all the
/// remaining text on the page. Tracks this region's own
/// BDC/BMC vs EMC balance and emits synthetic `EndMarkedContent` operators
/// for anything still open when the region ends — closing only what THIS
/// region itself opened, never touching scopes open when it started (the
/// safer half of a full cross-region marked-content-state carry, which
/// isn't needed for the reported failure mode: it can only ever end scopes
/// this region opened, never fabricate a scope's original tag/properties).
/// [`parse_region_text_only`] with the region's `q`/`Q` balanced.
///
/// A pre-scanned region is a slice of the stream: it starts at the nearest
/// unmatched `q` before a `BT` and ends at the matching `ET`, so the `Q` that
/// closes that `q` can lie outside it, and a `Q` inside it can close a `q` the
/// region never ran. Executing the slice as-is left the first kind open — a
/// figure that brackets its whole stream in one `q` left the reader a level
/// deep for everything after it — and let the second pop a state the
/// region did not push. So a `Q` with no `q` of its own in the region is
/// dropped, and the region ends by closing the `q`s it left open, which is
/// where the skipped graphics would have closed them.
fn parse_region_balanced<F>(data: &[u8], handler: &mut F, bracketed: bool) -> Result<()>
where
    F: FnMut(Operator) -> Result<()>,
{
    let mut open: usize = 0;
    {
        let mut balanced = |op: Operator| -> Result<()> {
            match op {
                Operator::SaveState => {
                    open += 1;
                    handler(op)
                },
                Operator::RestoreState if open == 0 => Ok(()),
                Operator::RestoreState => {
                    open -= 1;
                    handler(op)
                },
                op => handler(op),
            }
        };
        parse_region_text_only(data, &mut balanced, bracketed)?;
    }
    for _ in 0..open {
        handler(Operator::RestoreState)?;
    }
    Ok(())
}

fn parse_region_text_only<F>(data: &[u8], handler: &mut F, bracketed: bool) -> Result<()>
where
    F: FnMut(Operator) -> Result<()>,
{
    let mut input = data;
    let mut inside_text = false;
    let mut op_count: usize = 0;
    // The region may begin inside an operand that is whole; what is read of that
    // one is no loss.
    let has_begun = std::cell::Cell::new(false);
    let mut mc_depth: u32 = 0;
    let mut q_depth: u32 = 0;
    let mut call = |op: Operator, handler: &mut F| -> Result<()> {
        if !matches!(op, Operator::Other { .. }) {
            has_begun.set(true);
        }
        match &op {
            Operator::BeginMarkedContent { .. } | Operator::BeginMarkedContentDict { .. } => {
                mc_depth += 1;
            },
            Operator::EndMarkedContent => {
                mc_depth = mc_depth.saturating_sub(1);
            },
            Operator::SaveState if bracketed => {
                q_depth += 1;
            },
            Operator::RestoreState if bracketed => {
                if q_depth == 0 {
                    // A `Q` whose `q` lies OUTSIDE this region. The caller
                    // wrapped the region in its own SaveState/RestoreState so
                    // that one region's state cannot leak into the next;
                    // forwarding this would pop that injected save instead,
                    // and every later region would then inherit this region's
                    // CTM. The `q` it was meant to match was never replayed,
                    // so there is nothing here for it to close: drop it.
                    return Ok(());
                }
                q_depth -= 1;
            },
            _ => {},
        }
        handler(op)
    };

    while !input.is_empty() {
        while !input.is_empty() && input[0].is_ascii_whitespace() {
            input = &input[1..];
        }
        if input.is_empty() {
            break;
        }

        if op_count >= effective_max_operators() {
            break;
        }

        if inside_text {
            if let Some((rest, op)) = parse_text_operator_fast(input) {
                if matches!(op, Operator::EndText) {
                    inside_text = false;
                }
                call(op, handler)?;
                op_count += 1;
                input = rest;
            } else {
                match parse_operator_with_operands(input) {
                    Ok((rest, op)) => {
                        if matches!(op, Operator::EndText) {
                            inside_text = false;
                        }
                        call(op, handler)?;
                        op_count += 1;
                        input = rest;
                    },
                    Err(e) => {
                        if operands_ran_to_end(&e) {
                            break;
                        }
                        if input.len() > 1 {
                            input = resume_after_failed_parse(input, &e);
                        } else {
                            break;
                        }
                    },
                }
            }
        } else {
            match scan_graphics_region(input) {
                ScanResult::EndOfData => break,
                ScanResult::FoundBT { rest } => {
                    call(Operator::BeginText, handler)?;
                    op_count += 1;
                    input = rest;
                    inside_text = true;
                },
                ScanResult::InlineImage { rest } => match skip_inline_image(rest) {
                    Ok((rest2, ())) => input = rest2,
                    Err(_) => input = rest,
                },
                ScanResult::NeedFullParse {
                    operand_start,
                    after_op,
                } => match parse_operator_with_operands(operand_start) {
                    Ok((rest2, op)) => {
                        call(op, handler)?;
                        op_count += 1;
                        input = rest2;
                    },
                    Err(_) => {
                        if has_begun.get() {
                            note_content_left_unread();
                        }
                        input = after_op;
                    },
                },
                ScanResult::DeferredThenText {
                    deferred_start,
                    trigger_start,
                } => {
                    let mut remaining = deferred_start;
                    while remaining.len() > trigger_start.len() {
                        match parse_operator_with_operands(remaining) {
                            Ok((rest2, op)) => {
                                call(op, handler)?;
                                op_count += 1;
                                remaining = rest2;
                            },
                            Err(e) => {
                                if operands_ran_to_end(&e) {
                                    break;
                                }
                                if remaining.len() > 1 {
                                    remaining = resume_after_failed_parse(remaining, &e);
                                } else {
                                    break;
                                }
                            },
                        }
                    }
                    input = trigger_start;
                },
                ScanResult::SimpleOp { op, rest } => {
                    call(op, handler)?;
                    op_count += 1;
                    input = rest;
                },
                ScanResult::ClipPath { path, rest } => {
                    emit_clip_path(path, &mut |op| call(op, handler))?;
                    op_count += 1;
                    input = rest;
                },
            }
        }
    }

    // Balance any marked-content scope this region opened but did not
    // close (BDC/BMC with no matching EMC before the region ended) — see
    // the function doc comment. Closing only what this region itself
    // opened is always safe: it never affects a scope that was already
    // open when the region started.
    for _ in 0..mc_depth {
        handler(Operator::EndMarkedContent)?;
    }

    // Balance any `q` this region opened but did not close, for the same
    // reason: an unclosed save would still be on the stack when the caller
    // emits its RestoreState, so the caller would pop the region's `q` rather
    // than its own and the region's CTM would leak into every region after it.
    for _ in 0..q_depth {
        handler(Operator::RestoreState)?;
    }

    Ok(())
}

/// Image-only content stream parser: skips BT/ET text blocks entirely.
///
/// Only fully parses operators relevant to image extraction:
/// `cm`, `q`, `Q`, `Do`, `BI`/`ID`/`EI` (inline images).
/// All text and graphics drawing operators are skipped.
pub fn parse_content_stream_images_only(data: &[u8]) -> Result<Vec<Operator>> {
    let mut operators = Vec::with_capacity(256);
    let mut input = data;
    let mut inside_text = false;
    // The input length left when a scan for `ET` found none: no later `BT`
    // can find one either, so it is read past without scanning again, which
    // keeps a run of unended `BT`s linear rather than quadratic.
    let mut no_et_within: Option<usize> = None;

    while !input.is_empty() {
        // §7.2.3 — see `skip_ws_and_comments`.
        input = skip_ws_and_comments(input);
        if input.is_empty() {
            break;
        }

        if operators.len() >= effective_max_operators() {
            break;
        }

        if inside_text {
            // Inside BT/ET: skip everything until ET
            if no_et_within.is_none_or(|left| input.len() > left) {
                if let Some(rest) = scan_to_et(input) {
                    input = rest;
                } else {
                    report_unended_text_object();
                    no_et_within = Some(input.len());
                }
            }
            inside_text = false;
        } else {
            // Outside BT/ET: use scan_graphics_region but handle differently
            match scan_graphics_region(input) {
                ScanResult::EndOfData => break,
                ScanResult::FoundBT { rest } => {
                    // Skip the text block instead of parsing it
                    input = rest;
                    inside_text = true;
                },
                ScanResult::InlineImage { rest } => match parse_inline_image(rest) {
                    Ok((rest2, op)) => {
                        operators.push(op);
                        input = rest2;
                    },
                    Err(_) => input = rest,
                },
                ScanResult::NeedFullParse {
                    operand_start,
                    after_op,
                } => match parse_operator_with_operands(operand_start) {
                    Ok((rest2, op)) => {
                        operators.push(op);
                        input = rest2;
                    },
                    Err(_) => input = after_op,
                },
                ScanResult::DeferredThenText {
                    deferred_start,
                    trigger_start,
                } => {
                    let mut remaining = deferred_start;
                    while remaining.len() > trigger_start.len() {
                        match parse_operator_with_operands(remaining) {
                            Ok((rest2, op)) => {
                                operators.push(op);
                                remaining = rest2;
                            },
                            Err(e) => {
                                if operands_ran_to_end(&e) {
                                    break;
                                }
                                if remaining.len() > 1 {
                                    remaining = resume_after_failed_parse(remaining, &e);
                                } else {
                                    break;
                                }
                            },
                        }
                    }
                    input = trigger_start;
                },
                ScanResult::SimpleOp { op, rest } => {
                    operators.push(op);
                    input = rest;
                },
                // A clip bounds no image this reader lists.
                ScanResult::ClipPath { rest, .. } => input = rest,
            }
        }
    }

    Ok(operators)
}

/// Whether `token` is an operator that sets a colour or a line parameter of
/// the graphics state, which the path reader acts on wherever it is written.
fn is_path_state_operator(token: &[u8]) -> bool {
    matches!(
        token,
        b"g" | b"G"
            | b"rg"
            | b"RG"
            | b"k"
            | b"K"
            | b"cs"
            | b"CS"
            | b"sc"
            | b"SC"
            | b"scn"
            | b"SCN"
            | b"gs"
            | b"w"
            | b"J"
            | b"j"
            | b"M"
            | b"d"
    )
}

/// How `scan_text_object` sees a byte. Most are skipped in a tight loop, and so
/// is every letter that cannot begin a colour or line-state operator: the
/// scan runs over every text object, so the text operators (`Tj`, `Tf`, `Td` …)
/// must not cost it more than finding the `ET`.
const TEXT_SCAN_OTHER: u8 = 0;
const TEXT_SCAN_PAREN: u8 = 1;
const TEXT_SCAN_ANGLE: u8 = 2;
const TEXT_SCAN_LETTER_E: u8 = 3;
const TEXT_SCAN_STATE_INITIAL: u8 = 4;

/// A byte table from a set of bytes.
const fn byte_set(members: &[u8]) -> [bool; 256] {
    let mut t = [false; 256];
    let mut n = 0;
    while n < members.len() {
        t[members[n] as usize] = true;
        n += 1;
    }
    t
}

static TEXT_SCAN_CLASS: [u8; 256] = {
    let mut t = [TEXT_SCAN_OTHER; 256];
    t[b'(' as usize] = TEXT_SCAN_PAREN;
    t[b'<' as usize] = TEXT_SCAN_ANGLE;
    t[b'E' as usize] = TEXT_SCAN_LETTER_E;
    // The first letters of `g G rg RG k K cs CS sc SC scn SCN gs w J j M d`.
    let initials = b"gGrRkKcCsSwJjMd";
    let mut n = 0;
    while n < initials.len() {
        t[initials[n] as usize] = TEXT_SCAN_STATE_INITIAL;
        n += 1;
    }
    t
};

/// What may come before an operator: white space (NUL included) or the end of
/// a string, array or hex string.
static TEXT_SCAN_BEFORE_OPERATOR: [bool; 256] = byte_set(b"\0\t\n\x0c\r )]>");
/// What may follow an operator (white space or a delimiter, §7.2.2, §7.2.3).
static TEXT_SCAN_AFTER_OPERATOR: [bool; 256] = byte_set(b"\0\t\n\x0c\r ()<>[]{}/%");
/// The letters, digits and `*` an operator's name is made of.
static TEXT_SCAN_OPERATOR_BYTE: [bool; 256] = {
    let mut t = [false; 256];
    let mut b = 0;
    while b < 256 {
        let c = b as u8;
        t[b] = c.is_ascii_alphanumeric() || c == b'*';
        b += 1;
    }
    t
};

/// Where the operands of the operator at `op_start` begin: walk back over the
/// numbers, names and arrays before it to the end of the previous operator (or
/// of a string). Only a colour or line-state operator is looked up, so this
/// runs rarely. `floor` is the end of the previous such operator: the walk never
/// goes below it, so the walks of one text object cover disjoint bytes and the
/// scan stays linear however many brackets come before an operator.
fn text_operands_start(data: &[u8], floor: usize, op_start: usize) -> usize {
    let data = &data[floor..];
    let op_start = op_start - floor;
    floor + operands_start_within(data, op_start)
}

fn operands_start_within(data: &[u8], op_start: usize) -> usize {
    let mut q = op_start;
    loop {
        let mut r = q;
        while r > 0 && is_whitespace(data[r - 1]) {
            r -= 1;
        }
        if r == 0 {
            return 0;
        }
        if data[r - 1] == b']' {
            // An array operand, back to its `[`.
            let mut depth = 0i32;
            let mut k = r;
            while k > 0 {
                k -= 1;
                match data[k] {
                    b']' => depth += 1,
                    b'[' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    },
                    _ => {},
                }
            }
            if depth != 0 {
                return r;
            }
            q = k;
            continue;
        }
        let mut k = r;
        while k > 0 && !is_whitespace_or_delimiter(data[k - 1]) {
            k -= 1;
        }
        if k > 0 && data[k - 1] == b'/' {
            // A name.
            q = k - 1;
            continue;
        }
        let token = &data[k..r];
        if !token.is_empty()
            && token
                .iter()
                .all(|b| matches!(b, b'0'..=b'9' | b'+' | b'-' | b'.'))
        {
            // A number.
            q = k;
            continue;
        }
        // An operator, or the end of a string: the operands start after it.
        return r;
    }
}

/// Scan a text object (the input after `BT`) for its end and for the colour
/// and line-state operators it sets outside any string. Returns what follows
/// `ET` (None if there is no `ET`) and the byte range of each such operator
/// with its operands, in order. A token that merely looks like such an
/// operator, in a string or a hex string, is not counted.
fn scan_text_object(data: &[u8]) -> (Option<&[u8]>, Vec<(usize, usize)>) {
    let n = data.len();
    let mut state_ops: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        match TEXT_SCAN_CLASS[data[i] as usize] {
            TEXT_SCAN_OTHER => {
                i += 1;
                while i < n && TEXT_SCAN_CLASS[data[i] as usize] == TEXT_SCAN_OTHER {
                    i += 1;
                }
            },
            TEXT_SCAN_PAREN => {
                i += 1;
                let mut depth = 1;
                while i < n && depth > 0 {
                    match data[i] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        b'\\' => i += 1,
                        _ => {},
                    }
                    i += 1;
                }
            },
            TEXT_SCAN_ANGLE => {
                if i + 1 < n && data[i + 1] == b'<' {
                    i += 1;
                } else {
                    i += 1;
                    while i < n && data[i] != b'>' {
                        i += 1;
                    }
                    if i < n {
                        i += 1;
                    }
                }
            },
            TEXT_SCAN_LETTER_E => {
                if i + 1 < n && data[i + 1] == b'T' {
                    let before_ok = i == 0
                        || data[i - 1].is_ascii_whitespace()
                        || data[i - 1] == b')'
                        || data[i - 1] == b'>';
                    let after_ok =
                        i + 2 >= n || data[i + 2].is_ascii_whitespace() || data[i + 2] == b'%';
                    if before_ok && after_ok {
                        return (Some(&data[i + 2..]), state_ops);
                    }
                }
                i += 1;
            },
            _ => {
                // A letter that may begin a colour or line-state operator, if it
                // follows white space or the end of a string, array or hex string.
                if i == 0 || TEXT_SCAN_BEFORE_OPERATOR[data[i - 1] as usize] {
                    let mut j = i + 1;
                    while j < n && TEXT_SCAN_OPERATOR_BYTE[data[j] as usize] {
                        j += 1;
                    }
                    if (j >= n || TEXT_SCAN_AFTER_OPERATOR[data[j] as usize])
                        && j - i <= 3
                        && is_path_state_operator(&data[i..j])
                    {
                        let floor = state_ops.last().map_or(0, |&(_, end)| end);
                        state_ops.push((text_operands_start(data, floor, i), j));
                    }
                    i = j;
                } else {
                    i += 1;
                }
            },
        }
    }
    (None, state_ops)
}

/// Skip forward until we find the ET operator (end text).
/// Returns the remaining input after ET, or None if not found.
fn scan_to_et(data: &[u8]) -> Option<&[u8]> {
    let mut i = 0;
    while i + 1 < data.len() {
        if data[i] == b'E' && data[i + 1] == b'T' {
            // Verify it's a real ET operator (not part of a string)
            let before_ok = i == 0
                || data[i - 1].is_ascii_whitespace()
                || data[i - 1] == b')'
                || data[i - 1] == b'>';
            let after_ok =
                i + 2 >= data.len() || data[i + 2].is_ascii_whitespace() || data[i + 2] == b'%';
            if before_ok && after_ok {
                return Some(&data[i + 2..]);
            }
        }
        // Skip strings to avoid false matches inside text
        if data[i] == b'(' {
            i += 1;
            let mut depth = 1;
            while i < data.len() && depth > 0 {
                match data[i] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    b'\\' => i += 1, // skip escaped char
                    _ => {},
                }
                i += 1;
            }
            continue;
        }
        if data[i] == b'<' && (i + 1 >= data.len() || data[i + 1] != b'<') {
            i += 1;
            while i < data.len() && data[i] != b'>' {
                i += 1;
            }
            if i < data.len() {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    None
}

/// Parse a single operator with its operands.
///
/// Returns the remaining input and the parsed operator.
///
/// Uses `SmallVec<[Object; 6]>` for the operand buffer to avoid heap
/// allocation for the common case (most PDF operators have 0-6 operands).
/// Only spills to the heap for rare operators with more than 6 operands.
fn parse_operator_with_operands(input: &[u8]) -> IResult<&[u8], Operator> {
    // Collect operands until we hit an operator name.
    // SmallVec<[Object; 6]>: stack-allocated for <= 6 operands (covers all
    // standard PDF operators: cm/Tm need 6, most need 0-4). Only spills to
    // heap for pathological content (e.g., deeply nested arrays in Other).
    let mut operands: SmallVec<[Object; 6]> = SmallVec::new();
    // The operands and what they hold.
    let mut held = 0usize;
    let mut has_operands = false;
    let mut remaining = input;

    loop {
        // White space and comments separate tokens alike (§7.2.3): a span a
        // caller replays from may begin with, or hold, a comment.
        remaining = skip_ws_and_comments(remaining);

        if remaining.is_empty() {
            return Err(nom::Err::Error(nom::error::Error::new(
                remaining,
                nom::error::ErrorKind::Eof,
            )));
        }

        // Check if this looks like an operator name (alphabetic characters)
        // Operators are typically 1-3 letter keywords
        if is_operator_start(remaining[0]) {
            let (rest, op_name) = parse_operator_name(remaining)?;

            // These are objects (§7.3.2, §7.3.9) and no operator takes one:
            // they are passed over, as the scans of the stream do. What the
            // operator then is, another reader may see otherwise.
            if matches!(op_name, "true" | "false" | "null") {
                note_content_left_unread();
                has_operands = true;
                remaining = rest;
                continue;
            }

            // Special handling for inline images (BI...ID...EI sequence)
            if op_name == "BI" {
                // Parse inline image: BI <dict entries> ID <binary data> EI
                return parse_inline_image(rest);
            }

            let op = build_operator(op_name, operands);
            return Ok((rest, op));
        }

        // Otherwise, try to parse an operand (PDF object)
        let (inp, obj) = match parse_object(remaining) {
            Ok(parsed) => parsed,
            // An operand that cannot be read after others were: the operands
            // read so far belong to no operator. The failure is reported where
            // it happened ([`OPERANDS_WITHOUT_OPERATOR`]) so that recovery
            // resumes there, past them, as a single-pass reader does. Resumed
            // one byte after the start instead, recovery read the same run of
            // operands again from each of its bytes.
            Err(nom::Err::Error(_)) if has_operands => {
                return Err(nom::Err::Error(nom::error::Error::new(
                    remaining,
                    OPERANDS_WITHOUT_OPERATOR,
                )));
            },
            Err(e) => return Err(e),
        };
        held += values_of(&obj);
        // No operator takes that many; the later ones are read and let go.
        if held <= crate::parser::MAX_VALUES_OF_AN_OBJECT {
            operands.push(obj);
        } else {
            note_content_left_unread();
        }
        has_operands = true;
        remaining = inp;
    }
}

/// The error kind [`parse_operator_with_operands`] reports when an operand
/// cannot be read after others were, at the position of that operand. No
/// other parse of a content stream reports it.
const OPERANDS_WITHOUT_OPERATOR: nom::error::ErrorKind = nom::error::ErrorKind::Verify;

/// Check if a byte could start an operator name.
///
/// Operators start with alphabetic characters or special characters like ' or "
fn is_operator_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'\'' || byte == b'"' || byte == b'*'
}

/// Parse an operator name from the input.
///
/// Operator names are typically 1-3 letter alphabetic sequences, but can include:
/// - Single quote (') for the Quote operator
/// - Double quote (") for the DoubleQuote operator
/// - Star (*) for T* operator
fn parse_operator_name(input: &[u8]) -> IResult<&[u8], &str> {
    let (input, name_bytes) =
        take_while1(|c: u8| c.is_ascii_alphanumeric() || c == b'\'' || c == b'"' || c == b'*')
            .parse(input)?;

    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Char)))?;

    Ok((input, name))
}

/// Build an operator from its name and operands.
///
/// This function converts the raw operator name and operands into a strongly-typed
/// Operator enum variant. It handles type conversions and validates operand counts.
///
/// Accepts `SmallVec<[Object; 6]>` to avoid heap allocation for the common case
/// (most PDF operators have 0-6 operands). The operands are consumed and dropped
/// after extraction.
fn build_operator(name: &str, mut operands: SmallVec<[Object; 6]>) -> Operator {
    // All of the operands an operator needs immediately precede it, and none
    // are left over when it finishes (§7.8.2), so it binds the last ones: a
    // number left over in front would otherwise shift every one of them. An
    // operator short of operands, or given one of the wrong kind, is skipped
    // — kept as an unknown operator, which nothing acts on — rather than run
    // with defaults in their place. The extras are dropped before the kinds
    // are checked, so a skipped operator carries the operands it was given
    // less those.
    // A marked-content section opened with its tag and no property list
    // (§14.6, Table 320: `tag properties BDC`). The section is still opened, with no
    // properties: its closing `EMC` pairs with it, and a section skipped here
    // would leave that `EMC` to close the one around it. What the tag says of
    // the content (an artifact, a placed figure) still holds.
    if matches!(name, "BDC" | "DP") && operands.len() == 1 && matches!(operands[0], Object::Name(_))
    {
        report_operands(format!(
            "operator `{name}` takes a tag and a property list and was given the tag only; \
             it is read with no properties"
        ));
        let tag = get_name(&operands, 0).unwrap_or("").to_string();
        return if name == "BDC" {
            Operator::BeginMarkedContentDict {
                tag,
                properties: Box::new(Object::Null),
            }
        } else {
            Operator::MarkedContentPointDict {
                tag,
                properties: Box::new(Object::Null),
            }
        };
    }
    if let Some(shape) = operand_shape(name) {
        if operands.len() > shape.len() {
            let extra = operands.len() - shape.len();
            report_operands(format!(
                "operator `{name}` takes {} operand(s) and was given {}; the first {extra} are ignored",
                shape.len(),
                operands.len()
            ));
            operands.drain(..extra);
        }
        let fits = operands.len() == shape.len()
            && shape
                .iter()
                .zip(&operands)
                .all(|(kind, operand)| kind.fits(operand));
        if !fits {
            report_operands(format!(
                "operator `{name}` takes {} operand(s) of the kinds Table A.1 gives and was \
                 given {} that are not; it is skipped",
                shape.len(),
                operands.len()
            ));
            return Operator::Other {
                name: name.to_string(),
                operands: Box::new(operands.into_vec()),
            };
        }
    }
    match name {
        // Text positioning
        "Td" => {
            let tx = get_number(&operands, 0).unwrap_or(0.0);
            let ty = get_number(&operands, 1).unwrap_or(0.0);
            Operator::Td { tx, ty }
        },
        "TD" => {
            let tx = get_number(&operands, 0).unwrap_or(0.0);
            let ty = get_number(&operands, 1).unwrap_or(0.0);
            Operator::TD { tx, ty }
        },
        "Tm" => {
            let a = get_number(&operands, 0).unwrap_or(1.0);
            let b = get_number(&operands, 1).unwrap_or(0.0);
            let c = get_number(&operands, 2).unwrap_or(0.0);
            let d = get_number(&operands, 3).unwrap_or(1.0);
            let e = get_number(&operands, 4).unwrap_or(0.0);
            let f = get_number(&operands, 5).unwrap_or(0.0);
            Operator::Tm { a, b, c, d, e, f }
        },
        "T*" => Operator::TStar,

        // Text showing
        "Tj" => {
            let text = get_string(&operands, 0).unwrap_or_default();
            Operator::Tj { text }
        },
        "TJ" => {
            let elements = if let Some(array) = get_array(&operands, 0) {
                array
                    .iter()
                    .filter_map(|obj| match obj {
                        Object::String(s) => Some(TextElement::String(s.clone())),
                        Object::Integer(i) => Some(TextElement::Offset(*i as f32)),
                        Object::Real(r) => Some(TextElement::Offset(*r as f32)),
                        _ => None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Operator::TJ { array: elements }
        },
        "'" => {
            let text = get_string(&operands, 0).unwrap_or_default();
            Operator::Quote { text }
        },
        "\"" => {
            let word_space = get_number(&operands, 0).unwrap_or(0.0);
            let char_space = get_number(&operands, 1).unwrap_or(0.0);
            let text = get_string(&operands, 2).unwrap_or_default();
            Operator::DoubleQuote {
                word_space,
                char_space,
                text,
            }
        },

        // Text state
        "Tc" => {
            let char_space = get_number(&operands, 0).unwrap_or(0.0);
            Operator::Tc { char_space }
        },
        "Tw" => {
            let word_space = get_number(&operands, 0).unwrap_or(0.0);
            Operator::Tw { word_space }
        },
        "Tz" => {
            let scale = get_number(&operands, 0).unwrap_or(100.0);
            Operator::Tz { scale }
        },
        "TL" => {
            let leading = get_number(&operands, 0).unwrap_or(0.0);
            Operator::TL { leading }
        },
        "Tf" => {
            let font = get_name(&operands, 0).unwrap_or("").to_string();
            let size = get_number(&operands, 1).unwrap_or(12.0);
            Operator::Tf { font, size }
        },
        // A rendering mode is an integer from 0 to 7 (ISO 32000-1:2008
        // Table 106); another value names no mode, and the operator is
        // skipped, so the mode in force stays as a reader that ignores it
        // leaves it.
        "Tr" => match get_number(&operands, 0) {
            Some(n) if (0.0..=7.0).contains(&n) && n.fract() == 0.0 => {
                Operator::Tr { render: n as u8 }
            },
            _ => Operator::Other {
                name: name.to_string(),
                operands: Box::new(operands.into_vec()),
            },
        },
        "Ts" => {
            let rise = get_number(&operands, 0).unwrap_or(0.0);
            Operator::Ts { rise }
        },

        // Graphics state
        "q" => Operator::SaveState,
        "Q" => Operator::RestoreState,
        "cm" => {
            let a = get_number(&operands, 0).unwrap_or(1.0);
            let b = get_number(&operands, 1).unwrap_or(0.0);
            let c = get_number(&operands, 2).unwrap_or(0.0);
            let d = get_number(&operands, 3).unwrap_or(1.0);
            let e = get_number(&operands, 4).unwrap_or(0.0);
            let f = get_number(&operands, 5).unwrap_or(0.0);
            Operator::Cm { a, b, c, d, e, f }
        },

        // Color
        "rg" => {
            let r = get_number(&operands, 0).unwrap_or(0.0);
            let g = get_number(&operands, 1).unwrap_or(0.0);
            let b = get_number(&operands, 2).unwrap_or(0.0);
            Operator::SetFillRgb { r, g, b }
        },
        "RG" => {
            let r = get_number(&operands, 0).unwrap_or(0.0);
            let g = get_number(&operands, 1).unwrap_or(0.0);
            let b = get_number(&operands, 2).unwrap_or(0.0);
            Operator::SetStrokeRgb { r, g, b }
        },
        "g" => {
            let gray = get_number(&operands, 0).unwrap_or(0.0);
            Operator::SetFillGray { gray }
        },
        "G" => {
            let gray = get_number(&operands, 0).unwrap_or(0.0);
            Operator::SetStrokeGray { gray }
        },
        "k" => {
            // Set CMYK fill color
            let c = get_number(&operands, 0).unwrap_or(0.0);
            let m = get_number(&operands, 1).unwrap_or(0.0);
            let y = get_number(&operands, 2).unwrap_or(0.0);
            let k = get_number(&operands, 3).unwrap_or(0.0);
            Operator::SetFillCmyk { c, m, y, k }
        },
        "K" => {
            // Set CMYK stroke color
            let c = get_number(&operands, 0).unwrap_or(0.0);
            let m = get_number(&operands, 1).unwrap_or(0.0);
            let y = get_number(&operands, 2).unwrap_or(0.0);
            let k = get_number(&operands, 3).unwrap_or(0.0);
            Operator::SetStrokeCmyk { c, m, y, k }
        },

        // Color space operators
        "cs" => {
            // Set fill color space: name cs
            let name = name_in_state(get_name(&operands, 0).unwrap_or("DeviceGray").to_string());
            Operator::SetFillColorSpace { name }
        },
        "CS" => {
            // Set stroke color space: name CS
            let name = name_in_state(get_name(&operands, 0).unwrap_or("DeviceGray").to_string());
            Operator::SetStrokeColorSpace { name }
        },
        "sc" => {
            // Set fill color: c1 c2 ... cn sc
            // Number of components depends on current color space
            let components = colour_components(&operands);
            Operator::SetFillColor { components }
        },
        "SC" => {
            // Set stroke color: c1 c2 ... cn SC
            let components = colour_components(&operands);
            Operator::SetStrokeColor { components }
        },
        "scn" => {
            // Set fill color with pattern support: c1 c2 ... cn [name] scn
            // Last operand may be a name for pattern color spaces
            let name = if let Some(Object::Name(n)) = operands.last() {
                Some(n.clone())
            } else {
                None
            };
            let components = colour_components(&operands);
            Operator::SetFillColorN {
                components,
                name: name.map(|name| Box::new(name_in_state(name))),
            }
        },
        "SCN" => {
            // Set stroke color with pattern support: c1 c2 ... cn [name] SCN
            let name = if let Some(Object::Name(n)) = operands.last() {
                Some(n.clone())
            } else {
                None
            };
            let components = colour_components(&operands);
            Operator::SetStrokeColorN {
                components,
                name: name.map(|name| Box::new(name_in_state(name))),
            }
        },

        // Text object
        "BT" => Operator::BeginText,
        "ET" => Operator::EndText,

        // XObject
        "Do" => {
            // Per ISO 32000-1:2008 §7.8.2, operands "shall immediately precede"
            // their operator and none "shall be left over" once it executes.
            // Do takes exactly one operand (the XObject name); if stray operands
            // accumulated ahead of it (e.g. a dropped/malformed `cm` before this
            // `Do`), the name is still the one immediately preceding the operator,
            // i.e. the LAST element, not necessarily the first.
            let name = get_name(&operands, operands.len().saturating_sub(1))
                .unwrap_or("")
                .to_string();
            Operator::Do { name }
        },

        // Path construction
        "m" => {
            let x = get_number(&operands, 0).unwrap_or(0.0);
            let y = get_number(&operands, 1).unwrap_or(0.0);
            Operator::MoveTo { x, y }
        },
        "l" => {
            let x = get_number(&operands, 0).unwrap_or(0.0);
            let y = get_number(&operands, 1).unwrap_or(0.0);
            Operator::LineTo { x, y }
        },
        "c" => {
            // Cubic Bézier curve
            let x1 = get_number(&operands, 0).unwrap_or(0.0);
            let y1 = get_number(&operands, 1).unwrap_or(0.0);
            let x2 = get_number(&operands, 2).unwrap_or(0.0);
            let y2 = get_number(&operands, 3).unwrap_or(0.0);
            let x3 = get_number(&operands, 4).unwrap_or(0.0);
            let y3 = get_number(&operands, 5).unwrap_or(0.0);
            Operator::CurveTo {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            }
        },
        "v" => {
            // Bézier curve (first control point = current point)
            let x2 = get_number(&operands, 0).unwrap_or(0.0);
            let y2 = get_number(&operands, 1).unwrap_or(0.0);
            let x3 = get_number(&operands, 2).unwrap_or(0.0);
            let y3 = get_number(&operands, 3).unwrap_or(0.0);
            Operator::CurveToV { x2, y2, x3, y3 }
        },
        "y" => {
            // Bézier curve (second control point = end point)
            let x1 = get_number(&operands, 0).unwrap_or(0.0);
            let y1 = get_number(&operands, 1).unwrap_or(0.0);
            let x3 = get_number(&operands, 2).unwrap_or(0.0);
            let y3 = get_number(&operands, 3).unwrap_or(0.0);
            Operator::CurveToY { x1, y1, x3, y3 }
        },
        "h" => Operator::ClosePath,
        "re" => {
            let x = get_number(&operands, 0).unwrap_or(0.0);
            let y = get_number(&operands, 1).unwrap_or(0.0);
            let width = get_number(&operands, 2).unwrap_or(0.0);
            let height = get_number(&operands, 3).unwrap_or(0.0);
            Operator::Rectangle {
                x,
                y,
                width,
                height,
            }
        },
        "S" => Operator::Stroke,
        // ISO 32000-1:2008 Table 60 (pdf.md:9532): `s` is "the same effect as
        // the sequence h S". `parse_content_stream_paths_only` decomposes it,
        // but this table — which the streaming parser and therefore annotation
        // appearance streams go through — had no entry at all, so the operator
        // was dropped and the path never stroked. Widget borders are commonly
        // drawn exactly this way (`0 G 0.5 0.5 149 21 re s`), which is why
        // AcroForm field borders were missing across the corpus.
        "s" => Operator::CloseAndStroke,
        "f" | "F" => Operator::Fill, // "F" is obsolete equivalent of "f" (nonzero winding fill)
        "f*" => Operator::FillEvenOdd,
        "b" => Operator::CloseFillStroke,
        "b*" => Operator::CloseFillStrokeEvenOdd,
        "B" => Operator::FillStroke,
        "B*" => Operator::FillStrokeEvenOdd,
        "n" => Operator::EndPath,
        "W" => Operator::ClipNonZero,
        "W*" => Operator::ClipEvenOdd,

        // Graphics state operators
        "w" => {
            let width = get_number(&operands, 0).unwrap_or(1.0);
            Operator::SetLineWidth { width }
        },
        "d" => {
            // d operator: array phase
            // Example: [3 2] 0 d means 3 on, 2 off, starting at phase 0
            let array = if let Some(Object::Array(arr)) = operands.first() {
                arr.iter()
                    .filter_map(|obj| match obj {
                        Object::Integer(i) => Some(*i as f32),
                        Object::Real(r) => Some(*r as f32),
                        _ => None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let phase = get_number(&operands, 1).unwrap_or(0.0);
            Operator::SetDash { array, phase }
        },
        "J" => {
            // J operator: integer J
            // 0=butt cap, 1=round cap, 2=projecting square cap
            let cap_style = line_style(get_number(&operands, 0).unwrap_or(0.0));
            Operator::SetLineCap { cap_style }
        },
        "j" => {
            // j operator: integer j
            // 0=miter join, 1=round join, 2=bevel join
            let join_style = line_style(get_number(&operands, 0).unwrap_or(0.0));
            Operator::SetLineJoin { join_style }
        },
        "M" => {
            // M operator: number M
            // Miter limit (ratio of miter length to line width)
            let limit = get_number(&operands, 0).unwrap_or(10.0);
            Operator::SetMiterLimit { limit }
        },
        "ri" => {
            // ri operator: name ri
            // Rendering intent: /AbsoluteColorimetric, /RelativeColorimetric, /Saturation, or /Perceptual
            let intent = get_name(&operands, 0).unwrap_or("RelativeColorimetric");
            let intent = name_in_state(intent.to_string());
            Operator::SetRenderingIntent { intent }
        },
        "i" => {
            // i operator: number i
            // Flatness tolerance (0-100)
            let tolerance = get_number(&operands, 0).unwrap_or(1.0);
            Operator::SetFlatness { tolerance }
        },
        "gs" => {
            // gs operator: name gs
            // Set extended graphics state from resource dictionary
            let dict_name = get_name(&operands, 0).unwrap_or("").to_string();
            Operator::SetExtGState { dict_name }
        },
        "sh" => {
            // sh operator: name sh
            // Paint shading pattern (gradient)
            let name = get_name(&operands, 0).unwrap_or("").to_string();
            Operator::PaintShading { name }
        },

        // Marked content operators (for tagged PDF structure)
        // PDF Spec: ISO 32000-1:2008, Section 14.6
        "BMC" => {
            // Begin marked content: tag BMC
            let tag = get_name(&operands, 0).unwrap_or("").to_string();
            Operator::BeginMarkedContent { tag }
        },
        "BDC" => {
            // Begin marked content with properties: tag properties BDC
            // properties can be a dictionary or a name (reference to /Properties resource)
            let tag = get_name(&operands, 0).unwrap_or("").to_string();
            let properties = Box::new(operands.get(1).cloned().unwrap_or(Object::Null));
            Operator::BeginMarkedContentDict { tag, properties }
        },
        "EMC" => {
            // End marked content: EMC (no operands)
            Operator::EndMarkedContent
        },
        // §14.6: a marked-content point, with or without a property list.
        "MP" => Operator::MarkedContentPoint {
            tag: get_name(&operands, 0).unwrap_or("").to_string(),
        },
        "DP" => Operator::MarkedContentPointDict {
            tag: get_name(&operands, 0).unwrap_or("").to_string(),
            properties: Box::new(operands.get(1).cloned().unwrap_or(Object::Null)),
        },
        // §7.8.2, Table 32: a compatibility section.
        "BX" => Operator::BeginCompatibility,
        "EX" => Operator::EndCompatibility,

        // Unknown operator — convert SmallVec to Vec for the boxed storage.
        // This path is rare (only for unrecognized operators), so the
        // conversion cost is negligible.
        _ => Operator::Other {
            name: name.to_string(),
            operands: Box::new(operands.into_vec()),
        },
    }
}

/// What an operand must be (Annex A, Table A.1).
#[derive(Clone, Copy)]
enum OperandKind {
    Number,
    String,
    Name,
    Array,
    Any,
}

impl OperandKind {
    fn fits(self, operand: &Object) -> bool {
        matches!(
            (self, operand),
            (Self::Number, Object::Integer(_) | Object::Real(_))
                | (Self::String, Object::String(_))
                | (Self::Name, Object::Name(_))
                | (Self::Array, Object::Array(_))
                | (Self::Any, _)
        )
    }
}

/// The operands an operator with a fixed operand list takes, in order
/// (Annex A, Table A.1); `None` for one whose count varies (`sc`, `scn`, ...)
/// or that is not an operator of the standard.
fn operand_shape(name: &str) -> Option<&'static [OperandKind]> {
    use OperandKind::{Any, Array, Name, Number, String};
    Some(match name {
        "Td" | "TD" | "m" | "l" | "d0" => &[Number, Number],
        "Tm" | "cm" | "c" | "d1" => &[Number; 6],
        "Tc" | "Tw" | "Tz" | "TL" | "Ts" | "Tr" | "g" | "G" | "w" | "J" | "j" | "M" | "i" => {
            &[Number]
        },
        "rg" | "RG" => &[Number; 3],
        "k" | "K" | "re" | "v" | "y" => &[Number; 4],
        "Tf" => &[Name, Number],
        "Tj" | "'" => &[String],
        "\"" => &[Number, Number, String],
        "TJ" => &[Array],
        "d" => &[Array, Number],
        "Do" | "gs" | "cs" | "CS" | "ri" | "sh" | "BMC" | "MP" => &[Name],
        "BDC" | "DP" => &[Name, Any],
        "q" | "Q" | "BT" | "ET" | "T*" | "h" | "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b"
        | "b*" | "n" | "W" | "W*" | "EMC" | "BX" | "EX" => &[],
        _ => return None,
    })
}

/// Whether the fast text parser's operands are exactly what `name` takes;
/// anything else goes to the generic parser, which binds and reports.
fn fast_operands_fit(name: &[u8], operands: &[Option<FastOperand>], count: usize) -> bool {
    let Some(shape) = std::str::from_utf8(name).ok().and_then(operand_shape) else {
        return true;
    };
    count == shape.len()
        && shape.iter().zip(operands).all(|(kind, operand)| {
            matches!(
                (kind, operand),
                (OperandKind::Number, Some(FastOperand::Number(_)))
                    | (OperandKind::String, Some(FastOperand::StringBytes(_)))
                    | (OperandKind::Name, Some(FastOperand::Name(_)))
                    | (OperandKind::Array, Some(FastOperand::TextArray(_)))
                    | (OperandKind::Any, Some(_))
            )
        })
}

/// Report an operator whose operands are not the ones it takes (§7.8.2).
fn report_operands(message: String) {
    // The warning sink bounds what is kept; a log line per bad operator
    // would not be bounded.
    log::debug!("{message}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::SpecViolation,
        page: None,
        message,
        spec_section: Some("7.8.2"),
    });
}

// Helper functions to extract operands

fn get_number(operands: &[Object], index: usize) -> Option<f32> {
    operands.get(index).and_then(|obj| match obj {
        Object::Integer(i) => Some(*i as f32),
        Object::Real(r) => Some(*r as f32),
        _ => None,
    })
}

/// The style that `J` or `j` names (§8.4.3.3, §8.4.3.4); one out of a byte's
/// range stays an unknown one.
fn line_style(number: f32) -> u8 {
    if (0.0..256.0).contains(&number) {
        number as u8
    } else {
        u8::MAX
    }
}

fn get_string(operands: &[Object], index: usize) -> Option<Vec<u8>> {
    operands
        .get(index)
        .and_then(|obj| obj.as_string().map(|s| s.to_vec()))
}

/// The components of a colour among the operands of `sc`, `scn` and the like (Table
/// 74): its numbers, no more than a colour has.
fn colour_components(operands: &[Object]) -> Vec<f32> {
    operands
        .iter()
        .filter_map(|operand| match operand {
            Object::Real(r) => Some(*r as f32),
            Object::Integer(i) => Some(*i as f32),
            _ => None,
        })
        .take(crate::limits::MAX_COLOUR_COMPONENTS)
        .collect()
}

fn get_name(operands: &[Object], index: usize) -> Option<&str> {
    operands.get(index).and_then(|obj| obj.as_name())
}

fn get_array(operands: &[Object], index: usize) -> Option<&Vec<Object>> {
    operands.get(index).and_then(|obj| obj.as_array())
}

/// The other spelling of an inline-image key (ISO 32000-1:2008 §8.9.7,
/// Table 93): the abbreviation for a spelled-out key and vice versa.
///
/// Used while parsing to fold the two spellings into one entry. §8.9.7 says
/// the abbreviations "may be used **in place of** the fully spelled-out keys"
/// and states no precedence, so a dictionary carrying both is malformed; it
/// resolves as common readers resolve it — the abbreviation wins, unless it
/// is null.
///
/// The surviving entry keeps the spelling the file used, so re-serialising an
/// inline image does not expand its keys — inline images exist to be compact,
/// and rewriting `/W` as `/Width` on every save would work against that.
fn inline_image_key_twin(key: &str) -> Option<&'static str> {
    Some(match key {
        "W" => "Width",
        "Width" => "W",
        "H" => "Height",
        "Height" => "H",
        "CS" => "ColorSpace",
        "ColorSpace" => "CS",
        "BPC" => "BitsPerComponent",
        "BitsPerComponent" => "BPC",
        "F" => "Filter",
        "Filter" => "F",
        "DP" => "DecodeParms",
        "DecodeParms" => "DP",
        "IM" => "ImageMask",
        "ImageMask" => "IM",
        "I" => "Interpolate",
        "Interpolate" => "I",
        "D" => "Decode",
        "Decode" => "D",
        _ => return None,
    })
}

/// Parse an inline image sequence (BI...ID...EI).
///
/// PDF Spec: ISO 32000-1:2008, Section 8.9.7 - Inline Images
///
/// Inline images have the format:
/// BI <key value> <key value> ... ID <binary data> EI
///
/// The dictionary uses abbreviated keys:
/// - W: Width
/// - H: Height
/// - CS: ColorSpace
/// - BPC: BitsPerComponent
/// - F: Filter
/// - DP: DecodeParms
/// - I: Interpolate
///
/// The challenge is finding the EI operator in the binary data, as the bytes
/// for "EI" could appear in the image data itself. Per spec, EI must be:
/// - Preceded by whitespace (space, tab, CR, LF)
/// - Followed by whitespace or end of stream
fn inline_image_extent(
    input: &[u8],
    keep: Option<fn(&str) -> bool>,
) -> IResult<&[u8], (HashMap<String, Object>, &[u8])> {
    let mut dict = HashMap::new();
    let mut remaining = input;

    // Step 1: Parse the inline image dictionary (key-value pairs)
    loop {
        // Skip whitespace
        let (inp, _) = multispace0.parse(remaining)?;
        remaining = inp;

        if remaining.is_empty() {
            return Err(nom::Err::Error(nom::error::Error::new(
                remaining,
                nom::error::ErrorKind::Eof,
            )));
        }

        // Check if we've reached "ID" (start of image data)
        if remaining.len() >= 2 && &remaining[0..2] == b"ID" {
            // Check that ID is followed by whitespace or is at end
            if remaining.len() == 2 || remaining.len() > 2 && is_whitespace(remaining[2]) {
                remaining = &remaining[2..];
                break;
            }
        }

        // Parse a key (name object, often abbreviated)
        let (inp, key_obj) = parse_object(remaining)?;
        remaining = inp;

        // Skip whitespace after key
        let (inp, _) = multispace0.parse(remaining)?;
        remaining = inp;

        // Parse the corresponding value
        let (inp, value_obj) = parse_object(remaining)?;
        remaining = inp;

        // Add to dictionary, folding the two spellings of one key together, so
        // `expand_inline_image_dict` never sees a file-sourced dictionary
        // carrying both and the answer cannot depend on map iteration order.
        // A literally repeated key resolves last-wins, as the insert overwrites.
        //
        // Which spelling wins follows the readers, not file order: MuPDF,
        // pdfium and pdf.js look an inline-image key up by its abbreviation
        // first, and pdf.js's own `InlineAbbreviations.pdf` — `/W 20 … /Width
        // 10`, `/F [/AHx] … /Filter [/A85]`, `/D … /Decode …` — draws the same
        // image eight times only that way. A null value is an absent
        // entry (§7.3.9), so a null abbreviation does not shadow the other.
        if let Some(key_str) = key_obj
            .as_name()
            .filter(|k| keep.is_none_or(|keep| keep(k)))
        {
            let is_null = matches!(value_obj, Object::Null);
            match inline_image_key_twin(key_str) {
                Some(twin) if twin.len() < key_str.len() => {
                    // A spelled-out key: an abbreviation already read wins.
                    if !dict.get(twin).is_some_and(|v| !matches!(v, Object::Null)) {
                        dict.remove(twin);
                        dict.insert(key_str.to_string(), value_obj);
                    }
                },
                Some(twin) => {
                    // An abbreviation displaces the spelled-out key, unless it
                    // is null and there is a real value to keep.
                    if !(is_null && dict.contains_key(twin)) {
                        dict.remove(twin);
                        dict.insert(key_str.to_string(), value_obj);
                    }
                },
                None => {
                    dict.insert(key_str.to_string(), value_obj);
                },
            }
        }
    }

    // Step 2: skip the white space between `ID` and the first sample byte.
    //
    // §8.9.7 (`pdf.md:15011`): "Unless the image uses **ASCIIHexDecode** or
    // **ASCII85Decode** as one of its filters, the **ID** operator shall be
    // followed by a **single** white-space character, and the next character
    // shall be interpreted as the first byte of image data."
    //
    // Consuming a *run* therefore eats a leading `0x20`, tab, CR or LF sample
    // and shifts the whole bitmap. But a single-byte rule applied blindly is
    // worse: 1,002 images in govdocs1 that it fixes and 578 it breaks are
    // **byte-identical after `ID`** (`20 20`), so no rule that reads only the
    // delimiter bytes can separate them.
    //
    // So the start is decided by **evidence** where evidence exists, and left
    // alone where it does not:
    //
    // * `multispace0` is replaced by the crate's own `is_whitespace`, which
    //   includes NUL and form feed per Table 1 while nom's does not — the two
    //   disagreed about what a delimiter is *inside this one function*.
    // * When the declared sample count is computable and the data is
    //   unfiltered, that count pins the start offset exactly.
    // * Otherwise the run is consumed, as before. That is the case for a named
    //   colour-space resource such as `/CS1`, which the content parser cannot
    //   resolve — see `inline_image_sample_bytes`.
    // **Two different white-space sets, and they must stay different.**
    //
    // `search` is Table 1's full set, including NUL and form feed. It is the
    // window the sample count may pin a start inside, which is what lets a NUL
    // delimiter be recognised as a delimiter.
    //
    // `fallback` is nom's narrower set — space, tab, CR, LF — and is what gets
    // consumed when there is no evidence. Widening *that* to NUL and form feed
    // makes the run greedier and eats the leading NULs of any binary image
    // whose data legitimately starts with them, which is this very defect
    // amplified. Two of the crate's own inline-image tests caught exactly that.
    let search = remaining
        .iter()
        .position(|b| !is_whitespace(*b))
        .unwrap_or(remaining.len());
    let fallback = remaining
        .iter()
        .position(|b| !matches!(*b, b' ' | b'\t' | b'\r' | b'\n'))
        .unwrap_or(remaining.len());
    let delimiter = inline_image_delimiter_len(&dict, remaining, search, fallback);
    remaining = &remaining[delimiter..];

    // Step 3: Read the image data. §8.9.7: without a filter its length is
    // fixed by the dictionary, so the `EI` that ends the image is the one
    // after that many bytes — the samples themselves may spell ` EI `. When
    // the length is known and an `EI` follows it, the data is read by length;
    // otherwise (filtered data, a length the dictionary does not determine,
    // or no `EI` where the length says) it ends at the first white space +
    // `EI` + delimiter.
    let by_length = (!inline_image_is_filtered(&dict))
        .then(|| inline_image_sample_bytes(&dict))
        .flatten()
        .and_then(|n| {
            let after = remaining.get(n..)?;
            let ws = after.iter().take_while(|b| is_whitespace(**b)).count();
            let rest = &after[ws..];
            let ends = rest.starts_with(b"EI")
                && rest.get(2).is_none_or(|b| is_whitespace_or_delimiter(*b));
            ends.then_some((n, n + ws + 2))
        });
    let data = if let Some((n, past_ei)) = by_length {
        let data = &remaining[..n];
        remaining = &remaining[past_ei..];
        data
    } else if let Ok((_, ei_pos)) = find_ei_operator(remaining) {
        // The data runs to the white space before `EI`; reading resumes past
        // the `EI`.
        let data = &remaining[..ei_pos];
        remaining = &remaining[ei_pos + 3..];
        data
    } else {
        // No `EI` follows: the rest of the stream is the image's data, as
        // readers take it, and it is reported. Failing the parse instead sent
        // reading on to the next `BI`, which searched the rest of the stream
        // again for an `EI` that is not there — once per inline image.
        note_content_left_unread();
        let message = "inline image (BI … ID) with no EI; the rest of the content stream is \
                       taken as its data"
            .to_string();
        log::warn!("{message}");
        crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::SpecViolation,
            page: None,
            message,
            spec_section: Some("8.9.7"),
        });
        let data = remaining;
        remaining = &remaining[remaining.len()..];
        data
    };

    Ok((remaining, (dict, data)))
}

/// Parse an inline image (`BI … ID … EI`, ISO 32000-1:2008 §8.9.7) into its
/// operator: the dictionary and a copy of the samples. For the image API,
/// the renderer and the full parser.
fn parse_inline_image(input: &[u8]) -> IResult<&[u8], Operator> {
    let (remaining, (dict, data)) = inline_image_extent(input, None)?;
    Ok((
        remaining,
        Operator::InlineImage {
            dict: Box::new(dict),
            data: data.to_vec(),
        },
    ))
}

/// Skip an inline image, ending where [`parse_inline_image`] does (the same
/// dictionary rules, the same `EI` search), without copying its samples or
/// keeping the dictionary entries that do not decide where it ends. For the
/// passes that need only to read past it: the text, the rule paths, the
/// placements.
pub(crate) fn skip_inline_image(input: &[u8]) -> IResult<&[u8], ()> {
    let (remaining, _) = inline_image_extent(input, Some(inline_image_key_decides_end))?;
    Ok((remaining, ()))
}

/// The keys (both spellings) that decide where an inline image's samples end:
/// its size and depth, its colour space, whether it is a mask, and its
/// filters (`inline_image_sample_bytes`, `inline_image_delimiter_len`).
fn inline_image_key_decides_end(key: &str) -> bool {
    matches!(
        key,
        "W" | "Width"
            | "H"
            | "Height"
            | "BPC"
            | "BitsPerComponent"
            | "CS"
            | "ColorSpace"
            | "IM"
            | "ImageMask"
            | "F"
            | "Filter"
    )
}

/// How many bytes of white space separate `ID` from the first sample byte.
///
/// `search` is the length of the Table 1 white-space run at `after_id` — the
/// window a pinned start may fall inside. `fallback` is the length of the
/// narrower space/tab/CR/LF run, used when nothing pins the start; it is
/// deliberately not widened to NUL and form feed, because a run of those is far
/// more likely to be binary sample data than a multi-byte delimiter.
///
/// The answer is always in `0..=search`, so this can only ever move the start
/// *earlier* than the Table 1 run — never past a non-white-space byte.
///
/// §8.9.7 (`pdf.md:15011`) says one byte, and exempts ASCIIHexDecode and
/// ASCII85Decode. Those two are exempt for a reason that decides them here:
/// their data is ASCII, so white space inside it is insignificant and eating a
/// run of it is harmless. For every other filter the run is real data.
///
/// The single-byte rule cannot simply be applied, though. An earlier report's measurement
/// is that 1,002 govdocs1 images it fixes and 578 it breaks are byte-identical
/// after `ID`. What separates them is not the delimiter but the **declared
/// sample count**, so that is what is consulted.
fn inline_image_delimiter_len(
    dict: &HashMap<String, Object>,
    after_id: &[u8],
    search: usize,
    fallback: usize,
) -> usize {
    if search == 0 {
        return 0;
    }
    // A run that the image's own `EI` follows holds the white space before it
    // too, which is how the `EI` is found: taken for the delimiter, the image
    // would run on through the content behind it to the next one.
    let all_white = after_id[search..].starts_with(b"EI")
        && after_id
            .get(search + 2)
            .is_none_or(|b| is_whitespace_or_delimiter(*b));
    let (ei_from, fallback) = if all_white {
        (search - 1, fallback.min(search - 1))
    } else {
        (search, fallback)
    };
    // The clause's own exception: an ASCII filter's leading white space is not
    // a sample, so consume the run.
    if inline_image_has_ascii_filter(dict) {
        return fallback;
    }
    // Evidence: if the sample count is known and the data is unfiltered, the
    // start is wherever it has to be for the data to end at the `EI`.
    if let Some(expected) = inline_image_sample_bytes(dict) {
        if !inline_image_is_filtered(dict) {
            // `find_ei_operator` measures from the slice it is given, so probe
            // from the window's end and add it back to get an absolute end.
            // Samples may spell an `EI` right behind the run themselves, so
            // that one is passed over when it does not fit.
            for from in [ei_from, search] {
                let Ok((_, ei_from_window)) = find_ei_operator(&after_id[from..]) else {
                    break;
                };
                if let Some(start) = (from + ei_from_window).checked_sub(expected) {
                    if start <= search {
                        return start;
                    }
                }
            }
        }
    }
    // No evidence — unchanged behaviour.
    fallback
}

/// Whether `/F` (or `/Filter`) names ASCIIHexDecode or ASCII85Decode, under
/// either the abbreviation or the full name (§8.9.7 Table 94).
fn inline_image_has_ascii_filter(dict: &HashMap<String, Object>) -> bool {
    let is_ascii = |n: &str| matches!(n, "AHx" | "ASCIIHexDecode" | "A85" | "ASCII85Decode");
    let Some(f) = dict.get("F").or_else(|| dict.get("Filter")) else {
        return false;
    };
    match f {
        Object::Name(n) => is_ascii(n),
        Object::Array(a) => a.iter().any(|o| o.as_name().is_some_and(is_ascii)),
        _ => false,
    }
}

/// Whether `data`, read as the samples of an unfiltered inline image, is known
/// to be them and no more (§8.9.7): a reader that goes by the size the
/// dictionary gives takes what lies behind them for content.
pub(crate) fn inline_image_data_is_its_samples(
    dict: &HashMap<String, Object>,
    data: &[u8],
) -> bool {
    inline_image_is_filtered(dict)
        || inline_image_sample_bytes(dict).is_some_and(|samples| {
            data.get(samples..)
                .is_none_or(|rest| rest.iter().all(|b| is_whitespace(*b)))
        })
}

/// Whether the image declares any filter at all.
fn inline_image_is_filtered(dict: &HashMap<String, Object>) -> bool {
    match dict.get("F").or_else(|| dict.get("Filter")) {
        Some(Object::Name(_)) => true,
        Some(Object::Array(a)) => !a.is_empty(),
        _ => false,
    }
}

/// The declared size of the sample data in bytes, or `None` when the dictionary
/// does not determine it.
///
/// §8.9.5.1: each row is padded to a byte boundary, so the count is
/// `ceil(W × BPC × components / 8) × H`.
///
/// `None` for a named colour space of the page's resources whose component
/// count the caller has not given (see [`with_inline_image_colour_spaces`]),
/// and for an array of a family other than `/Indexed`, which an inline image
/// does not have (§8.9.7): a guessed count would put the end of the image in
/// the wrong place silently.
fn inline_image_sample_bytes(dict: &HashMap<String, Object>) -> Option<usize> {
    let int = |k: &str, alt: &str| {
        dict.get(k)
            .or_else(|| dict.get(alt))
            .and_then(|o| o.as_integer())
    };
    let w = int("W", "Width")?;
    let h = int("H", "Height")?;
    if w <= 0 || h <= 0 {
        return None;
    }
    let is_mask = dict
        .get("IM")
        .or_else(|| dict.get("ImageMask"))
        .is_some_and(|o| matches!(o, Object::Boolean(true)));
    let bpc = int("BPC", "BitsPerComponent").unwrap_or(if is_mask { 1 } else { 8 });
    if !(1..=16).contains(&bpc) {
        return None;
    }
    let components = if is_mask {
        1
    } else {
        let space = dict.get("CS").or_else(|| dict.get("ColorSpace"))?;
        let family = match space {
            // `[/Indexed base hival lookup]`, and a family without parameters.
            Object::Array(array) => array
                .first()
                .and_then(Object::as_name)
                .filter(|name| array.len() == 1 || matches!(*name, "I" | "Indexed")),
            other => other.as_name(),
        };
        match family {
            Some("G" | "DeviceGray" | "CalGray") => 1,
            Some("RGB" | "DeviceRGB" | "CalRGB") => 3,
            Some("CMYK" | "DeviceCMYK") => 4,
            Some("I" | "Indexed") => 1,
            // A named resource: the caller may have put its component count
            // in scope.
            Some(name) => INLINE_IMAGE_COLOUR_SPACES.with(|c| c.borrow().get(name).copied())?,
            None => return None,
        }
    };
    let row_bits = (w as u64)
        .checked_mul(bpc as u64)?
        .checked_mul(components)?;
    let row_bytes = row_bits.div_ceil(8);
    let total = row_bytes.checked_mul(h as u64)?;
    usize::try_from(total).ok()
}

/// Find the EI operator in the input, which must be preceded by whitespace.
/// Returns the position of the whitespace before EI.
fn find_ei_operator(input: &[u8]) -> IResult<&[u8], usize> {
    for i in 0..input.len().saturating_sub(2) {
        // Check if we have whitespace followed by "EI"
        if is_whitespace(input[i]) && input.len() > i + 2 && &input[i + 1..i + 3] == b"EI" {
            // Check that EI is followed by whitespace, end of stream, or another operator
            if input.len() == i + 3 || is_whitespace_or_delimiter(input[i + 3]) {
                return Ok((input, i));
            }
        }
    }

    Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag)))
}

/// Check if a byte is whitespace (null, tab, LF, FF, CR, space — PDF spec Table 1).
fn is_whitespace(byte: u8) -> bool {
    matches!(byte, b'\x00' | b'\t' | b'\r' | b'\n' | b'\x0C' | b' ')
}

/// Check if a byte is whitespace or a PDF delimiter.
fn is_whitespace_or_delimiter(byte: u8) -> bool {
    is_whitespace(byte)
        || matches!(byte, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

// ── Nom-based operand skippers (test-only, superseded by raw variants) ─────

#[cfg(test)]
fn skip_operand_token(input: &[u8]) -> IResult<&[u8], ()> {
    if input.is_empty() {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Eof)));
    }

    match input[0] {
        b'0'..=b'9' | b'.' | b'+' | b'-' => skip_number(input),
        b'(' => skip_literal_string(input),
        b'<' if input.len() > 1 && input[1] == b'<' => skip_dict(input),
        b'<' => skip_hex_string(input),
        b'/' => skip_name(input),
        b'[' => skip_array(input),
        _ => Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Char))),
    }
}

#[cfg(test)]
fn skip_number(input: &[u8]) -> IResult<&[u8], ()> {
    let mut i = 0;
    if i < input.len() && (input[i] == b'+' || input[i] == b'-') {
        i += 1;
    }
    let start = i;
    let mut has_dot = false;
    while i < input.len() {
        if input[i].is_ascii_digit() {
            i += 1;
        } else if input[i] == b'.' && !has_dot {
            has_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if i == start {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Digit)));
    }
    Ok((&input[i..], ()))
}

#[cfg(test)]
fn skip_literal_string(input: &[u8]) -> IResult<&[u8], ()> {
    let mut i = 1; // past opening '('
    let mut depth: u32 = 1;
    while i < input.len() && depth > 0 {
        match input[i] {
            b'\\' if i + 1 < input.len() => i += 2,
            b'(' => {
                depth += 1;
                i += 1;
            },
            b')' => {
                depth -= 1;
                i += 1;
            },
            _ => i += 1,
        }
    }
    if depth != 0 {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Char)));
    }
    Ok((&input[i..], ()))
}

#[cfg(test)]
fn skip_hex_string(input: &[u8]) -> IResult<&[u8], ()> {
    let mut i = 1; // past opening '<'
    while i < input.len() {
        if input[i] == b'>' {
            return Ok((&input[i + 1..], ()));
        }
        i += 1;
    }
    Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Char)))
}

#[cfg(test)]
fn skip_name(input: &[u8]) -> IResult<&[u8], ()> {
    let mut i = 1; // past '/'
    while i < input.len() && !is_whitespace_or_delimiter(input[i]) {
        i += 1;
    }
    Ok((&input[i..], ()))
}

#[cfg(test)]
fn skip_array(input: &[u8]) -> IResult<&[u8], ()> {
    let mut i = 1; // past opening '['
    let mut depth: u32 = 1;
    while i < input.len() && depth > 0 {
        match input[i] {
            b'[' => {
                depth += 1;
                i += 1;
            },
            b']' => {
                depth -= 1;
                i += 1;
            },
            b'(' => {
                // Skip nested literal string
                i += 1;
                let mut str_depth: u32 = 1;
                while i < input.len() && str_depth > 0 {
                    match input[i] {
                        b'\\' if i + 1 < input.len() => i += 2,
                        b'(' => {
                            str_depth += 1;
                            i += 1;
                        },
                        b')' => {
                            str_depth -= 1;
                            i += 1;
                        },
                        _ => i += 1,
                    }
                }
            },
            b'<' if i + 1 < input.len() && input[i + 1] == b'<' => {
                // Skip nested dict <<...>>
                i += 2;
                let mut dict_depth: u32 = 1;
                while i + 1 < input.len() && dict_depth > 0 {
                    if input[i] == b'<' && input[i + 1] == b'<' {
                        dict_depth += 1;
                        i += 2;
                    } else if input[i] == b'>' && input[i + 1] == b'>' {
                        dict_depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            },
            b'<' => {
                // Skip nested hex string
                i += 1;
                while i < input.len() && input[i] != b'>' {
                    i += 1;
                }
                if i < input.len() {
                    i += 1;
                }
            },
            _ => i += 1,
        }
    }
    if depth != 0 {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Char)));
    }
    Ok((&input[i..], ()))
}

#[cfg(test)]
fn skip_dict(input: &[u8]) -> IResult<&[u8], ()> {
    let mut i = 2; // past opening '<<'
    let mut depth: u32 = 1;
    while i < input.len() && depth > 0 {
        if i + 1 < input.len() && input[i] == b'<' && input[i + 1] == b'<' {
            depth += 1;
            i += 2;
        } else if i + 1 < input.len() && input[i] == b'>' && input[i + 1] == b'>' {
            depth -= 1;
            i += 2;
        } else if input[i] == b'(' {
            // Skip literal string inside dict
            i += 1;
            let mut str_depth: u32 = 1;
            while i < input.len() && str_depth > 0 {
                match input[i] {
                    b'\\' if i + 1 < input.len() => i += 2,
                    b'(' => {
                        str_depth += 1;
                        i += 1;
                    },
                    b')' => {
                        str_depth -= 1;
                        i += 1;
                    },
                    _ => i += 1,
                }
            }
        } else if input[i] == b'<' {
            // Single '<' → hex string <...>
            i += 1;
            while i < input.len() && input[i] != b'>' {
                i += 1;
            }
            if i < input.len() {
                i += 1; // Skip closing '>'
            }
        } else {
            i += 1;
        }
    }
    if depth != 0 {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Char)));
    }
    Ok((&input[i..], ()))
}

// ── Byte-level graphics region scanner ─────────────────────────────────────
//
// Replaces the nom-based operand loop in parse_content_stream_text_only with
// raw index arithmetic. >80% of bytes in graphics-heavy streams are digits,
// dots, and whitespace for path coordinates — a tight match loop processes
// these at near-memcpy speed vs per-operand nom IResult dispatch.

/// Result of scanning a graphics region (outside BT/ET).
enum ScanResult<'a> {
    /// All data consumed, no more operators.
    EndOfData,
    /// Found a BT operator; `rest` points past "BT".
    FoundBT { rest: &'a [u8] },
    /// Found an inline image (BI); `rest` points past "BI".
    InlineImage { rest: &'a [u8] },
    /// Found a non-skippable operator; caller should backtrack to
    /// `operand_start` for full parsing. `after_op` points past the operator
    /// name (used as fallback if full parse fails).
    NeedFullParse {
        operand_start: &'a [u8],
        after_op: &'a [u8],
    },
    /// Found a non-skippable operator (BT/BI/Do/etc.) inside a deferred q/cm
    /// block. `deferred_start` points to the first deferred `q` so the caller
    /// can full-parse the q/cm/Q sequence to preserve CTM. `trigger_start`
    /// points to the operand_start of the triggering operator so the caller
    /// resumes scanning there (the next scan_graphics_region call will
    /// immediately return the trigger via FoundBT / InlineImage / NeedFullParse).
    DeferredThenText {
        deferred_start: &'a [u8],
        trigger_start: &'a [u8],
    },
    /// A simple no-operand operator that can be emitted directly without
    /// nom parsing. Used for unmatched Q (RestoreGraphicsState) to avoid
    /// expensive full-parse fallback.
    SimpleOp { op: Operator, rest: &'a [u8] },
    /// A `W` or `W*` outside any deferred `q`: `path` holds the path
    /// construction it applies to, before and after it, the clip operator
    /// itself and the operator that ends the path, where the clip begins,
    /// for the caller to parse and hand on; `rest` points past them.
    ClipPath { path: &'a [u8], rest: &'a [u8] },
}

/// Where the current path that the clip operator at `data[w_at]` applies to
/// begins: walking back over numbers and the path construction operators
/// (§8.5.2: `m l c v y h re`) to the operator before them. `None` when the
/// walk meets a byte no path holds (a string, a name, an array) or a comment
/// lies inside the path, where the walk cannot tell an operator from a word
/// of the comment. A comment before the path can only add path construction
/// to it, which makes the clip larger or unjudged, never hides more.
fn clip_path_start(data: &[u8], w_at: usize) -> Option<usize> {
    let mut j = w_at;
    let start = loop {
        while j > 0 && data[j - 1].is_ascii_whitespace() {
            j -= 1;
        }
        if j == 0 {
            break 0;
        }
        let c = data[j - 1];
        if c.is_ascii_alphabetic() || c == b'*' {
            let mut k = j;
            while k > 0 && (data[k - 1].is_ascii_alphabetic() || data[k - 1] == b'*') {
                k -= 1;
            }
            if matches!(&data[k..j], b"m" | b"l" | b"c" | b"v" | b"y" | b"h" | b"re") {
                j = k;
                continue;
            }
            break j;
        }
        if c.is_ascii_digit() || matches!(c, b'.' | b'-' | b'+') {
            while j > 0
                && (data[j - 1].is_ascii_digit() || matches!(data[j - 1], b'.' | b'-' | b'+'))
            {
                j -= 1;
            }
            continue;
        }
        return None;
    };
    // The walk passed over bytes a comment can hold only between the path's
    // start and the clip; a comment before the start ends the path there.
    if data[start..w_at].contains(&b'%') {
        return None;
    }
    Some(start)
}

/// Where the path that `W` or `W*` before `data[at]` marks as a clip goes on to (§8.5.4): the
/// end of its construction, and the end of the operator that paints or ends it. `None` for
/// the second when something else comes first, which no path holds (§8.2, Figure 9).
fn clip_path_end(data: &[u8], at: usize) -> (usize, Option<usize>) {
    let mut built = at;
    let mut i = at;
    loop {
        i = data.len() - skip_ws_and_comments(&data[i..]).len();
        let token = data[i..]
            .iter()
            .position(|&b| b.is_ascii_whitespace() || b"()<>[]{}/%".contains(&b))
            .map_or(data.len(), |n| i + n);
        match &data[i..token] {
            b"m" | b"l" | b"c" | b"v" | b"y" | b"h" | b"re" | b"W" | b"W*" => built = token,
            b"n" | b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*" | b"S" | b"s" => {
                return (built, Some(token));
            },
            number if is_plain_number(number) => {},
            _ => return (built, None),
        }
        i = token;
    }
}

/// Hand `handler` each operator of a clip's path, the clip itself and the operator that ends
/// the path, as far as `path` has them.
fn emit_clip_path<F>(path: &[u8], handler: &mut F) -> Result<()>
where
    F: FnMut(Operator) -> Result<()>,
{
    let mut remaining = path;
    loop {
        remaining = skip_ws_and_comments(remaining);
        if remaining.is_empty() {
            return Ok(());
        }
        match parse_operator_with_operands(remaining) {
            Ok((rest, op)) => {
                handler(op)?;
                remaining = rest;
            },
            // A path the full parser cannot read gives no clip: what it
            // read so far is left for the next painting operator to end.
            Err(_) => return Ok(()),
        }
    }
}

/// Parse exactly N float operands from a raw byte slice. Returns `None` when
/// the slice holds fewer, more, or anything but numbers: the caller then
/// takes the generic parser, which binds an operator's last operands.
#[inline]
fn parse_floats<const N: usize>(data: &[u8]) -> Option<[f32; N]> {
    // A non-ASCII byte can make the whole slice invalid UTF-8, which the
    // string form rejects outright; keep that answer by taking that form.
    if !data.is_ascii() {
        return parse_floats_str(data);
    }
    let mut result = [0.0f32; N];
    let mut rest = data;
    for val in &mut result {
        let start = rest.iter().position(|b| !b.is_ascii_whitespace())?;
        rest = &rest[start..];
        let end = rest
            .iter()
            .position(u8::is_ascii_whitespace)
            .unwrap_or(rest.len());
        *val = parse_number_bytes(&rest[..end])?;
        rest = &rest[end..];
    }
    // Exactly N: with more, the operator's operands are the last N, which
    // the generic parser binds (and reports).
    rest.iter().all(u8::is_ascii_whitespace).then_some(result)
}

/// The one name that `operands` holds, when it is a plain one: `/Name` with
/// nothing else in front or behind, no `#` escape and nothing outside ASCII.
/// Anything else is for the full parser.
fn plain_name_operand(operands: &[u8]) -> Option<String> {
    let name = operands.trim_ascii();
    let name = name.strip_prefix(b"/")?;
    if name.is_empty()
        || !name.is_ascii()
        || name
            .iter()
            .any(|&b| b == b'#' || is_whitespace_or_delimiter(b))
    {
        return None;
    }
    Some(String::from_utf8_lossy(name).into_owned())
}

/// All of `operands` as numbers, when every whitespace-separated token is a
/// plain number: the components of `sc`/`scn` and their stroke forms. A name
/// (a pattern), a string or anything else is for the full parser.
fn plain_number_operands(operands: &[u8]) -> Option<Vec<f32>> {
    if !operands.is_ascii() {
        return None;
    }
    operands
        .split(u8::is_ascii_whitespace)
        .filter(|token| !token.is_empty())
        .map(parse_number_bytes)
        .take(crate::limits::MAX_COLOUR_COMPONENTS)
        .collect()
}

/// Exactly `N` whitespace-separated numbers of `data` read through
/// `str::parse::<f32>`: the reference [`parse_floats`] must agree with.
fn parse_floats_str<const N: usize>(data: &[u8]) -> Option<[f32; N]> {
    let s = std::str::from_utf8(data).ok()?;
    let mut iter = s.split_ascii_whitespace();
    let mut result = [0.0f32; N];
    for val in &mut result {
        *val = iter.next()?.parse::<f32>().ok()?;
    }
    iter.next().is_none().then_some(result)
}

/// One number token as `str::parse::<f32>` reads it, without the UTF-8
/// check or the general float grammar for the PDF form (§7.3.3: an optional
/// sign, digits, an optional point and digits — no exponent).
///
/// Up to 15 digits are exact in an f64, and dividing by an exact power of
/// ten rounds once; narrowing to f32 rounds a second time, which can differ
/// from rounding the decimal straight to f32 only when the f64 lies on an
/// f32 rounding midpoint. Such a value, a longer token, and anything not in
/// the PDF form (an exponent, `inf`, a stray character) are read by
/// `str::parse`, so the answer is always the one it gives.
fn parse_number_bytes(token: &[u8]) -> Option<f32> {
    const POW10: [f64; 16] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    ];
    let slow = || std::str::from_utf8(token).ok()?.parse::<f32>().ok();
    let (negative, body) = match token.first() {
        Some(b'-') => (true, &token[1..]),
        Some(b'+') => (false, &token[1..]),
        _ => (false, token),
    };
    let mut mantissa: u64 = 0;
    let mut digits = 0usize;
    let mut fraction = 0usize;
    let mut seen_point = false;
    for &b in body {
        match b {
            b'0'..=b'9' => {
                digits += 1;
                if digits > 15 {
                    return slow();
                }
                mantissa = mantissa * 10 + u64::from(b - b'0');
                if seen_point {
                    fraction += 1;
                }
            },
            b'.' if !seen_point => seen_point = true,
            _ => return slow(),
        }
    }
    if digits == 0 {
        return slow();
    }
    // A mantissa that fits an f32's 24 bits over a power of ten up to 1e10:
    // both are exact in an f32, so one division rounds once, to the nearest
    // f32, which is what rounding the decimal itself gives. The common case.
    if mantissa <= (1 << 24) && fraction <= 10 {
        const POW10_F32: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];
        let value = mantissa as f32 / POW10_F32[fraction];
        return Some(if negative { -value } else { value });
    }
    let value = mantissa as f64 / POW10[fraction];
    let narrowed = value as f32;
    if narrowed.is_finite() && narrowed != 0.0 {
        // The f32 rounding midpoints either side of the result, exact in an
        // f64, and the f64's own spacing at `value`.
        let here = f64::from(narrowed);
        let up = (here + f64::from(narrowed.next_up())) / 2.0;
        let down = (here + f64::from(narrowed.next_down())) / 2.0;
        let spacing = value.next_up() - value;
        if (value - up).abs() <= spacing || (value - down).abs() <= spacing {
            return slow();
        }
    }
    Some(if negative { -narrowed } else { narrowed })
}

/// Parse 6 float operands from a raw byte slice (for inline `cm` parsing).
/// Returns None if the slice doesn't contain exactly 6 parseable numbers.
#[inline]
fn parse_six_floats(data: &[u8]) -> Option<(f32, f32, f32, f32, f32, f32)> {
    let f = parse_floats::<6>(data)?;
    Some((f[0], f[1], f[2], f[3], f[4], f[5]))
}

/// Byte-level check for pure graphics operators that can be skipped during
/// text-only extraction. Equivalent to [`is_skippable_graphics_op`] but
/// operates on raw `&[u8]` without UTF-8 conversion.
///
/// Includes the colour operators (rg/RG/g/G/k/K/cs/CS/sc/SC/scn/SCN):
/// skipping them here is only sound when the caller also guarantees a
/// matching `Q` will revert any colour change before it can reach a `BT`
/// (the `deferred_depth > 0` block in `scan_graphics_region`). Do not use
/// this predicate to decide skippability outside a deferred q/Q scope -
/// see [`is_color_op_bytes`] for that case.
fn is_skippable_graphics_op_bytes(op: &[u8]) -> bool {
    matches!(
        op,
        b"m" | b"l" | b"c" | b"v" | b"y" | b"h" | b"re"       // path construction
        | b"S" | b"s" | b"f" | b"F" | b"f*"                     // path painting
        | b"B" | b"B*" | b"b" | b"b*" | b"n"                    // path painting (fill+stroke)
        | b"W" | b"W*"                                           // clipping
        | b"w" | b"J" | b"j" | b"M" | b"d" | b"i" | b"ri" | b"sh" // non-text graphics state
        | b"rg" | b"RG" | b"g" | b"G" | b"k" | b"K"            // color (rgb/gray/cmyk)
        | b"cs" | b"CS" | b"sc" | b"SC" | b"scn" | b"SCN" // color space/components
    )
}

/// Byte-level check for operators that set persistent fill/stroke colour
/// state (rg/RG/g/G/k/K/cs/CS/sc/SC/scn/SCN).
///
/// Used at the *top level* of `scan_graphics_region` (deferred_depth == 0,
/// i.e. no enclosing unmatched `q`). Unlike pure path/paint/clip operators,
/// a colour change here is not reverted by anything before the next `BT` -
/// per ISO 32000-1:2008 SS8.4 the graphics state (including colour) persists
/// across BT/ET boundaries. Discarding it as "skippable" left GraphicsState
/// stuck at its default black whenever a document set fill colour before
/// opening the text object (a common pattern: BDC, colour, BT, Tf, Tm, Tj),
/// so text that should render in colour was extracted as black even though
/// the identical scn issued *inside* an already-open BT worked correctly.
fn is_color_op_bytes(op: &[u8]) -> bool {
    matches!(
        op,
        b"rg" | b"RG" | b"g" | b"G" | b"k" | b"K" | b"cs" | b"CS" | b"sc" | b"SC" | b"scn" | b"SCN"
    )
}

// ── Raw index-returning skip functions ─────────────────────────────────────
//
// Same logic as the nom-based skip_*() functions above, but return a new
// index position instead of IResult. On malformed input, Option variants
// return None so the caller can skip one byte (matching current error
// recovery).

fn skip_literal_string_raw(data: &[u8], mut i: usize) -> Option<usize> {
    i += 1; // past opening '('
    let mut depth: u32 = 1;
    while i < data.len() && depth > 0 {
        match data[i] {
            b'\\' if i + 1 < data.len() => i += 2,
            b'(' => {
                depth += 1;
                i += 1;
            },
            b')' => {
                depth -= 1;
                i += 1;
            },
            _ => i += 1,
        }
    }
    // Unterminated: the string runs to the end of the data (see
    // `parse_literal_string_fast`), so the skip ends there too.
    Some(i)
}

fn skip_hex_string_raw(data: &[u8], mut i: usize) -> Option<usize> {
    i += 1; // past opening '<'
    while i < data.len() {
        if data[i] == b'>' {
            return Some(i + 1);
        }
        i += 1;
    }
    // Unterminated: the string runs to the end of the data.
    Some(i)
}

#[inline]
fn skip_name_raw(data: &[u8], mut i: usize) -> usize {
    i += 1; // past '/'
    while i < data.len() && !is_whitespace_or_delimiter(data[i]) {
        i += 1;
    }
    i
}

fn skip_array_raw(data: &[u8], i: usize) -> Option<usize> {
    let mut pos = i + 1; // past opening '['
    let mut depth: u32 = 1;
    while pos < data.len() && depth > 0 {
        match data[pos] {
            b'[' => {
                depth += 1;
                pos += 1;
            },
            b']' => {
                depth -= 1;
                pos += 1;
            },
            // A comment is white space (§7.2.3): a `(` in it starts no string.
            b'%' => pos = skip_comment_raw(data, pos),
            b'(' => {
                pos += 1;
                let mut str_depth: u32 = 1;
                while pos < data.len() && str_depth > 0 {
                    match data[pos] {
                        b'\\' if pos + 1 < data.len() => pos += 2,
                        b'(' => {
                            str_depth += 1;
                            pos += 1;
                        },
                        b')' => {
                            str_depth -= 1;
                            pos += 1;
                        },
                        _ => pos += 1,
                    }
                }
            },
            // A dictionary, past its comments and strings as one outside
            // an array is skipped.
            b'<' if pos + 1 < data.len() && data[pos + 1] == b'<' => {
                pos = skip_dict_raw(data, pos).unwrap_or(data.len());
            },
            b'<' => {
                pos += 1;
                while pos < data.len() && data[pos] != b'>' {
                    pos += 1;
                }
                if pos < data.len() {
                    pos += 1;
                }
            },
            _ => pos += 1,
        }
    }
    // Unterminated: the array runs to the end of the data, as an
    // unterminated string does (see `skip_literal_string_raw`). Retrying one
    // byte on rescans the same tail from each `[`, quadratic in its length.
    Some(pos)
}

/// Past the comment at `i` (a `%`): to the end of its line, the end of
/// line itself left as the white space it is (§7.2.3).
fn skip_comment_raw(data: &[u8], mut i: usize) -> usize {
    while i < data.len() && data[i] != b'\n' && data[i] != b'\r' {
        i += 1;
    }
    i
}

fn skip_dict_raw(data: &[u8], i: usize) -> Option<usize> {
    let mut pos = i + 2; // past opening '<<'
    let mut depth: u32 = 1;
    while pos < data.len() && depth > 0 {
        if pos + 1 < data.len() && data[pos] == b'<' && data[pos + 1] == b'<' {
            depth += 1;
            pos += 2;
        } else if pos + 1 < data.len() && data[pos] == b'>' && data[pos + 1] == b'>' {
            depth -= 1;
            pos += 2;
        } else if data[pos] == b'%' {
            // A comment is white space (§7.2.3): a `(` in it starts no string.
            pos = skip_comment_raw(data, pos);
        } else if data[pos] == b'(' {
            pos += 1;
            let mut str_depth: u32 = 1;
            while pos < data.len() && str_depth > 0 {
                match data[pos] {
                    b'\\' if pos + 1 < data.len() => pos += 2,
                    b'(' => {
                        str_depth += 1;
                        pos += 1;
                    },
                    b')' => {
                        str_depth -= 1;
                        pos += 1;
                    },
                    _ => pos += 1,
                }
            }
        } else if data[pos] == b'<' {
            pos += 1;
            while pos < data.len() && data[pos] != b'>' {
                pos += 1;
            }
            if pos < data.len() {
                pos += 1;
            }
        } else {
            pos += 1;
        }
    }
    // Unterminated: the dictionary runs to the end of the data (see
    // `skip_array_raw`).
    Some(pos)
}

// ── Fast BT/ET block parser ────────────────────────────────────────────
//
// Hand-written byte-level parser for operators inside text blocks.
// Avoids the nom tokenizer overhead (~3-5x faster than parse_operator_with_operands)
// by parsing numbers inline, skipping indirect-reference lookahead, and matching
// operator names as raw bytes.

/// Operand type for the fast parser's operand stack.
/// Uses `f32` for numbers and `Vec<u8>` for strings to avoid full Object creation.
enum FastOperand {
    Number(f32),
    /// Raw string bytes (already decoded from literal or hex encoding)
    StringBytes(Vec<u8>),
    /// Name string (without leading `/`)
    Name(String),
    /// Array of TextElements (for TJ operator)
    TextArray(Vec<TextElement>),
}

/// Parse a float directly from bytes. Returns (value, bytes_consumed).
#[inline]
fn parse_float_fast(data: &[u8]) -> Option<(f32, usize)> {
    let mut i = 0;
    let negative = if i < data.len() && (data[i] == b'-' || data[i] == b'+') {
        let neg = data[i] == b'-';
        i += 1;
        neg
    } else {
        false
    };

    let start = i;
    let mut int_part: f64 = 0.0;
    while i < data.len() && data[i].is_ascii_digit() {
        int_part = int_part * 10.0 + (data[i] - b'0') as f64;
        i += 1;
    }

    let mut frac_part: f64 = 0.0;
    let mut frac_scale: f64 = 1.0;
    if i < data.len() && data[i] == b'.' {
        i += 1;
        while i < data.len() && data[i].is_ascii_digit() {
            frac_part = frac_part * 10.0 + (data[i] - b'0') as f64;
            frac_scale *= 10.0;
            i += 1;
        }
    }

    if i == start {
        return None; // no digits consumed
    }

    let value = int_part + frac_part / frac_scale;
    let value = if negative { -value } else { value };
    Some((value as f32, i))
}

/// Parse a literal string `(...)` from bytes. Returns (decoded_bytes, position_after_close_paren).
///
/// A string the data ends inside runs to the end of the data, and the
/// position returned is `data.len()`. §7.3.4.2 requires balanced
/// parentheses, so such a stream is corrupt from the opening `(` on and a
/// reader cannot know where the string was meant to end; pdf.js and MuPDF
/// both take the end of the data as its end and stop there. Reporting the
/// string as unparseable instead sent the caller into its one-byte-skip
/// recovery, and every later `(` in the tail rescanned to the end in turn —
/// quadratic in the tail, 55 s on one 425 KB file.
#[inline]
fn parse_literal_string_fast(data: &[u8], start: usize) -> Option<(Vec<u8>, usize)> {
    let mut i = start + 1; // past opening '('
    let mut depth: u32 = 1;

    // Fast path: scan for simple strings without escapes or nested parens.
    // Most PDF strings are simple ASCII text like "(Hello)" or single chars like "(A)".
    let scan_start = i;
    while i < data.len() {
        match data[i] {
            b')' => {
                // Simple string — no escapes, no nesting
                return Some((data[scan_start..i].to_vec(), i + 1));
            },
            // Escapes, nesting and an end-of-line marker (normalised below)
            // need the slow path.
            b'\\' | b'(' | b'\r' => break,
            _ => i += 1,
        }
    }

    // Slow path: the string has escapes, nested parentheses or a CR. Find
    // its end — an escape takes the byte after it, so an escaped parenthesis
    // neither opens nor closes — and decode what lies between with the
    // object layer's decoder, the one §7.3.4.2 reading of string syntax.
    let mut j = scan_start;
    while j < data.len() {
        match data[j] {
            b'\\' if j + 1 < data.len() => j += 2,
            b'(' => {
                depth += 1;
                j += 1;
            },
            b')' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
                j += 1;
            },
            _ => j += 1,
        }
    }
    // Balanced, or unterminated: either way the string is what was read and
    // the position is where reading stopped.
    let (inner_end, next) = if j < data.len() {
        (j, j + 1)
    } else {
        (data.len(), data.len())
    };
    Some((crate::parser::decode_literal_string_escapes(&data[scan_start..inner_end]), next))
}

/// Parse a hex string `<...>` from bytes. Returns (decoded_bytes, position_after_close_angle).
#[inline]
fn parse_hex_string_fast(data: &[u8], start: usize) -> Option<(Vec<u8>, usize)> {
    let mut i = start + 1; // past opening '<'
    let mut result = Vec::new();
    let mut high_nibble: Option<u8> = None;
    while i < data.len() {
        let b = data[i];
        if b == b'>' {
            // If odd number of hex digits, append 0 to make final byte
            if let Some(h) = high_nibble {
                result.push(h << 4);
            }
            return Some((result, i + 1));
        }
        if let Some(nibble) = hex_nibble(b) {
            match high_nibble {
                None => high_nibble = Some(nibble),
                Some(h) => {
                    result.push((h << 4) | nibble);
                    high_nibble = None;
                },
            }
        }
        // Skip whitespace and other non-hex chars
        i += 1;
    }
    // Unterminated: as for a literal string, the data's end is the string's
    // end and parsing stops there (§7.3.4.3 wants a closing `>`; pdf.js and
    // MuPDF read to the end when there is none).
    if let Some(h) = high_nibble {
        result.push(h << 4);
    }
    Some((result, i))
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parse a TJ array `[...]` from bytes. Returns (elements, position_after_close_bracket).
fn parse_tj_array_fast(data: &[u8], start: usize) -> Option<(Vec<TextElement>, usize)> {
    let mut i = start + 1; // past opening '['
    let mut elements = Vec::new();
    loop {
        // Skip whitespace
        while i < data.len() && is_whitespace(data[i]) {
            i += 1;
        }
        if i >= data.len() {
            return None;
        }

        match data[i] {
            b']' => return Some((elements, i + 1)),
            b'(' => {
                if let Some((bytes, end)) = parse_literal_string_fast(data, i) {
                    elements.push(TextElement::String(bytes));
                    i = end;
                } else {
                    return None;
                }
            },
            b'<' => {
                if let Some((bytes, end)) = parse_hex_string_fast(data, i) {
                    elements.push(TextElement::String(bytes));
                    i = end;
                } else {
                    return None;
                }
            },
            b'0'..=b'9' | b'.' | b'+' | b'-' => {
                if let Some((num, consumed)) = parse_float_fast(&data[i..]) {
                    elements.push(TextElement::Offset(num));
                    i += consumed;
                } else {
                    return None;
                }
            },
            _ => {
                // Skip unknown token
                i += 1;
            },
        }
    }
}

/// Parse a name `/Name` from bytes. Returns (name_string, position_after_name).
#[inline]
fn parse_name_fast(data: &[u8], start: usize) -> (String, usize) {
    let mut i = start + 1; // past '/'
    let name_start = i;
    while i < data.len() && !is_whitespace_or_delimiter(data[i]) {
        i += 1;
    }
    let name = crate::lexer::decode_name_bytes(&data[name_start..i]);
    (name, i)
}

/// Fast parser for a single operator inside a BT/ET text block.
///
/// Returns `Some((remaining_input, operator))` on success, `None` on failure
/// (caller should fall back to the generic `parse_operator_with_operands`).
fn parse_text_operator_fast(input: &[u8]) -> Option<(&[u8], Operator)> {
    let mut pos = 0;
    // Small inline operand stack (max 8 operands for any PDF operator)
    let mut operands: [Option<FastOperand>; 8] = [None, None, None, None, None, None, None, None];
    let mut op_count: usize = 0;

    loop {
        // Skip whitespace
        while pos < input.len() && is_whitespace(input[pos]) {
            pos += 1;
        }
        if pos >= input.len() {
            return None;
        }

        let b = input[pos];
        match b {
            // Number operand
            b'0'..=b'9' | b'.' | b'+' | b'-' => {
                // Quick check: a lone '-' or '+' followed by non-digit is not a number
                if (b == b'-' || b == b'+')
                    && (pos + 1 >= input.len()
                        || (!input[pos + 1].is_ascii_digit() && input[pos + 1] != b'.'))
                {
                    return None; // fallback
                }
                if let Some((num, consumed)) = parse_float_fast(&input[pos..]) {
                    if op_count < 8 {
                        operands[op_count] = Some(FastOperand::Number(num));
                        op_count += 1;
                    }
                    pos += consumed;
                } else {
                    return None;
                }
            },
            // Literal string
            b'(' => {
                if let Some((bytes, end)) = parse_literal_string_fast(input, pos) {
                    if op_count < 8 {
                        operands[op_count] = Some(FastOperand::StringBytes(bytes));
                        op_count += 1;
                    }
                    pos = end;
                } else {
                    return None;
                }
            },
            // Hex string
            b'<' => {
                // Check it's not a dict <<
                if pos + 1 < input.len() && input[pos + 1] == b'<' {
                    return None; // dict — fall back to generic parser
                }
                if let Some((bytes, end)) = parse_hex_string_fast(input, pos) {
                    if op_count < 8 {
                        operands[op_count] = Some(FastOperand::StringBytes(bytes));
                        op_count += 1;
                    }
                    pos = end;
                } else {
                    return None;
                }
            },
            // Name
            b'/' => {
                let (name, end) = parse_name_fast(input, pos);
                if op_count < 8 {
                    operands[op_count] = Some(FastOperand::Name(name));
                    op_count += 1;
                }
                pos = end;
            },
            // Array (for TJ)
            b'[' => {
                if let Some((elements, end)) = parse_tj_array_fast(input, pos) {
                    if op_count < 8 {
                        operands[op_count] = Some(FastOperand::TextArray(elements));
                        op_count += 1;
                    }
                    pos = end;
                } else {
                    return None;
                }
            },
            // Operator name
            c if c.is_ascii_alphabetic() || c == b'\'' || c == b'"' || c == b'*' => {
                let op_start = pos;
                while pos < input.len()
                    && (input[pos].is_ascii_alphanumeric()
                        || input[pos] == b'\''
                        || input[pos] == b'"'
                        || input[pos] == b'*')
                {
                    pos += 1;
                }
                let op_bytes = &input[op_start..pos];
                let rest = &input[pos..];

                // Keywords that are operands, not operators
                if op_bytes == b"true" || op_bytes == b"false" || op_bytes == b"null" {
                    // These are operand values — skip them (rare in text blocks)
                    continue;
                }

                // Operands that are not exactly the operator's go to the
                // generic parser, which binds the last ones and reports.
                if !fast_operands_fit(op_bytes, &operands, op_count) {
                    return None;
                }

                // Match operator and build typed variant
                let operator = match op_bytes {
                    b"ET" => Operator::EndText,
                    b"BT" => Operator::BeginText,
                    b"Tf" => {
                        let font = match &operands[0] {
                            Some(FastOperand::Name(n)) => n.clone(),
                            _ => String::new(),
                        };
                        let size = match &operands[1] {
                            Some(FastOperand::Number(n)) => *n,
                            // Font name might be in slot 0 and size in slot 1,
                            // but if only one operand, try it as the font name
                            _ => 12.0,
                        };
                        Operator::Tf { font, size }
                    },
                    b"Td" => {
                        let tx = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        let ty = match &operands[1] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::Td { tx, ty }
                    },
                    b"TD" => {
                        let tx = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        let ty = match &operands[1] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::TD { tx, ty }
                    },
                    b"Tm" => {
                        let get_n = |i: usize, def: f32| match &operands[i] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => def,
                        };
                        Operator::Tm {
                            a: get_n(0, 1.0),
                            b: get_n(1, 0.0),
                            c: get_n(2, 0.0),
                            d: get_n(3, 1.0),
                            e: get_n(4, 0.0),
                            f: get_n(5, 0.0),
                        }
                    },
                    b"T*" => Operator::TStar,
                    b"Tj" => {
                        let text = match operands[0].take() {
                            Some(FastOperand::StringBytes(b)) => b,
                            _ => Vec::new(),
                        };
                        Operator::Tj { text }
                    },
                    b"TJ" => {
                        let array = match operands[0].take() {
                            Some(FastOperand::TextArray(a)) => a,
                            _ => Vec::new(),
                        };
                        Operator::TJ { array }
                    },
                    b"'" => {
                        let text = match operands[0].take() {
                            Some(FastOperand::StringBytes(b)) => b,
                            _ => Vec::new(),
                        };
                        Operator::Quote { text }
                    },
                    b"\"" => {
                        let word_space = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        let char_space = match &operands[1] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        let text = match operands[2].take() {
                            Some(FastOperand::StringBytes(b)) => b,
                            _ => Vec::new(),
                        };
                        Operator::DoubleQuote {
                            word_space,
                            char_space,
                            text,
                        }
                    },
                    b"Tc" => {
                        let char_space = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::Tc { char_space }
                    },
                    b"Tw" => {
                        let word_space = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::Tw { word_space }
                    },
                    b"Tz" => {
                        let scale = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 100.0,
                        };
                        Operator::Tz { scale }
                    },
                    b"TL" => {
                        let leading = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::TL { leading }
                    },
                    b"Tr" => match &operands[0] {
                        Some(FastOperand::Number(n))
                            if (0.0..=7.0).contains(n) && n.fract() == 0.0 =>
                        {
                            Operator::Tr { render: *n as u8 }
                        },
                        // No mode: the full parser reads and skips it.
                        _ => return None,
                    },
                    b"Ts" => {
                        let rise = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::Ts { rise }
                    },
                    b"q" => Operator::SaveState,
                    b"Q" => Operator::RestoreState,
                    b"cm" => {
                        let get_n = |i: usize, def: f32| match &operands[i] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => def,
                        };
                        Operator::Cm {
                            a: get_n(0, 1.0),
                            b: get_n(1, 0.0),
                            c: get_n(2, 0.0),
                            d: get_n(3, 1.0),
                            e: get_n(4, 0.0),
                            f: get_n(5, 0.0),
                        }
                    },
                    b"rg" => {
                        let get_n = |i: usize| match &operands[i] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::SetFillRgb {
                            r: get_n(0),
                            g: get_n(1),
                            b: get_n(2),
                        }
                    },
                    b"RG" => {
                        let get_n = |i: usize| match &operands[i] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::SetStrokeRgb {
                            r: get_n(0),
                            g: get_n(1),
                            b: get_n(2),
                        }
                    },
                    b"g" => {
                        let gray = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::SetFillGray { gray }
                    },
                    b"G" => {
                        let gray = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::SetStrokeGray { gray }
                    },
                    b"k" => {
                        let get_n = |i: usize| match &operands[i] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::SetFillCmyk {
                            c: get_n(0),
                            m: get_n(1),
                            y: get_n(2),
                            k: get_n(3),
                        }
                    },
                    b"K" => {
                        let get_n = |i: usize| match &operands[i] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::SetStrokeCmyk {
                            c: get_n(0),
                            m: get_n(1),
                            y: get_n(2),
                            k: get_n(3),
                        }
                    },
                    b"cs" => {
                        let name = match &operands[0] {
                            Some(FastOperand::Name(n)) => name_in_state(n.to_string()),
                            _ => "DeviceGray".to_string(),
                        };
                        Operator::SetFillColorSpace { name }
                    },
                    b"CS" => {
                        let name = match &operands[0] {
                            Some(FastOperand::Name(n)) => name_in_state(n.to_string()),
                            _ => "DeviceGray".to_string(),
                        };
                        Operator::SetStrokeColorSpace { name }
                    },
                    b"sc" => {
                        let components: Vec<f32> = operands[..op_count]
                            .iter()
                            .filter_map(|o| match o {
                                Some(FastOperand::Number(n)) => Some(*n),
                                _ => None,
                            })
                            .collect();
                        Operator::SetFillColor { components }
                    },
                    b"SC" => {
                        let components: Vec<f32> = operands[..op_count]
                            .iter()
                            .filter_map(|o| match o {
                                Some(FastOperand::Number(n)) => Some(*n),
                                _ => None,
                            })
                            .collect();
                        Operator::SetStrokeColor { components }
                    },
                    b"scn" => {
                        let name = match &operands[op_count.saturating_sub(1)] {
                            Some(FastOperand::Name(n)) => Some(n.clone()),
                            _ => None,
                        };
                        let components: Vec<f32> = operands[..op_count]
                            .iter()
                            .filter_map(|o| match o {
                                Some(FastOperand::Number(n)) => Some(*n),
                                _ => None,
                            })
                            .collect();
                        Operator::SetFillColorN {
                            components,
                            name: name.map(|name| Box::new(name_in_state(name))),
                        }
                    },
                    b"SCN" => {
                        let name = match &operands[op_count.saturating_sub(1)] {
                            Some(FastOperand::Name(n)) => Some(n.clone()),
                            _ => None,
                        };
                        let components: Vec<f32> = operands[..op_count]
                            .iter()
                            .filter_map(|o| match o {
                                Some(FastOperand::Number(n)) => Some(*n),
                                _ => None,
                            })
                            .collect();
                        Operator::SetStrokeColorN {
                            components,
                            name: name.map(|name| Box::new(name_in_state(name))),
                        }
                    },
                    b"gs" => {
                        let dict_name = match &operands[0] {
                            Some(FastOperand::Name(n)) => n.clone(),
                            _ => String::new(),
                        };
                        Operator::SetExtGState { dict_name }
                    },
                    b"Do" => {
                        // See the nom-parser "Do" arm in `build_operator` for why
                        // this reads the last operand, not operands[0].
                        let name = match &operands[op_count.saturating_sub(1)] {
                            Some(FastOperand::Name(n)) => n.clone(),
                            _ => String::new(),
                        };
                        Operator::Do { name }
                    },
                    b"w" => {
                        let width = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 1.0,
                        };
                        Operator::SetLineWidth { width }
                    },
                    b"J" => {
                        let cap_style = match &operands[0] {
                            Some(FastOperand::Number(n)) => line_style(*n),
                            _ => 0,
                        };
                        Operator::SetLineCap { cap_style }
                    },
                    b"j" => {
                        let join_style = match &operands[0] {
                            Some(FastOperand::Number(n)) => line_style(*n),
                            _ => 0,
                        };
                        Operator::SetLineJoin { join_style }
                    },
                    b"i" => {
                        let tolerance = match &operands[0] {
                            Some(FastOperand::Number(n)) => *n,
                            _ => 0.0,
                        };
                        Operator::SetFlatness { tolerance }
                    },
                    _ => {
                        // Unknown operator inside BT/ET — fall back to generic parser
                        return None;
                    },
                };

                return Some((rest, operator));
            },
            _ => {
                // Unknown byte — fall back to generic parser
                return None;
            },
        }
    }
}

// Byte classification for fast graphics scanning.
// 0 = skip (whitespace, digits, dot, sign) — bulk-skippable
// 1 = alpha/quote/star — operator start
// 2 = '(' — literal string start
// 3 = '<' — hex string or dict start
// 4 = '[' — array start
// 5 = '/' — name start
// 6 = '%' — comment start
// 7 = other (unknown byte)
const SCAN_SKIP: u8 = 0;
const SCAN_ALPHA: u8 = 1;
const SCAN_PAREN: u8 = 2;
const SCAN_ANGLE: u8 = 3;
const SCAN_BRACKET: u8 = 4;
const SCAN_SLASH: u8 = 5;
const SCAN_PERCENT: u8 = 6;
const SCAN_OTHER: u8 = 7;

static BYTE_CLASS: [u8; 256] = {
    let mut t = [SCAN_OTHER; 256];
    // Whitespace
    t[b' ' as usize] = SCAN_SKIP;
    t[b'\t' as usize] = SCAN_SKIP;
    t[b'\n' as usize] = SCAN_SKIP;
    t[b'\r' as usize] = SCAN_SKIP;
    t[0x00] = SCAN_SKIP; // null
    t[0x0C] = SCAN_SKIP; // form feed
                         // Digits
    t[b'0' as usize] = SCAN_SKIP;
    t[b'1' as usize] = SCAN_SKIP;
    t[b'2' as usize] = SCAN_SKIP;
    t[b'3' as usize] = SCAN_SKIP;
    t[b'4' as usize] = SCAN_SKIP;
    t[b'5' as usize] = SCAN_SKIP;
    t[b'6' as usize] = SCAN_SKIP;
    t[b'7' as usize] = SCAN_SKIP;
    t[b'8' as usize] = SCAN_SKIP;
    t[b'9' as usize] = SCAN_SKIP;
    // Number punctuation
    t[b'.' as usize] = SCAN_SKIP;
    t[b'+' as usize] = SCAN_SKIP;
    t[b'-' as usize] = SCAN_SKIP;
    // Alpha (uppercase)
    let mut c = b'A';
    while c <= b'Z' {
        t[c as usize] = SCAN_ALPHA;
        c += 1;
    }
    // Alpha (lowercase)
    c = b'a';
    while c <= b'z' {
        t[c as usize] = SCAN_ALPHA;
        c += 1;
    }
    // Quote/star operators
    t[b'\'' as usize] = SCAN_ALPHA;
    t[b'"' as usize] = SCAN_ALPHA;
    t[b'*' as usize] = SCAN_ALPHA;
    // Delimiters
    t[b'(' as usize] = SCAN_PAREN;
    t[b'<' as usize] = SCAN_ANGLE;
    t[b'[' as usize] = SCAN_BRACKET;
    t[b'/' as usize] = SCAN_SLASH;
    t[b'%' as usize] = SCAN_PERCENT;
    t
};

fn scan_graphics_region<'a>(data: &'a [u8]) -> ScanResult<'a> {
    let mut i: usize = 0;
    let mut operand_start: usize = 0;
    let mut deferred_depth: u32 = 0;
    let mut deferred_start: usize = 0;
    let len = data.len();

    loop {
        // Bulk-skip whitespace, digits, dots, signs — the most common bytes in graphics streams
        while i < len && BYTE_CLASS[data[i] as usize] == SCAN_SKIP {
            i += 1;
        }
        if i >= len {
            // Operands that no operator takes, such as a string that is never
            // closed, hold what was meant to be the rest of the content.
            if !skip_ws_and_comments(&data[operand_start.min(len)..]).is_empty() {
                note_content_left_unread();
            }
            return ScanResult::EndOfData;
        }

        match BYTE_CLASS[data[i] as usize] {
            SCAN_ALPHA => {
                let first_byte = data[i];
                let second_is_non_alpha =
                    i + 1 >= len || BYTE_CLASS[data[i + 1] as usize] != SCAN_ALPHA;

                // A clip outside any deferred `q` is handed on with its path:
                // it bounds the text drawn after it (§8.5.4). Inside a
                // deferred `q` it is read again with the block when the block
                // holds text, and restored by its `Q` when it does not.
                if first_byte == b'W' && deferred_depth == 0 {
                    let star = i + 1 < len && data[i + 1] == b'*';
                    let end = i + 1 + usize::from(star);
                    if end >= len || BYTE_CLASS[data[end] as usize] != SCAN_ALPHA {
                        if let Some(start) = clip_path_start(data, i) {
                            let (built, ended) = clip_path_end(data, end);
                            let end = ended.unwrap_or(built);
                            return ScanResult::ClipPath {
                                path: &data[start..end],
                                rest: &data[end..],
                            };
                        }
                    }
                }

                // Fast path for common single-char skippable operators.
                // Avoids reading the full operator name and is_skippable check.
                // Path: m(moveto), l(lineto), c(curveto), v/y(curves), h(close)
                // Paint: f/F(fill), B/b(fill+stroke), S/s(stroke), n(endpath), W(clip)
                // State: w(linewidth), d(dash), i(flatness), J/j(cap/join), M(miter)
                // Note: q/Q excluded (need deferred depth tracking). g/G/k/K
                // (gray/cmyk fill-color) also excluded - they mutate persistent
                // colour state that must reach a later BT/Tj when found outside
                // a q/Q scope (see is_color_op_bytes below); they fall through to
                // the slow alpha-scan path so that check can see them.
                if second_is_non_alpha
                    && matches!(
                        first_byte,
                        b'm' | b'l'
                            | b'c'
                            | b'v'
                            | b'y'
                            | b'h'
                            | b'f'
                            | b'F'
                            | b'B'
                            | b'b'
                            | b'S'
                            | b's'
                            | b'n'
                            | b'W'
                            | b'w'
                            | b'd'
                            | b'i'
                            | b'J'
                            | b'j'
                            | b'M'
                    )
                {
                    i += 1;
                    operand_start = i;
                    continue;
                }

                let op_start = i;
                while i < len
                    && (data[i].is_ascii_alphanumeric()
                        || data[i] == b'\''
                        || data[i] == b'"'
                        || data[i] == b'*')
                {
                    i += 1;
                }
                let op = &data[op_start..i];

                // Keyword operands — not operators
                if op == b"true" || op == b"false" || op == b"null" {
                    continue;
                }

                if op == b"q" {
                    if deferred_depth == 0 {
                        deferred_start = operand_start;
                    }
                    deferred_depth += 1;
                    operand_start = i;
                    continue;
                } else if op == b"Q" {
                    if deferred_depth > 0 {
                        deferred_depth -= 1;
                        operand_start = i;
                        continue;
                    }
                    // Unmatched Q outside deferred — emit directly.
                    // Q has no operands; NeedFullParse invokes full nom parser
                    // for a trivial no-operand op (116K triggers for Penrose).
                    return ScanResult::SimpleOp {
                        op: Operator::RestoreState,
                        rest: &data[i..],
                    };
                } else if deferred_depth > 0 {
                    // Inside a deferred q block — check if this op needs flushing
                    if op == b"cm" || op == b"gs" || is_skippable_graphics_op_bytes(op) {
                        operand_start = i;
                        continue;
                    }
                    return ScanResult::DeferredThenText {
                        deferred_start: &data[deferred_start..],
                        trigger_start: &data[operand_start..],
                    };
                } else if op == b"BT" {
                    return ScanResult::FoundBT { rest: &data[i..] };
                } else if op == b"BI" {
                    return ScanResult::InlineImage { rest: &data[i..] };
                } else if op == b"cm" {
                    // ConcatMatrix: parse 6 floats inline to avoid nom overhead
                    // (171K triggers/PDF for Murphy). Falls back to NeedFullParse
                    // on malformed operands.
                    if let Some((a, b, c, d, e, f)) =
                        parse_six_floats(&data[operand_start..op_start])
                    {
                        return ScanResult::SimpleOp {
                            op: Operator::Cm { a, b, c, d, e, f },
                            rest: &data[i..],
                        };
                    }
                    return ScanResult::NeedFullParse {
                        operand_start: &data[operand_start..],
                        after_op: &data[i..],
                    };
                } else if is_color_op_bytes(op) {
                    // Outside any q/Q scope (deferred_depth == 0) nothing
                    // will revert this colour change before the next BT -
                    // route through the full parser so the handler applies
                    // it to GraphicsState instead of silently dropping it.
                    return ScanResult::NeedFullParse {
                        operand_start: &data[operand_start..],
                        after_op: &data[i..],
                    };
                } else if is_skippable_graphics_op_bytes(op) {
                    operand_start = i;
                    continue;
                } else {
                    return ScanResult::NeedFullParse {
                        operand_start: &data[operand_start..],
                        after_op: &data[i..],
                    };
                }
            },

            SCAN_PAREN => match skip_literal_string_raw(data, i) {
                Some(end) => {
                    i = end;
                },
                None => {
                    i += 1;
                },
            },

            SCAN_ANGLE => {
                if i + 1 < len && data[i + 1] == b'<' {
                    match skip_dict_raw(data, i) {
                        Some(end) => {
                            i = end;
                        },
                        None => {
                            i += 1;
                        },
                    }
                } else {
                    match skip_hex_string_raw(data, i) {
                        Some(end) => {
                            i = end;
                        },
                        None => {
                            i += 1;
                        },
                    }
                }
            },

            SCAN_BRACKET => match skip_array_raw(data, i) {
                Some(end) => {
                    i = end;
                },
                None => {
                    i += 1;
                },
            },

            SCAN_SLASH => {
                i = skip_name_raw(data, i);
            },

            SCAN_PERCENT => {
                while i < len && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            },

            _ => {
                i += 1;
            },
        }
    }
}

#[cfg(test)]
// Tests intentionally pin the deprecated `parse_content_stream_text_only`.
#[allow(deprecated)]
mod tests {
    /// The plain scan the table-driven one replaced: byte by byte, no tables.
    fn scan_text_object_reference(data: &[u8]) -> (Option<usize>, Vec<(usize, usize)>) {
        let mut ops = Vec::new();
        let mut from = 0;
        let mut i = 0;
        while i + 1 < data.len() {
            if data[i] == b'E' && data[i + 1] == b'T' {
                let before_ok = i == 0
                    || data[i - 1].is_ascii_whitespace()
                    || data[i - 1] == b')'
                    || data[i - 1] == b'>';
                let after_ok =
                    i + 2 >= data.len() || data[i + 2].is_ascii_whitespace() || data[i + 2] == b'%';
                if before_ok && after_ok {
                    return (Some(i + 2), ops);
                }
            }
            if data[i] == b'(' {
                i += 1;
                let mut depth = 1;
                while i < data.len() && depth > 0 {
                    match data[i] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        b'\\' => i += 1,
                        _ => {},
                    }
                    i += 1;
                }
                continue;
            }
            if data[i] == b'<' && (i + 1 >= data.len() || data[i + 1] != b'<') {
                i += 1;
                while i < data.len() && data[i] != b'>' {
                    i += 1;
                }
                if i < data.len() {
                    i += 1;
                }
                continue;
            }
            if data[i].is_ascii_alphabetic()
                && (i == 0
                    || data[i - 1].is_ascii_whitespace()
                    || data[i - 1] == 0
                    || matches!(data[i - 1], b')' | b']' | b'>'))
            {
                let mut j = i;
                while j < data.len() && (data[j].is_ascii_alphanumeric() || data[j] == b'*') {
                    j += 1;
                }
                if j >= data.len() || is_whitespace_or_delimiter(data[j]) {
                    if is_path_state_operator(&data[i..j]) {
                        ops.push((from, j));
                    }
                    from = j;
                }
                if &data[i..j] != b"ET" {
                    i = j;
                    continue;
                }
            }
            i += 1;
        }
        (None, ops)
    }

    /// The scan agrees with the plain scan where it matters on text objects
    /// built at random from the shapes that matter: strings holding operator
    /// names, hex strings, arrays, names, comments, compact operators, `ET`
    /// look-alikes and openers hidden behind a digit. The end is the same, and
    /// so is the end of every colour or line-state operator found; where the
    /// operands begin is checked on well-formed input below.
    #[test]
    fn test_the_text_scan_agrees_with_the_plain_scan_on_where_things_end() {
        #[rustfmt::skip]
        let pieces: [&[u8]; 34] = [
            b"0 g", b"1 0 0 rg", b"0 0 1 RG", b"/F1 12 Tf", b"(x)", b"(a \\) rg)", b"<41>",
            b"[(a) 5 (b)]", b"TJ", b"Tj", b"/CS0 cs", b"0.5 1 0 scn", b"1 w", b"[3 1] 0 d", b"2 M",
            b"/GS1 gs", b"1BT", b"T*", b"rg/F1", b"Tf(x)Tj", b"%c\n", b"<<", b"1 j", b"ET", b"ETx",
            b"xET", b"BT", b"\0", b"Tc", b"Tm", b"(", b"<", b"E", b"g",
        ];
        let seps: [&[u8]; 6] = [b" ", b"\n", b"", b"\r\n", b" ", b"\t"];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..30_000 {
            let mut data = Vec::new();
            for _ in 0..(1 + next() % 24) {
                data.extend_from_slice(pieces[(next() % pieces.len() as u64) as usize]);
                data.extend_from_slice(seps[(next() % seps.len() as u64) as usize]);
            }
            let (rest, ranges) = scan_text_object(&data);
            let (expected_end, expected_ranges) = scan_text_object_reference(&data);
            let text = String::from_utf8_lossy(&data);
            assert_eq!(rest.map(|r| data.len() - r.len()), expected_end, "{text}");
            // Without an `ET` the ranges are not used (the object is read past, as
            // an unended one), and the plain scan stops a byte early, so a
            // final one-letter operator is the one place the two differ.
            if expected_end.is_some() {
                let ends: Vec<usize> = ranges.iter().map(|r| r.1).collect();
                let expected_ends: Vec<usize> = expected_ranges.iter().map(|r| r.1).collect();
                assert_eq!(ends, expected_ends, "{text}");
                for &(start, end) in &ranges {
                    assert!(start < end, "{text}");
                }
            }
        }
    }

    /// On well-formed text objects (every operator after its operands) the
    /// scan gives the plain scan's ranges exactly, operands included.
    /// Closing brackets with no opener before many colour operators must not
    /// make each operator walk back over all of them again.
    #[test]
    fn test_the_text_scan_stays_linear_with_unmatched_brackets_before_state_operators() {
        let mut data = b"] ".repeat(100_000);
        for _ in 0..100_000 {
            data.extend_from_slice(b"0 g ");
        }
        data.extend_from_slice(b"ET");
        let started = crate::test_clock::thread_cpu();
        let (rest, ranges) = scan_text_object(&data);
        assert!(
            crate::test_clock::thread_cpu()
                .saturating_sub(started)
                .as_secs()
                < 5,
            "the scan is not linear"
        );
        assert!(rest.is_some());
        assert_eq!(ranges.len(), 100_000);
        // Each range holds its own operand and operator, no more.
        assert_eq!(&data[ranges[1].0..ranges[1].1], b" 0 g");
    }

    #[test]
    fn test_the_text_scan_finds_the_operands_of_each_state_operator() {
        #[rustfmt::skip]
        let groups: [&[u8]; 22] = [
            b"0 g", b"1 0 0 rg", b"0 0 1 RG", b"/F1 12 Tf", b"(x) Tj", b"(a \\) rg) Tj", b"<41> Tj",
            b"[(a) 5 (b)] TJ", b"/CS0 cs", b"0.5 1 0 scn", b"1 w", b"[3 1] 0 d", b"2 M", b"/GS1 gs",
            b"T*", b"1 j", b"12 TL", b"0 Tc", b"1 0 0 1 5 5 Tm", b"0.25 K", b"1 J", b"-1.5 +2 .5 Td",
        ];
        let seps: [&[u8]; 4] = [b" ", b"\n", b"\r\n", b"\t"];
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20_000 {
            let mut data = Vec::new();
            for _ in 0..(1 + next() % 20) {
                data.extend_from_slice(seps[(next() % seps.len() as u64) as usize]);
                data.extend_from_slice(groups[(next() % groups.len() as u64) as usize]);
            }
            data.extend_from_slice(b" ET");
            let (rest, ranges) = scan_text_object(&data);
            let (expected_end, expected_ranges) = scan_text_object_reference(&data);
            let text = String::from_utf8_lossy(&data);
            assert_eq!(rest.map(|r| data.len() - r.len()), expected_end, "{text}");
            assert_eq!(ranges, expected_ranges, "{text}");
        }
    }

    /// A text object that sets a colour or line state outside its strings is
    /// told from one that only shows text, and its end is found either way.
    #[test]
    fn test_a_text_object_is_scanned_for_the_state_it_sets() {
        let sets = |s: &[u8]| !scan_text_object(s).1.is_empty();
        assert!(sets(b" 0 0 0 rg /F1 12 Tf (x) Tj ET"));
        assert!(sets(b" /F1 12 Tf 0.5 g (x) Tj ET"));
        assert!(sets(b" /CS0 cs 1 0 0 scn (x) Tj ET"));
        assert!(sets(b" [(a) 5 (b)] TJ 2 w ET"));
        assert!(sets(b" /GS1 gs (x) Tj ET"));
        assert!(sets(b" (x) Tj 1 0 0 RG ET"));
        // Written without white space after the operator, as some producers do.
        assert!(sets(b" 0 g/F1 12 Tf(x)Tj ET"));
        assert!(sets(b" 1 0 0 rg(x)Tj ET"));
        assert!(sets(b" 3 w[(a)]TJ ET"));
        assert!(sets(b" /GS1 gs<41>Tj ET"));
        // The line parameters that also reach the paths after the object.
        assert!(sets(b" [3 1] 0 d (x) Tj ET"));
        assert!(sets(b" 2 M (x) Tj ET"));
        assert!(sets(b" 1 J (x) Tj ET"));
        assert!(sets(b" 1 j (x) Tj ET"));
        // Shows text only, whatever the text says.
        assert!(!sets(b" /F1 12 Tf (1 0 0 rg) Tj ET"));
        assert!(!sets(b" /F1 12 Tf <726720> Tj ET"));
        assert!(!sets(b" /F1 12 Tf 10 20 Td [(a g) -50 (b)] TJ T* ET"));
        assert!(!sets(b" /F1 12 Tf (a \\) rg) Tj ET"));
        // An operator that only starts with the letters of one is not it.
        assert!(!sets(b" /F1 12 Tf 1 Tr 3 Tc 2 Ts ET"));
        // The end is found, and what follows it is what is returned.
        assert_eq!(scan_text_object(b" (x) Tj ET 1 0 0 rg").0, Some(&b" 1 0 0 rg"[..]));
        assert_eq!(scan_text_object(b" (x) Tj 1 0 0 rg").0, None);
        // A state operator after the last ET of a text object is not its own.
        assert!(scan_text_object(b" (x) Tj ET 1 0 0 rg").1.is_empty());
        // Each state operator is a range with its operands, in order, and
        // the text between them is not in any.
        let text = b" 0 g /F1 12 Tf (x) Tj 2 w ET";
        let ranges = scan_text_object(text).1;
        let seen: Vec<&[u8]> = ranges.iter().map(|&(s, e)| &text[s..e]).collect();
        assert_eq!(seen, vec![&b" 0 g"[..], &b" 2 w"[..]]);
    }

    /// The number reader gives the f32 that `str::parse` gives, bit for bit,
    /// for decimals of every shape the exact shortcut and the slower paths
    /// take.
    #[test]
    fn test_a_number_reads_as_the_nearest_f32_whatever_path_reads_it() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut tokens: Vec<String> = [
            "0",
            "-0",
            ".5",
            "5.",
            "-.25",
            "+7",
            "0.1",
            "16777216",
            "16777217",
            "123456789012345",
            "0.0000000001",
            "0.00000000001",
            "1.6777216",
            "0.000016777216",
            "16777216.0",
            "16777217.0",
            "0.30000001192092896",
            "1.0000001",
            "3.4028235e38",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        for _ in 0..20_000 {
            let digits = 1 + (next() % 15) as usize;
            let mut int_part = String::new();
            for _ in 0..digits {
                int_part.push(char::from(b'0' + (next() % 10) as u8));
            }
            let point = (next() % (digits as u64 + 1)) as usize;
            let (a, b) = int_part.split_at(point);
            let sign = if next() % 2 == 0 { "-" } else { "" };
            tokens.push(format!("{sign}{a}.{b}"));
            tokens.push(format!("{sign}{int_part}"));
        }
        for token in &tokens {
            let expected = token.parse::<f32>().ok();
            let got = parse_number_bytes(token.as_bytes());
            assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits), "{token}");
        }
    }

    #[test]
    fn test_a_long_run_of_null_bytes_is_read_once_as_white_space() {
        let mut data = b"q".to_vec();
        data.extend(std::iter::repeat_n(0u8, 8 * 1024 * 1024));
        data.extend_from_slice(b"Q");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(parse_content_stream(&data).map(|ops| ops.len()));
        });
        let read = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("a run of null bytes was not read within 60 s");
        assert_eq!(read.unwrap(), 2);
    }

    #[test]
    fn test_a_null_byte_separates_tokens_like_any_white_space() {
        let ops = parse_content_stream(b"\0q\0\x001\x000\x000\x00rg\0% Q\n\0Q\0").unwrap();
        assert!(matches!(ops[0], Operator::SaveState));
        assert!(matches!(ops[1], Operator::SetFillRgb { .. }));
        assert!(matches!(ops[2], Operator::RestoreState));
        assert_eq!(ops.len(), 3);
    }

    #[test]
    fn test_every_operator_reader_gets_through_a_long_run_of_null_bytes() {
        type Reader = fn(&[u8]) -> Result<Vec<Operator>>;
        let readers: [(&str, Reader); 3] = [
            ("paths", parse_content_stream_paths_only),
            ("text", parse_content_stream_text_only),
            ("images", parse_content_stream_images_only),
        ];
        for (name, read) in readers {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(read(&vec![0u8; 8 * 1024 * 1024]).map(|ops| ops.len()));
            });
            let read = rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .unwrap_or_else(|_| panic!("the {name} reader took over 60 s on null bytes"));
            assert_eq!(read.unwrap(), 0, "the {name} reader found operators in null bytes");
        }
    }

    #[test]
    fn test_the_text_reader_reads_null_separated_operators_as_the_full_reader_does() {
        let data: &[u8] = b"BT\0/F1\x0012\0Tf\x001\x000\x000\x001\x005\x005\0Tm\0(a)\0Tj\0ET\0";
        let names = |ops: Vec<Operator>| format!("{ops:?}");
        assert_eq!(
            names(parse_content_stream_text_only(data).unwrap()),
            names(parse_content_stream(data).unwrap())
        );
    }

    /// A comment is white space between tokens (§7.2.3), wherever a span
    /// is read from: one holding `<` does not start a hex string.
    #[test]
    fn test_a_comment_before_operands_is_skipped() {
        let (_, op) = parse_operator_with_operands(b"%% a<b<c\n1 0 0 1 5 7 cm").expect("cm");
        assert!(matches!(op, Operator::Cm { e, f, .. } if e == 5.0 && f == 7.0), "{op:?}");
        let mut ops = Vec::new();
        parse_and_execute_text_only(
            b"%% x<y\nq 1 0 0 1 20 500 cm BT /F1 9 Tf 0 0 Td (a) Tj ET Q",
            |op| {
                ops.push(op);
                Ok(())
            },
        )
        .expect("parse");
        assert!(
            ops.iter()
                .any(|o| matches!(o, Operator::Cm { f, .. } if *f == 500.0)),
            "{ops:?}"
        );
    }

    /// A run of operands that ends in a byte no object starts with fails
    /// where that byte is, and reading resumes just past it: the operands
    /// before it are read once, not again from each of their bytes.
    #[test]
    fn test_recovery_resumes_past_operands_with_no_operator() {
        let input: &[u8] = b"1 2 3 4 ) (after) Tj";
        let err = parse_operator_with_operands(input).expect_err("no operator");
        let resumed = resume_after_failed_parse(input, &err);
        assert_eq!(resumed, b" (after) Tj".as_slice());
        let (_, op) = parse_operator_with_operands(resumed).expect("the next operator reads");
        assert!(matches!(op, Operator::Tj { .. }), "{op:?}");
    }

    use super::*;

    #[test]
    fn test_parse_simple_text() {
        let stream = b"BT /F1 12 Tf 100 700 Td (Hello) Tj ET";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 5);

        assert!(matches!(ops[0], Operator::BeginText));
        assert!(matches!(ops[1], Operator::Tf { ref font, size } if font == "F1" && size == 12.0));
        assert!(matches!(ops[2], Operator::Td { tx, ty } if tx == 100.0 && ty == 700.0));
        assert!(matches!(ops[3], Operator::Tj { .. }));
        assert!(matches!(ops[4], Operator::EndText));
    }

    #[test]
    fn test_parse_text_matrix() {
        let stream = b"1 0 0 1 100 200 Tm";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);

        match &ops[0] {
            Operator::Tm { a, b, c, d, e, f } => {
                assert_eq!(*a, 1.0);
                assert_eq!(*b, 0.0);
                assert_eq!(*c, 0.0);
                assert_eq!(*d, 1.0);
                assert_eq!(*e, 100.0);
                assert_eq!(*f, 200.0);
            },
            _ => panic!("Expected Tm operator"),
        }
    }

    #[test]
    fn test_parse_tj_array() {
        let stream = b"[(Hello) -100 (World)] TJ";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);

        match &ops[0] {
            Operator::TJ { array } => {
                assert_eq!(array.len(), 3);
                assert!(matches!(array[0], TextElement::String(_)));
                assert!(matches!(array[1], TextElement::Offset(-100.0)));
                assert!(matches!(array[2], TextElement::String(_)));
            },
            _ => panic!("Expected TJ operator"),
        }
    }

    #[test]
    fn test_parse_color_operators() {
        // Add proper spacing between operators
        let stream = b"1 0 0 rg\n0 1 0 RG";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);

        match &ops[0] {
            Operator::SetFillRgb { r, g, b } => {
                assert_eq!(*r, 1.0);
                assert_eq!(*g, 0.0);
                assert_eq!(*b, 0.0);
            },
            _ => panic!("Expected rg operator"),
        }

        match &ops[1] {
            Operator::SetStrokeRgb { r, g, b } => {
                assert_eq!(*r, 0.0);
                assert_eq!(*g, 1.0);
                assert_eq!(*b, 0.0);
            },
            _ => panic!("Expected RG operator"),
        }
    }

    #[test]
    fn test_parse_graphics_state() {
        let stream = b"q 1 0 0 1 50 50 cm Q";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 3);

        assert!(matches!(ops[0], Operator::SaveState));
        assert!(matches!(ops[1], Operator::Cm { .. }));
        assert!(matches!(ops[2], Operator::RestoreState));
    }

    #[test]
    fn test_parse_t_star() {
        let stream = b"T*";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::TStar));
    }

    #[test]
    fn test_parse_text_state() {
        let stream = b"2 Tc 3 Tw 50 Tz 14 TL";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 4);

        assert!(matches!(ops[0], Operator::Tc { char_space } if char_space == 2.0));
        assert!(matches!(ops[1], Operator::Tw { word_space } if word_space == 3.0));
        assert!(matches!(ops[2], Operator::Tz { scale } if scale == 50.0));
        assert!(matches!(ops[3], Operator::TL { leading } if leading == 14.0));
    }

    #[test]
    fn test_parse_quote_operators() {
        let stream = b"(Text1) ' 1 0.5 (Text2) \"";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);

        assert!(matches!(ops[0], Operator::Quote { .. }));
        assert!(matches!(ops[1], Operator::DoubleQuote { .. }));
    }

    #[test]
    fn test_parse_path_operators() {
        let stream = b"100 200 m 150 250 l 10 10 50 50 re S";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 4);

        assert!(matches!(ops[0], Operator::MoveTo { x, y } if x == 100.0 && y == 200.0));
        assert!(matches!(ops[1], Operator::LineTo { x, y } if x == 150.0 && y == 250.0));
        assert!(matches!(ops[2], Operator::Rectangle { .. }));
        assert!(matches!(ops[3], Operator::Stroke));
    }

    #[test]
    fn test_parse_do_operator() {
        let stream = b"/Im1 Do";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);

        match &ops[0] {
            Operator::Do { name } => {
                assert_eq!(name, "Im1");
            },
            _ => panic!("Expected Do operator"),
        }
    }

    #[test]
    fn test_parse_empty_stream() {
        let stream = b"";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 0);
    }

    #[test]
    fn test_parse_whitespace_only() {
        let stream = b"   \n  \t  ";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 0);
    }

    #[test]
    fn test_parse_real_numbers() {
        let stream = b"1.5 2.7 Td";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);

        match &ops[0] {
            Operator::Td { tx, ty } => {
                assert_eq!(*tx, 1.5);
                assert_eq!(*ty, 2.7);
            },
            _ => panic!("Expected Td operator"),
        }
    }

    #[test]
    fn test_content_stream_operator_limit() {
        // Build a stream with more than MAX_OPERATORS simple operators.
        // Each "q\n" is a SaveState operator (1 byte + newline).
        let count = super::MAX_OPERATORS + 1000;
        let stream: Vec<u8> = "q\n".repeat(count).into_bytes();
        let ops = parse_content_stream(&stream).unwrap();
        assert_eq!(ops.len(), super::MAX_OPERATORS);
    }

    #[test]
    fn test_content_stream_of_only_junk_reads_no_operators() {
        // A stream of junk bytes that can't be parsed as any operator.
        let junk = vec![0xFFu8; 1524];
        let ops = parse_content_stream(&junk).unwrap();
        assert!(ops.is_empty());
    }

    // ── Tests for text-only parser ─────────────────────────────────────

    #[test]
    fn test_text_only_skips_graphics() {
        let stream = b"100 200 m 300 400 l S BT /F1 12 Tf (Hello) Tj ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 4);
        assert!(matches!(ops[0], Operator::BeginText));
        assert!(matches!(ops[1], Operator::Tf { ref font, size } if font == "F1" && size == 12.0));
        assert!(matches!(ops[2], Operator::Tj { .. }));
        assert!(matches!(ops[3], Operator::EndText));
    }

    #[test]
    fn test_text_only_preserves_state_ops() {
        let stream = b"q 1 0 0 1 50 50 cm /Im1 Do Q";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 4);
        assert!(matches!(ops[0], Operator::SaveState));
        assert!(matches!(ops[1], Operator::Cm { .. }));
        assert!(matches!(ops[2], Operator::Do { ref name } if name == "Im1"));
        assert!(matches!(ops[3], Operator::RestoreState));
    }

    #[test]
    fn test_do_resolves_name_when_stray_operands_precede_it() {
        // A `q ... /Name Do Q` sequence whose leading numeric operands were
        // never consumed by a `cm` (missing/dropped token, or any other
        // non-conformant producer quirk). Per ISO 32000-1:2008 §7.8.2 an
        // operator's operand is whatever immediately precedes it — here
        // that's the Name, not the stray numbers ahead of it — so Do must
        // still resolve "Overlay", not silently produce "".
        let stream = b"q 1 0 0 1 20 150 /Overlay Do Q";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(
            ops.iter()
                .any(|op| matches!(op, Operator::Do { ref name } if name == "Overlay")),
            "expected a Do operator naming \"Overlay\", got: {:?}",
            ops
        );

        // Same stream through the full parser (used when ink exclusion is active).
        let ops_full = parse_content_stream(stream).unwrap();
        assert!(ops_full
            .iter()
            .any(|op| matches!(op, Operator::Do { ref name } if name == "Overlay")));
    }

    #[test]
    fn test_text_only_preserves_color_ops_outside_bt() {
        // Color operators outside BT/ET are NOT skipped: nothing reverts
        // them before a later BT, so a colour set here must still reach
        // GraphicsState for whatever text object comes next (regression
        // for the "colour set before BT extracted as black" bug fixed by
        // is_color_op_bytes in scan_graphics_region).
        let stream = b"1 0 0 rg 0.5 g /CS1 cs";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 3);
        assert!(
            matches!(ops[0], Operator::SetFillRgb { r, g, b } if r == 1.0 && g == 0.0 && b == 0.0)
        );
        assert!(matches!(ops[1], Operator::SetFillGray { gray } if gray == 0.5));
        assert!(matches!(ops[2], Operator::SetFillColorSpace { ref name } if name == "CS1"));
    }

    #[test]
    fn test_text_only_skips_complex_paths() {
        let stream = b"0 0 m 100 0 l 100 100 l 0 100 l h f 50 50 m 60 50 70 60 80 70 c S \
              BT /F1 10 Tf 72 700 Td (Text after paths) Tj ET \
              200 200 m 300 300 l S";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 5);
        assert!(matches!(ops[0], Operator::BeginText));
        assert!(matches!(ops[1], Operator::Tf { .. }));
        assert!(matches!(ops[2], Operator::Td { .. }));
        assert!(matches!(ops[3], Operator::Tj { .. }));
        assert!(matches!(ops[4], Operator::EndText));
    }

    #[test]
    fn test_text_only_handles_marked_content() {
        let stream = b"/Span BMC BT (Hello) Tj ET EMC";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 5);
        assert!(matches!(ops[0], Operator::BeginMarkedContent { ref tag } if tag == "Span"));
        assert!(matches!(ops[1], Operator::BeginText));
        assert!(matches!(ops[2], Operator::Tj { .. }));
        assert!(matches!(ops[3], Operator::EndText));
        assert!(matches!(ops[4], Operator::EndMarkedContent));
    }

    #[test]
    fn test_text_only_empty_and_whitespace() {
        assert_eq!(parse_content_stream_text_only(b"").unwrap().len(), 0);
        assert_eq!(parse_content_stream_text_only(b"   \n\t  ").unwrap().len(), 0);
    }

    #[test]
    fn test_text_only_graphics_only_stream() {
        let stream = b"0 0 m 100 0 l 100 100 l 0 100 l h f";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 0);
    }

    #[test]
    fn test_text_only_dash_pattern_skipped() {
        let stream = b"[3 2] 0 d BT (Hi) Tj ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 3);
        assert!(matches!(ops[0], Operator::BeginText));
        assert!(matches!(ops[1], Operator::Tj { .. }));
        assert!(matches!(ops[2], Operator::EndText));
    }

    #[test]
    fn test_text_only_gs_operator_preserved() {
        let stream = b"/GS0 gs BT (text) Tj ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 4);
        assert!(matches!(ops[0], Operator::SetExtGState { ref dict_name } if dict_name == "GS0"));
        assert!(matches!(ops[1], Operator::BeginText));
    }

    #[test]
    fn test_text_only_matches_full_parse_for_text() {
        let stream = b"q 1 0 0 1 72 700 cm BT /F1 12 Tf 0 0 Td (Hello World) Tj ET Q";
        let full = parse_content_stream(stream).unwrap();
        let text_only = parse_content_stream_text_only(stream).unwrap();

        // text_only should have the same operators minus the path/clipping ones
        // In this case there are no graphics-only ops, so they should match
        assert_eq!(full.len(), text_only.len());
    }

    #[test]
    fn test_skip_operand_token_numbers() {
        assert_eq!(skip_operand_token(b"123 ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"-45.6 ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"+0.5 ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b".002 ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_strings() {
        assert_eq!(skip_operand_token(b"(hello) ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"(nested (parens)) ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"(escaped \\) paren) ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"<48656C6C6F> ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_names_arrays_dicts() {
        assert_eq!(skip_operand_token(b"/Name ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"[1 2 3] ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"[(text) -100] ").unwrap().0, b" ");
        assert_eq!(skip_operand_token(b"<< /K 1 >> ").unwrap().0, b" ");
    }

    #[test]
    fn test_text_only_stream_of_only_junk_reads_no_operators() {
        let junk = vec![0xFFu8; 1524];
        let ops = parse_content_stream_text_only(&junk).unwrap();
        assert!(ops.is_empty());
    }

    // ── Tests for prescan_text_regions (P1 memchr optimization) ──────

    /// A stream past the pre-scan threshold whose one `q` opens at byte 0 and
    /// closes at its last byte, with its only text in the first kilobyte: the
    /// region the pre-scan runs holds the `q` but not its `Q`.
    #[test]
    fn test_prescanned_region_emits_balanced_save_restore() {
        let mut data = b"q\n0 0 0 RG\nq 1 0 0 -1 0 216 cm\n1 1 m 2 2 l S Q\n\
                         BT /F1 8 Tf 20 50 Td (Tick) Tj ET\n"
            .to_vec();
        while data.len() <= 300 * 1024 {
            data.extend_from_slice(b"0 0 m 1 1 l S\n");
        }
        data.extend_from_slice(b"Q\n");
        let mut depth: i64 = 0;
        let mut lowest: i64 = 0;
        let mut saw_text = false;
        parse_and_execute_text_only(&data, |op| {
            match op {
                Operator::SaveState => depth += 1,
                Operator::RestoreState => depth -= 1,
                Operator::Tj { .. } => saw_text = true,
                _ => {},
            }
            lowest = lowest.min(depth);
            Ok(())
        })
        .expect("parse");
        assert!(saw_text, "the region's text was not run");
        assert_eq!(depth, 0, "q/Q left unbalanced");
        assert_eq!(lowest, 0, "a Q popped a state the region never pushed");
    }

    /// A region that closes a `q` it never ran — its start was cut after that
    /// `q` — must not pop the caller's state.
    #[test]
    fn test_prescanned_region_drops_a_restore_it_did_not_save() {
        let region: &[u8] = b"Q BT /F1 8 Tf (x) Tj ET";
        let restores = |balanced: bool| {
            let mut n = 0usize;
            let mut count = |op: Operator| {
                if matches!(op, Operator::RestoreState) {
                    n += 1;
                }
                Ok(())
            };
            if balanced {
                parse_region_balanced(region, &mut count, false).expect("parse");
            } else {
                parse_region_text_only(region, &mut count, false).expect("parse");
            }
            n
        };
        assert_eq!(restores(false), 1, "the region as written closes a q it never ran");
        assert_eq!(restores(true), 0, "that Q must not reach the caller");
    }

    #[test]
    fn test_prescan_single_bt_et() {
        let stream = b"BT /F1 12 Tf (Hello) Tj ET";
        let result = prescan_text_regions(stream);
        assert!(result.is_some(), "Should return Some for valid stream");
        let regions = result.unwrap().regions().to_vec();
        assert!(!regions.is_empty(), "Should find at least 1 region");
        let (start, end) = regions[0];
        assert_eq!(start, 0, "Region should start at BT");
        assert!(end >= 26, "Region should extend to or past ET");
    }

    #[test]
    fn test_prescan_multiple_bt_et() {
        let stream = b"BT (A) Tj ET BT (B) Tj ET BT (C) Tj ET";
        let result = prescan_text_regions(stream);
        assert!(result.is_some());
        let regions = result.unwrap().regions().to_vec();
        assert!(!regions.is_empty(), "Should find regions for 3 BT/ET blocks");
    }

    #[test]
    fn test_prescan_do_operator() {
        let stream = b"/Im1 Do";
        let result = prescan_text_regions(stream);
        assert!(result.is_some());
        let regions = result.unwrap().regions().to_vec();
        assert!(!regions.is_empty(), "Should find region for Do operator");
    }

    #[test]
    fn test_prescan_no_text_ops() {
        let stream = b"100 200 m 300 400 l S 0 0 100 100 re f";
        let result = prescan_text_regions(stream);
        assert!(result.is_some());
        let regions = result.unwrap().regions().to_vec();
        assert!(
            regions.is_empty(),
            "Pure graphics should return empty regions, got {:?}",
            regions
        );
    }

    #[test]
    fn test_prescan_bt_in_string_literal() {
        let stream = b"(text BT here) Tj";
        let result = prescan_text_regions(stream);
        assert!(result.is_some(), "Should not return None for string containing BT");
    }

    #[test]
    fn test_prescan_merges_overlapping_regions() {
        let stream = b"q BT (A) Tj ET Q q BT (B) Tj ET Q";
        let result = prescan_text_regions(stream);
        assert!(result.is_some());
        let regions = result.unwrap().regions().to_vec();
        assert!(!regions.is_empty());
        for i in 1..regions.len() {
            assert!(
                regions[i].0 >= regions[i - 1].1,
                "Regions should not overlap after merge: {:?} and {:?}",
                regions[i - 1],
                regions[i]
            );
        }
    }

    // ══════════════════════════════════════════════════════════════════
    // Additional coverage tests
    // ══════════════════════════════════════════════════════════════════

    // ── Inline image parsing ────────────────────────────────────────

    #[test]
    fn test_parse_inline_image_basic() {
        // BI /W 4 /H 4 /BPC 8 /CS /DeviceGray ID <4 bytes data> EI
        let stream = b"BI /W 4 /H 4 /BPC 8 /CS /DeviceGray ID ABCD EI";
        let ops = parse_content_stream(stream).unwrap();
        // The parser should produce at least one InlineImage
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::InlineImage { .. })));
        // Check that the inline image dict contains expected keys
        for op in &ops {
            if let Operator::InlineImage { dict, data } = op {
                assert_eq!(dict.get("W").and_then(|o| o.as_integer()), Some(4));
                assert_eq!(dict.get("H").and_then(|o| o.as_integer()), Some(4));
                assert_eq!(dict.get("BPC").and_then(|o| o.as_integer()), Some(8));
                assert!(!data.is_empty());
            }
        }
    }

    #[test]
    fn test_parse_inline_image_empty_data() {
        // Inline image with minimal data
        let stream = b"BI /W 1 /H 1 ID X EI";
        let ops = parse_content_stream(stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::InlineImage { .. })));
    }

    #[test]
    fn test_parse_inline_image_in_stream_context() {
        // Inline image surrounded by other operators
        let stream = b"q 1 0 0 1 0 0 cm BI /W 2 /H 2 ID AB EI Q";
        let ops = parse_content_stream(stream).unwrap();
        assert!(ops.len() >= 3);
        assert!(matches!(ops[0], Operator::SaveState));
        assert!(matches!(ops[1], Operator::Cm { .. }));
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::InlineImage { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::RestoreState)));
    }

    /// §8.9.7: unfiltered data whose samples spell ` EI ` is read by its
    /// length, and the operators after the image are parsed as operators.
    #[test]
    fn test_parse_inline_image_with_ei_in_its_samples_reads_by_length() {
        let stream = b"BI /W 6 /H 1 /CS /G /BPC 8 ID A EI B\nEI Q";
        let ops = parse_content_stream(stream).unwrap();
        let data = ops
            .iter()
            .find_map(|op| match op {
                Operator::InlineImage { data, .. } => Some(data.clone()),
                _ => None,
            })
            .expect("an inline image");
        assert_eq!(data, b"A EI B");
        assert!(matches!(ops.last(), Some(Operator::RestoreState)), "{ops:?}");
    }

    /// When the declared length is not followed by `EI`, the data ends at the
    /// first white space + `EI`, as before.
    #[test]
    fn test_parse_inline_image_with_a_wrong_length_falls_back_to_the_scan() {
        let stream = b"BI /W 9 /H 1 /CS /G /BPC 8 ID ABCD EI Q";
        let ops = parse_content_stream(stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::InlineImage { data, .. } if data == b"ABCD")));
    }

    #[test]
    fn test_parse_inline_image_null_before_ei() {
        // PDF spec Table 1 lists NULL (0x00) as whitespace.
        let mut stream = b"q BI /W 2 /H 2 ID AB".to_vec();
        stream.extend_from_slice(b"\x00EI Q BT (Hi) Tj ET");
        let ops = parse_content_stream(&stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::InlineImage { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::RestoreState)));
        // Text after the inline image must still be extracted
        assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
    }

    // ── Number parsing edge cases ───────────────────────────────────

    #[test]
    fn test_parse_negative_numbers() {
        let stream = b"-100 -200 Td";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Td { tx, ty } => {
                assert_eq!(*tx, -100.0);
                assert_eq!(*ty, -200.0);
            },
            _ => panic!("Expected Td"),
        }
    }

    #[test]
    fn test_parse_decimal_numbers() {
        let stream = b"0.001 99.999 Td";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Td { tx, ty } => {
                assert!((tx - 0.001).abs() < 0.0001);
                assert!((ty - 99.999).abs() < 0.01);
            },
            _ => panic!("Expected Td"),
        }
    }

    #[test]
    fn test_parse_leading_dot_number() {
        let stream = b".5 .25 Td";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Td { tx, ty } => {
                assert!((tx - 0.5).abs() < 0.001);
                assert!((ty - 0.25).abs() < 0.001);
            },
            _ => panic!("Expected Td"),
        }
    }

    #[test]
    fn test_parse_large_numbers() {
        let stream = b"99999 88888 Td";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Td { tx, ty } => {
                assert_eq!(*tx, 99999.0);
                assert_eq!(*ty, 88888.0);
            },
            _ => panic!("Expected Td"),
        }
    }

    #[test]
    fn test_parse_zero() {
        let stream = b"0 0 Td";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Td { tx, ty } => {
                assert_eq!(*tx, 0.0);
                assert_eq!(*ty, 0.0);
            },
            _ => panic!("Expected Td"),
        }
    }

    // ── String parsing edge cases ───────────────────────────────────

    #[test]
    fn test_parse_string_with_nested_parens() {
        let stream = b"(Hello (World)) Tj";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Tj { text } => {
                assert_eq!(text, b"Hello (World)");
            },
            _ => panic!("Expected Tj"),
        }
    }

    #[test]
    fn test_parse_string_with_escape_sequences() {
        let stream = b"(Line1\\nLine2\\r\\t) Tj";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Tj { text } => {
                // The PDF parser should handle escape sequences
                assert!(!text.is_empty());
            },
            _ => panic!("Expected Tj"),
        }
    }

    #[test]
    fn test_parse_empty_string() {
        let stream = b"() Tj";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Tj { text } => {
                assert!(text.is_empty());
            },
            _ => panic!("Expected Tj"),
        }
    }

    #[test]
    fn test_parse_hex_string() {
        let stream = b"<48656C6C6F> Tj";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Tj { text } => {
                assert_eq!(text, b"Hello");
            },
            _ => panic!("Expected Tj"),
        }
    }

    #[test]
    fn test_parse_hex_string_odd_digits() {
        // Odd number of hex digits: trailing nibble should be padded with 0
        let stream = b"<ABC> Tj";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Tj { text } => {
                assert_eq!(text.len(), 2);
                assert_eq!(text[0], 0xAB);
                assert_eq!(text[1], 0xC0);
            },
            _ => panic!("Expected Tj"),
        }
    }

    #[test]
    fn test_parse_empty_hex_string() {
        let stream = b"<> Tj";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Tj { text } => {
                assert!(text.is_empty());
            },
            _ => panic!("Expected Tj"),
        }
    }

    // ── Graphics state operators ────────────────────────────────────

    #[test]
    fn test_parse_line_width() {
        let stream = b"2.5 w";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::SetLineWidth { width } if (width - 2.5).abs() < 0.001));
    }

    #[test]
    fn test_parse_line_cap() {
        let stream = b"1 J";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::SetLineCap { cap_style: 1 }));
    }

    #[test]
    fn test_parse_line_join() {
        let stream = b"2 j";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::SetLineJoin { join_style: 2 }));
    }

    #[test]
    fn test_parse_miter_limit() {
        let stream = b"10 M";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::SetMiterLimit { limit } if limit == 10.0));
    }

    #[test]
    fn test_parse_dash_pattern() {
        let stream = b"[3 2] 0 d";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetDash { array, phase } => {
                assert_eq!(array, &[3.0, 2.0]);
                assert_eq!(*phase, 0.0);
            },
            _ => panic!("Expected SetDash"),
        }
    }

    #[test]
    fn test_parse_rendering_intent() {
        let stream = b"/AbsoluteColorimetric ri";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetRenderingIntent { intent } => {
                assert_eq!(intent, "AbsoluteColorimetric");
            },
            _ => panic!("Expected SetRenderingIntent"),
        }
    }

    #[test]
    fn test_parse_flatness() {
        let stream = b"50 i";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::SetFlatness { tolerance } if tolerance == 50.0));
    }

    #[test]
    fn test_parse_ext_gstate() {
        let stream = b"/GS0 gs";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetExtGState { dict_name } => {
                assert_eq!(dict_name, "GS0");
            },
            _ => panic!("Expected SetExtGState"),
        }
    }

    #[test]
    fn test_parse_paint_shading() {
        let stream = b"/Sh0 sh";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::PaintShading { name } => {
                assert_eq!(name, "Sh0");
            },
            _ => panic!("Expected PaintShading"),
        }
    }

    // ── Color operators ─────────────────────────────────────────────

    #[test]
    fn test_parse_gray_color() {
        let stream = b"0.5 g 0.8 G";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);
        assert!(matches!(ops[0], Operator::SetFillGray { gray } if (gray - 0.5).abs() < 0.001));
        assert!(matches!(ops[1], Operator::SetStrokeGray { gray } if (gray - 0.8).abs() < 0.001));
    }

    #[test]
    fn test_parse_cmyk_color() {
        let stream = b"0.1 0.2 0.3 0.4 k\n0.5 0.6 0.7 0.8 K";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);
        match &ops[0] {
            Operator::SetFillCmyk { c, m, y, k } => {
                assert!((c - 0.1).abs() < 0.01);
                assert!((m - 0.2).abs() < 0.01);
                assert!((y - 0.3).abs() < 0.01);
                assert!((k - 0.4).abs() < 0.01);
            },
            _ => panic!("Expected SetFillCmyk"),
        }
        match &ops[1] {
            Operator::SetStrokeCmyk { c, m, y, k } => {
                assert!((c - 0.5).abs() < 0.01);
                assert!((m - 0.6).abs() < 0.01);
                assert!((y - 0.7).abs() < 0.01);
                assert!((k - 0.8).abs() < 0.01);
            },
            _ => panic!("Expected SetStrokeCmyk"),
        }
    }

    #[test]
    fn test_parse_color_space_operators() {
        let stream = b"/DeviceRGB cs /DeviceCMYK CS";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);
        match &ops[0] {
            Operator::SetFillColorSpace { name } => assert_eq!(name, "DeviceRGB"),
            _ => panic!("Expected SetFillColorSpace"),
        }
        match &ops[1] {
            Operator::SetStrokeColorSpace { name } => assert_eq!(name, "DeviceCMYK"),
            _ => panic!("Expected SetStrokeColorSpace"),
        }
    }

    #[test]
    fn test_parse_sc_color_components() {
        let stream = b"0.1 0.2 0.3 sc";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetFillColor { components } => {
                assert_eq!(components.len(), 3);
                assert!((components[0] - 0.1).abs() < 0.01);
                assert!((components[1] - 0.2).abs() < 0.01);
                assert!((components[2] - 0.3).abs() < 0.01);
            },
            _ => panic!("Expected SetFillColor"),
        }
    }

    #[test]
    fn test_parse_sc_stroke_color_components() {
        let stream = b"0.5 0.6 SC";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetStrokeColor { components } => {
                assert_eq!(components.len(), 2);
            },
            _ => panic!("Expected SetStrokeColor"),
        }
    }

    #[test]
    fn test_parse_scn_with_pattern_name() {
        let stream = b"0.5 /Pattern1 scn";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetFillColorN { components, name } => {
                assert_eq!(components.len(), 1);
                assert!(name.is_some());
                assert_eq!(**name.as_ref().unwrap(), "Pattern1");
            },
            _ => panic!("Expected SetFillColorN"),
        }
    }

    #[test]
    fn test_parse_scn_without_pattern_name() {
        let stream = b"0.1 0.2 0.3 scn";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetFillColorN { components, name } => {
                assert_eq!(components.len(), 3);
                assert!(name.is_none());
            },
            _ => panic!("Expected SetFillColorN"),
        }
    }

    #[test]
    fn test_parse_scn_stroke_with_pattern() {
        let stream = b"0.5 /P1 SCN";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::SetStrokeColorN { components, name } => {
                assert_eq!(components.len(), 1);
                assert!(name.is_some());
            },
            _ => panic!("Expected SetStrokeColorN"),
        }
    }

    // ── Marked content operators ────────────────────────────────────

    #[test]
    fn test_parse_bmc() {
        let stream = b"/Span BMC";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::BeginMarkedContent { tag } => assert_eq!(tag, "Span"),
            _ => panic!("Expected BeginMarkedContent"),
        }
    }

    #[test]
    fn test_parse_bdc_with_dict() {
        let stream = b"/Span << /MCID 0 >> BDC";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::BeginMarkedContentDict { tag, properties } => {
                assert_eq!(tag, "Span");
                assert!(!matches!(**properties, Object::Null));
            },
            _ => panic!("Expected BeginMarkedContentDict"),
        }
    }

    #[test]
    fn test_parse_bdc_with_name_ref() {
        let stream = b"/Span /MC0 BDC";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::BeginMarkedContentDict { tag, properties } => {
                assert_eq!(tag, "Span");
                assert_eq!(properties.as_name(), Some("MC0"));
            },
            _ => panic!("Expected BeginMarkedContentDict"),
        }
    }

    #[test]
    fn test_parse_emc() {
        let stream = b"EMC";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::EndMarkedContent));
    }

    #[test]
    fn test_parse_marked_content_nesting() {
        let stream = b"/Article BMC /P << /MCID 1 >> BDC BT (text) Tj ET EMC EMC";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 7);
        assert!(matches!(ops[0], Operator::BeginMarkedContent { .. }));
        assert!(matches!(ops[1], Operator::BeginMarkedContentDict { .. }));
        assert!(matches!(ops[2], Operator::BeginText));
        assert!(matches!(ops[3], Operator::Tj { .. }));
        assert!(matches!(ops[4], Operator::EndText));
        assert!(matches!(ops[5], Operator::EndMarkedContent));
        assert!(matches!(ops[6], Operator::EndMarkedContent));
    }

    // ── Path operators ──────────────────────────────────────────────

    #[test]
    fn test_parse_bezier_curves() {
        let stream = b"10 20 30 40 50 60 c";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::CurveTo {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => {
                assert_eq!(*x1, 10.0);
                assert_eq!(*y1, 20.0);
                assert_eq!(*x2, 30.0);
                assert_eq!(*y2, 40.0);
                assert_eq!(*x3, 50.0);
                assert_eq!(*y3, 60.0);
            },
            _ => panic!("Expected CurveTo"),
        }
    }

    #[test]
    fn test_parse_curve_to_v() {
        let stream = b"10 20 30 40 v";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::CurveToV { x2, y2, x3, y3 } => {
                assert_eq!(*x2, 10.0);
                assert_eq!(*y2, 20.0);
                assert_eq!(*x3, 30.0);
                assert_eq!(*y3, 40.0);
            },
            _ => panic!("Expected CurveToV"),
        }
    }

    #[test]
    fn test_parse_curve_to_y() {
        let stream = b"10 20 30 40 y";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::CurveToY { x1, y1, x3, y3 } => {
                assert_eq!(*x1, 10.0);
                assert_eq!(*y1, 20.0);
                assert_eq!(*x3, 30.0);
                assert_eq!(*y3, 40.0);
            },
            _ => panic!("Expected CurveToY"),
        }
    }

    /// The path reader keeps curve operands, splits `s` into close then
    /// stroke, and leaves a text object out of the operator vec.
    #[test]
    fn test_paths_only_reader_keeps_curves_and_splits_close_stroke() {
        let stream = b"BT (hidden) Tj ET 1 2 m 3 4 l 5 6 7 8 9 10 c 11 12 13 14 v 15 16 17 18 y 0 0 20 10 re s [3 2] 0 d";
        let ops = parse_content_stream_paths_only(stream).unwrap();
        assert_eq!(ops.len(), 9);
        assert!(matches!(ops[0], Operator::MoveTo { x, y } if x == 1.0 && y == 2.0));
        assert!(matches!(ops[1], Operator::LineTo { x, y } if x == 3.0 && y == 4.0));
        assert!(matches!(
            ops[2],
            Operator::CurveTo { x1, y1, x2, y2, x3, y3 }
                if x1 == 5.0 && y1 == 6.0 && x2 == 7.0 && y2 == 8.0 && x3 == 9.0 && y3 == 10.0
        ));
        assert!(matches!(
            ops[3],
            Operator::CurveToV { x2, y2, x3, y3 } if x2 == 11.0 && y2 == 12.0 && x3 == 13.0 && y3 == 14.0
        ));
        assert!(matches!(
            ops[4],
            Operator::CurveToY { x1, y1, x3, y3 } if x1 == 15.0 && y1 == 16.0 && x3 == 17.0 && y3 == 18.0
        ));
        assert!(matches!(
            ops[5],
            Operator::Rectangle { x, y, width, height }
                if x == 0.0 && y == 0.0 && width == 20.0 && height == 10.0
        ));
        assert!(matches!(ops[6], Operator::ClosePath));
        assert!(matches!(ops[7], Operator::Stroke));
        assert!(matches!(
            ops[8],
            Operator::SetDash { ref array, phase }
                if phase == 0.0 && array.as_slice() == [3.0, 2.0]
        ));
    }

    /// A long run of numbers before an operator that the scan follows, or
    /// before none, is walked once to find that operator, not once for each
    /// of its numbers.
    #[test]
    fn test_forward_scan_walks_a_run_of_numbers_once() {
        for tail in ["2 0 0 3 10 20 cm BT", "(text) BT"] {
            let count = 20_000;
            let mut data = "1 ".repeat(count).into_bytes();
            data.extend_from_slice(tail.as_bytes());
            let bt = data.len() - 2;
            crate::utils::work_count::reset();
            let states = forward_scan_ctm(&data, &[bt]).unwrap();
            let steps = crate::utils::work_count::steps();
            let ctm = if tail.contains("cm") {
                (2.0, 0.0, 0.0, 3.0, 10.0, 20.0)
            } else {
                (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            };
            assert_eq!(states[0].ctm, ctm);
            assert!(steps <= count + 6, "{steps} numbers walked over before {tail:?}");
        }
    }

    /// The scan for the operator begins anew at each run of numbers.
    #[test]
    fn test_forward_scan_reads_each_run_of_numbers() {
        let data = b"1 2 (a) 0.5 g 3 4 /N 7 8 m 2 0 0 2 1 1 cm 5 6 l BT";
        let states = forward_scan_ctm(data, &[data.len() - 2]).unwrap();
        assert_eq!(states[0].ctm, (2.0, 0.0, 0.0, 2.0, 1.0, 1.0));
        assert_eq!(states[0].text.fill, Some(PrescanFill::Gray(0.5)));
    }

    /// Curve and paint numbers between a fill colour and a `cm` do not
    /// change the CTM or the fill the text position records. `q`/`Q` still
    /// restore both.
    #[test]
    fn test_forward_scan_skips_inert_curve_numbers() {
        let mut kept = Vec::new();
        kept.extend_from_slice(b"0.25 g 0.1 Tc ");
        for _ in 0..300 {
            kept.extend_from_slice(b"0 0 1 1 2 2 c 9 8 m 7 6 l 1 2 3 4 re f ");
        }
        kept.extend_from_slice(b"2 0 0 3 10 20 cm ");
        let bt = kept.len();
        kept.extend_from_slice(b"BT");
        let states = forward_scan_ctm(&kept, &[bt]).unwrap();
        assert_eq!(states[0].ctm, (2.0, 0.0, 0.0, 3.0, 10.0, 20.0));
        assert_eq!(states[0].text.fill, Some(PrescanFill::Gray(0.25)));
        assert_eq!(states[0].text.char_space, Some(0.1));

        let mut restored = Vec::new();
        restored.extend_from_slice(b"q 0.5 g 2 0 0 2 5 6 cm ");
        for _ in 0..300 {
            restored.extend_from_slice(b"0 1 2 3 4 5 c 0 0 4 4 re f ");
        }
        restored.extend_from_slice(b"Q ");
        let bt = restored.len();
        restored.extend_from_slice(b"BT");
        let states = forward_scan_ctm(&restored, &[bt]).unwrap();
        assert_eq!(states[0].ctm, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0));
        assert_eq!(states[0].text.fill, None);
    }

    #[test]
    fn test_parse_close_path() {
        let stream = b"h";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::ClosePath));
    }

    #[test]
    fn test_parse_fill_variants() {
        let stream = b"f\nf*\nn";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 3);
        assert!(matches!(ops[0], Operator::Fill));
        assert!(matches!(ops[1], Operator::FillEvenOdd));
        assert!(matches!(ops[2], Operator::EndPath));
    }

    #[test]
    fn test_parse_close_fill_stroke() {
        let stream = b"b";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::CloseFillStroke));
    }

    #[test]
    fn test_parse_clipping() {
        let stream = b"W\nW*";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);
        assert!(matches!(ops[0], Operator::ClipNonZero));
        assert!(matches!(ops[1], Operator::ClipEvenOdd));
    }

    #[test]
    fn test_parse_rectangle() {
        let stream = b"10 20 100 50 re";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Rectangle {
                x,
                y,
                width,
                height,
            } => {
                assert_eq!(*x, 10.0);
                assert_eq!(*y, 20.0);
                assert_eq!(*width, 100.0);
                assert_eq!(*height, 50.0);
            },
            _ => panic!("Expected Rectangle"),
        }
    }

    // ── Text state operators ────────────────────────────────────────

    #[test]
    fn test_parse_tr_render_mode() {
        let stream = b"1 Tr";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::Tr { render: 1 }));
    }

    #[test]
    fn test_parse_ts_text_rise() {
        let stream = b"5 Ts";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::Ts { rise } if rise == 5.0));
    }

    #[test]
    fn test_parse_double_quote_operator() {
        let stream = b"1.5 0.5 (Hello) \"";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::DoubleQuote {
                word_space,
                char_space,
                text,
            } => {
                assert!((word_space - 1.5).abs() < 0.001);
                assert!((char_space - 0.5).abs() < 0.001);
                assert_eq!(text, b"Hello");
            },
            _ => panic!("Expected DoubleQuote"),
        }
    }

    #[test]
    fn test_parse_single_quote_operator() {
        let stream = b"(NextLine) '";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Quote { text } => {
                assert_eq!(text, b"NextLine");
            },
            _ => panic!("Expected Quote"),
        }
    }

    // ── Unknown / Other operators ───────────────────────────────────

    #[test]
    fn test_parse_unknown_operator() {
        let stream = b"42 XYZ";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Other { name, operands } => {
                assert_eq!(name, "XYZ");
                assert_eq!(operands.len(), 1);
            },
            _ => panic!("Expected Other operator"),
        }
    }

    #[test]
    fn test_parse_unknown_operator_no_operands() {
        let stream = b"XYZ";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Other { name, operands } => {
                assert_eq!(name, "XYZ");
                assert_eq!(operands.len(), 0);
            },
            _ => panic!("Expected Other for XYZ"),
        }
    }

    #[test]
    fn test_parse_compatibility_operators() {
        let stream = b"BX EX";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);
        assert!(matches!(&ops[0], Operator::BeginCompatibility));
        assert!(matches!(&ops[1], Operator::EndCompatibility));
    }

    #[test]
    fn test_parse_mp_dp_marked_point() {
        let stream = b"/Tag MP /Tag2 << /K 1 >> DP";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 2);
        assert!(matches!(&ops[0], Operator::MarkedContentPoint { tag } if tag == "Tag"));
        assert!(matches!(
            &ops[1],
            Operator::MarkedContentPointDict { tag, .. } if tag == "Tag2"
        ));
    }

    // ── parse_content_stream_images_only ────────────────────────────

    #[test]
    fn test_images_only_captures_do() {
        let stream = b"q 1 0 0 1 0 0 cm /Im1 Do Q";
        let ops = parse_content_stream_images_only(stream).unwrap();
        // Should capture q, cm, Do, Q
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::Do { ref name } if name == "Im1")));
        assert!(ops.iter().any(|op| matches!(op, Operator::SaveState)));
        assert!(ops.iter().any(|op| matches!(op, Operator::RestoreState)));
        assert!(ops.iter().any(|op| matches!(op, Operator::Cm { .. })));
    }

    #[test]
    fn test_images_only_skips_text_blocks() {
        let stream = b"BT /F1 12 Tf (Hello) Tj ET /Im1 Do";
        let ops = parse_content_stream_images_only(stream).unwrap();
        // Should NOT contain any text operators (BT, Tf, Tj, ET)
        for op in &ops {
            assert!(!matches!(op, Operator::BeginText));
            assert!(!matches!(op, Operator::EndText));
            assert!(!matches!(op, Operator::Tf { .. }));
            assert!(!matches!(op, Operator::Tj { .. }));
        }
        // Should contain Do
        assert!(ops.iter().any(|op| matches!(op, Operator::Do { .. })));
    }

    #[test]
    fn test_images_only_empty_stream() {
        let ops = parse_content_stream_images_only(b"").unwrap();
        assert!(ops.is_empty());
    }

    #[test]
    fn test_images_only_pure_text_stream() {
        let stream = b"BT /F1 12 Tf 100 700 Td (Hello) Tj ET";
        let ops = parse_content_stream_images_only(stream).unwrap();
        // No image operators expected
        assert!(ops.is_empty() || !ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
    }

    #[test]
    fn test_images_only_inline_image() {
        let stream = b"q 1 0 0 1 0 0 cm BI /W 2 /H 2 ID AB EI Q";
        let ops = parse_content_stream_images_only(stream).unwrap();
        // Should capture the inline image
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::InlineImage { .. })));
    }

    #[test]
    fn test_images_only_multiple_text_blocks() {
        let stream = b"BT (A) Tj ET BT (B) Tj ET q /Im1 Do Q BT (C) Tj ET";
        let ops = parse_content_stream_images_only(stream).unwrap();
        // Should skip all text blocks, capture Do
        assert!(ops.iter().any(|op| matches!(op, Operator::Do { .. })));
        assert!(!ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
    }

    // ── parse_content_stream_text_only edge cases ───────────────────

    #[test]
    fn test_text_only_preserves_text_state_ops_inside_bt() {
        let stream = b"BT 2 Tc 3 Tw 50 Tz 14 TL 1 Tr 5 Ts ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 8); // BT + 6 state ops + ET
        assert!(matches!(ops[0], Operator::BeginText));
        assert!(matches!(ops[1], Operator::Tc { .. }));
        assert!(matches!(ops[2], Operator::Tw { .. }));
        assert!(matches!(ops[3], Operator::Tz { .. }));
        assert!(matches!(ops[4], Operator::TL { .. }));
        assert!(matches!(ops[5], Operator::Tr { .. }));
        assert!(matches!(ops[6], Operator::Ts { .. }));
        assert!(matches!(ops[7], Operator::EndText));
    }

    #[test]
    fn test_text_only_inline_image_outside_bt_skipped() {
        let stream = b"BI /W 2 /H 2 ID XY EI BT (Hi) Tj ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        // Inline image outside text block should be skipped in text-only mode
        assert!(!ops
            .iter()
            .any(|op| matches!(op, Operator::InlineImage { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
    }

    #[test]
    fn test_text_only_cm_before_bt_preserved() {
        // cm before BT should be preserved (needed for CTM calculations)
        let stream = b"q 1 0 0 1 72 700 cm BT (Hello) Tj ET Q";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops.iter().any(|op| matches!(op, Operator::Cm { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
    }

    // ── parse_and_execute_text_only ─────────────────────────────────

    #[test]
    fn test_parse_and_execute_text_only_basic() {
        let stream = b"BT /F1 12 Tf (Hello) Tj ET";
        let mut ops = Vec::new();
        parse_and_execute_text_only(stream, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();
        assert!(ops.len() >= 3);
        assert!(matches!(ops[0], Operator::BeginText));
    }

    #[test]
    fn test_parse_and_execute_text_only_skips_graphics() {
        let stream = b"100 200 m 300 400 l S BT (Hello) Tj ET";
        let mut ops = Vec::new();
        parse_and_execute_text_only(stream, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();
        // Should skip path operators
        assert!(!ops.iter().any(|op| matches!(op, Operator::MoveTo { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
    }

    #[test]
    fn test_parse_and_execute_text_only_empty() {
        let mut ops = Vec::new();
        parse_and_execute_text_only(b"", |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();
        assert!(ops.is_empty());
    }

    /// A marked-content region on a stream written on one line starts at its
    /// tag, not at the byte 256 back. With no line break to stop at, the
    /// look-back used to return that byte, which can lie inside a number:
    /// the region then replays the number's tail as an operand.
    #[test]
    fn test_marked_content_on_a_one_line_stream_starts_at_its_tag() {
        let filler = "0.25 0.5 m 0.75 0.125 l n ".repeat(20);
        for (block, tag_at) in [
            ("/Span <</MCID 5 /Lang (en) >> BDC ", "/Span"),
            ("/Span << /A << /B 1 >> >> BDC ", "/Span"),
            ("/P /MC0 BDC ", "/P"),
            ("/Artifact BMC ", "/Artifact"),
        ] {
            let stream = format!("{filler}{block}BT (x) Tj ET EMC");
            let data = stream.as_bytes();
            let bt = stream.rfind("BT").expect("BT");
            assert!(bt > 256, "the block must lie past the look-back window");
            let start = find_preceding_marked_content(data, bt);
            let want = stream.rfind(tag_at).expect("tag");
            assert_eq!(
                start,
                want,
                "{block}: region must start at the tag, got {:?}",
                &stream[start..]
            );
        }
    }

    /// Operands that don't read back as a tag and property list leave the
    /// region at its text, and a stream with line breaks keeps starting at
    /// the line, as before.
    #[test]
    fn test_marked_content_start_falls_back_and_keeps_the_line_rule() {
        let filler = "0.25 0.5 m 0.75 0.125 l n ".repeat(20);
        let stream = format!("{filler}12 BDC BT (x) Tj ET EMC");
        let bt = stream.rfind("BT").expect("BT");
        assert_eq!(find_preceding_marked_content(stream.as_bytes(), bt), bt);

        let stream = "0 0 m 1 1 l n\nq 1 0 0 1 5 5 cm /Span <</MCID 0>> BDC\nBT (x) Tj ET EMC Q";
        let bt = stream.rfind("BT").expect("BT");
        let line = stream.find("q 1 0").expect("line");
        assert_eq!(find_preceding_marked_content(stream.as_bytes(), bt), line);
    }

    /// On a long one-line stream the region before a marked-content block
    /// used to start 256 bytes back, inside the long number of a `cm`, and
    /// replayed the number's tail: `1.000…0` read as `000…0`, a zero scale.
    /// The region now starts at the tag, after the `cm`, whose state the
    /// prescan injects whole.
    #[test]
    fn test_a_one_line_stream_region_never_reads_a_number_cut_in_two() {
        let mut cs = String::from("BT /F1 12 Tf 72 700 Td (A) Tj ET ");
        while cs.len() <= 256 * 1024 {
            cs.push_str("0.25 0.5 m 0.75 0.125 l n ");
        }
        // A `cm` whose first number spans the 256-byte look-back.
        let long_one = format!("1.{}", "0".repeat(300));
        cs.push_str(&format!("q {long_one} 0 0 1 0 0 cm /Span <</MCID 0>> BDC BT (B) Tj ET EMC Q"));
        assert!(!cs.contains('\n'), "the stream is one line");

        let mut ops = Vec::new();
        parse_and_execute_text_only(cs.as_bytes(), |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();
        let scales: Vec<f32> = ops
            .iter()
            .filter_map(|op| match op {
                Operator::Cm { a, .. } => Some(*a),
                _ => None,
            })
            .collect();
        assert!(
            scales.iter().all(|a| (*a - 1.0).abs() < 1e-6),
            "every replayed or injected cm keeps its full number, got scales {scales:?}"
        );
    }

    /// The text state (§9.3.1: `Tc`, `Tw`, `Tz`, `TL`, `Ts`, `Tr`) and the
    /// fill colour are graphics state; `BT`/`ET` reset neither, so a region
    /// that sets them serves every region after it. The prescan wraps each
    /// region in `q`/`Q` to undo the transform it injects, and the wrap threw
    /// the rest of the state away with it: `T*` stepped by a zero leading,
    /// advances lost their `Tc`, coloured text turned black — on pages over
    /// 256 KB only, where the small-page parser kept them. The state
    /// in force at a region is injected with its transform.
    #[test]
    fn test_prescan_carries_text_state_and_fill_colour_between_regions() {
        let mut cs = Vec::new();
        cs.extend_from_slice(b"q\n1 0 0 1 20 20 cm\n");
        // Enough path filler to exceed the 256 KB threshold and to push the
        // outer `q` past the backward scan's 4 KB window.
        for i in 0..13000u32 {
            let line = format!(
                "{}.0 {}.0 m {}.0 {}.0 l n\n",
                i % 500,
                (i * 7) % 500,
                (i * 3) % 500,
                (i * 11) % 500
            );
            cs.extend_from_slice(line.as_bytes());
        }
        assert!(cs.len() > 256 * 1024, "stream must exceed the 256 KB prescan threshold");
        // The first region sets the state the second relies on.
        cs.extend_from_slice(b"BT\n/F1 10 Tf\n2 Tc\n5 Tw\n90 Tz\n14 TL\n3 Ts\n0.5 g\n(A) Tj\nET\n");
        // More than 4 KB between the regions, so the second's backward scan
        // finds no `q` either.
        for i in 0..400u32 {
            let line = format!("{}.0 0.0 m 0.0 {}.0 l n\n", i, i);
            cs.extend_from_slice(line.as_bytes());
        }
        cs.extend_from_slice(b"BT\n(B) Tj\nT*\n(C) Tj\nET\nQ\n");

        let mut ops = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();

        // The operators injected ahead of the second region: from its
        // `SaveState` to its `BeginText`.
        let second_bt = ops
            .iter()
            .rposition(|op| matches!(op, Operator::BeginText))
            .expect("two text regions");
        let save = ops[..second_bt]
            .iter()
            .rposition(|op| matches!(op, Operator::SaveState))
            .expect("the region is wrapped");
        let injected = &ops[save..second_bt];
        let has = |want: &dyn Fn(&Operator) -> bool| injected.iter().any(want);
        assert!(
            has(&|op| matches!(op, Operator::Tf { font, size } if font == "F1" && *size == 10.0)),
            "the font: {injected:?}"
        );
        assert!(
            has(&|op| matches!(op, Operator::Tc { char_space } if *char_space == 2.0)),
            "Tc: {injected:?}"
        );
        assert!(
            has(&|op| matches!(op, Operator::Tw { word_space } if *word_space == 5.0)),
            "Tw: {injected:?}"
        );
        assert!(
            has(&|op| matches!(op, Operator::Tz { scale } if *scale == 90.0)),
            "Tz: {injected:?}"
        );
        assert!(
            has(&|op| matches!(op, Operator::TL { leading } if *leading == 14.0)),
            "TL: {injected:?}"
        );
        assert!(
            has(&|op| matches!(op, Operator::Ts { rise } if *rise == 3.0)),
            "Ts: {injected:?}"
        );
        assert!(
            has(&|op| matches!(op, Operator::SetFillGray { gray } if *gray == 0.5)),
            "the fill colour: {injected:?}"
        );
    }

    #[test]
    fn test_prescan_preserves_outer_ctm_for_deeply_nested_text() {
        // Regression test for prescan_text_regions loses outer CTM
        // context when text is deeply nested in graphics state with scaling cm
        // operators separated by >4KB of path data.
        //
        // Build a >256KB stream with:
        //   q / cm (scaling) / >4KB of filler / q / cm (translation) / BT...ET / Q / Q
        //
        // The forward CTM scan should capture the outer scaling and inject it
        // as part of the accumulated CTM before the text region. The injected
        // Cm should reflect the combined outer scaling × inner translation.
        let mut cs = Vec::new();

        // Outer graphics state with scaling
        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"0.1 0 0 0.1 50 50 cm\n");

        // >260KB of path filler to exceed the 256KB prescan threshold
        // and push the outer cm beyond the 4KB backward scan limit
        for i in 0..13000u32 {
            let line = format!(
                "{}.0 {}.0 m {}.0 {}.0 l n\n",
                i % 500,
                (i * 7) % 500,
                (i * 3) % 500,
                (i * 11) % 500
            );
            cs.extend_from_slice(line.as_bytes());
        }
        assert!(cs.len() > 256 * 1024, "stream must exceed 256KB prescan threshold");

        // Nested text with large-coordinate translation (scaled by outer 0.1x)
        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"1 0 0 1 3000 4000 cm\n");
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 80 Tf\n");
        cs.extend_from_slice(b"(Test) Tj\n");
        cs.extend_from_slice(b"ET\n");
        cs.extend_from_slice(b"Q\n");
        cs.extend_from_slice(b"Q\n");

        let mut ops = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();

        // The injected Cm should reflect the accumulated CTM at the BT position:
        // outer scaling (0.1) × inner translation (3000, 4000).
        // Net: a=0.1, d=0.1, e=0.1*3000+50=350, f=0.1*4000+50=450
        let cm_ops: Vec<_> = ops
            .iter()
            .filter(|op| matches!(op, Operator::Cm { .. }))
            .collect();
        assert!(!cm_ops.is_empty(), "expected at least 1 Cm operator (injected CTM)");

        // Verify the injected Cm includes the outer 0.1x scaling
        let has_scaled_cm = cm_ops.iter().any(|op| {
            matches!(op, Operator::Cm { a, d, .. } if (*a - 0.1).abs() < 0.01 && (*d - 0.1).abs() < 0.02)
        });
        assert!(
            has_scaled_cm,
            "injected Cm should include outer 0.1x scaling, got: {:?}",
            cm_ops
        );
    }

    #[test]
    fn test_prescan_captures_top_level_cm_with_no_enclosing_q() {
        // Regression test for a common CAD-exporter pattern
        // issues a single top-level `cm` (no enclosing q/Q at all) right at
        // the start of the stream, with text shortly after — within the
        // same <4KB window `find_region_start` scans backward from BT.
        // That scan only tracks q/Q; when it found no unmatched q and
        // reached all the way back to byte 0, it reported "nothing
        // missing" (hit_limit == false), silently discarding the leading
        // cm. The resulting text region started exactly at BT — excluding
        // the cm's bytes entirely — and no forward-scan fallback ever ran
        // to recover it, so the text was parsed under an identity CTM
        // instead of the real ~16.67x scale (matching the reported
        // extract_spans-vs-extract_chars position mismatch).
        let mut cs = Vec::new();

        // Top-level scaling cm — NO enclosing q, unlike the other prescan
        // tests in this module.
        cs.extend_from_slice(b"16.6666667 0 0 16.6666667 0 0 cm\n");

        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 80 Tf\n");
        cs.extend_from_slice(b"(G0.2) Tj\n");
        cs.extend_from_slice(b"ET\n");

        // >256KB of filler AFTER the text, so the overall stream crosses
        // the prescan fast-path threshold while the BT position itself
        // stays well within the first 4KB find_region_start scans.
        for i in 0..13000u32 {
            let line = format!(
                "{}.0 {}.0 m {}.0 {}.0 l n\n",
                i % 500,
                (i * 7) % 500,
                (i * 3) % 500,
                (i * 11) % 500
            );
            cs.extend_from_slice(line.as_bytes());
        }
        assert!(cs.len() > 256 * 1024, "stream must exceed 256KB prescan threshold");

        let mut ops = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();

        let cm_ops: Vec<_> = ops
            .iter()
            .filter(|op| matches!(op, Operator::Cm { .. }))
            .collect();
        let has_scaled_cm = cm_ops.iter().any(|op| {
            matches!(
                op,
                Operator::Cm { a, d, .. }
                    if (*a - 16.666_666).abs() < 0.01 && (*d - 16.666_666).abs() < 0.01
            )
        });
        assert!(
            has_scaled_cm,
            "the top-level 16.6667x cm (no enclosing q) must not be silently \
             dropped, got: {:?}",
            cm_ops
        );
    }

    /// `null`, `true` and `false` are objects, and no operator takes one: they are
    /// passed over wherever a stream is read, and a run of them is read once.
    #[test]
    fn test_keyword_operands_are_passed_over_in_one_reading() {
        let shown = parse_content_stream(b"BT [(text)] null TJ 1 true 2 false Td ET").unwrap();
        assert_eq!(
            format!("{shown:?}"),
            format!("{:?}", parse_content_stream(b"BT [(text)] TJ 1 2 Td ET").unwrap())
        );

        for end in ["", " unknown", " <<", " % comment", " )"] {
            let run = "null true ".repeat(100_000);
            for content in [format!("BT {run}{end}"), format!("{run}{end}")] {
                let started = crate::test_clock::thread_cpu();
                let _ = parse_content_stream(content.as_bytes());
                let _ = parse_and_execute_text_only(content.as_bytes(), |_| Ok(()));
                let _ = parse_content_stream_paths_only(content.as_bytes());
                let _ = parse_content_stream_images_only(content.as_bytes());
                let taken = crate::test_clock::thread_cpu().saturating_sub(started);
                assert!(taken < std::time::Duration::from_secs(5), "{end:?}: {taken:?}");
            }
        }
    }

    /// Each text object is given the font it inherits: shared while it is short,
    /// and left to the reading of the whole stream when it is longer than a name
    /// may be (Annex C, Table C.1).
    #[test]
    fn test_a_font_name_longer_than_a_name_may_be_is_not_handed_to_each_text_object() {
        let states = |length: usize| {
            let data = format!("/{} 9 Tf BT ET", "n".repeat(length));
            let states = forward_scan_ctm(data.as_bytes(), &[data.len() - 5])?;
            states[0]
                .font
                .as_ref()
                .map(|(name, size)| (name.len(), *size))
        };
        assert_eq!(states(127), Some((127, 9.0)));
        assert_eq!(states(128), None);
    }

    #[test]
    fn test_prescan_forward_ctm_injects_font_state() {
        // When BT blocks share font state (second BT has no Tf), the forward
        // CTM scan should track the font and inject it so font_size is correct.
        let mut cs = Vec::new();

        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"0.1 0 0 0.1 50 50 cm\n");

        // Filler to exceed 256KB prescan threshold
        for i in 0..13000u32 {
            let line = format!(
                "{}.0 {}.0 m {}.0 {}.0 l n\n",
                i % 500,
                (i * 7) % 500,
                (i * 3) % 500,
                (i * 11) % 500
            );
            cs.extend_from_slice(line.as_bytes());
        }
        assert!(cs.len() > 256 * 1024);

        // First BT sets the font
        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"1 0 0 1 1000 2000 cm\n");
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 80 Tf\n");
        cs.extend_from_slice(b"(First) Tj\n");
        cs.extend_from_slice(b"ET\n");

        // Second BT inherits font (no Tf) — same q scope
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"(Second) Tj\n");
        cs.extend_from_slice(b"ET\n");
        cs.extend_from_slice(b"Q\n");
        cs.extend_from_slice(b"Q\n");

        let mut ops = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();

        // Both BT blocks should have a Tf injected (either explicit or from forward scan)
        let tf_ops: Vec<_> = ops
            .iter()
            .filter(|op| matches!(op, Operator::Tf { .. }))
            .collect();
        assert!(
            tf_ops.len() >= 2,
            "expected Tf for both BT blocks (explicit + inherited), got {}",
            tf_ops.len()
        );
    }

    #[test]
    fn test_prescan_forward_ctm_restores_after_nested_scope() {
        // After a q/cm/Q block, the CTM should be restored. Text after the
        // nested scope should get the outer CTM, not the inner one.
        let mut cs = Vec::new();

        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"1 0 0 1 0 0 cm\n"); // identity (outer)

        // Filler to exceed 256KB
        for i in 0..13000u32 {
            let line = format!(
                "{}.0 {}.0 m {}.0 {}.0 l n\n",
                i % 500,
                (i * 7) % 500,
                (i * 3) % 500,
                (i * 11) % 500
            );
            cs.extend_from_slice(line.as_bytes());
        }
        assert!(cs.len() > 256 * 1024);

        // Nested scope with large scaling
        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"10 0 0 10 0 0 cm\n"); // 10x scale
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 12 Tf\n");
        cs.extend_from_slice(b"(Scaled) Tj\n");
        cs.extend_from_slice(b"ET\n");
        cs.extend_from_slice(b"Q\n"); // restore — 10x scale gone

        // Text after the nested scope should NOT have 10x scale
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 12 Tf\n");
        cs.extend_from_slice(b"(Normal) Tj\n");
        cs.extend_from_slice(b"ET\n");
        cs.extend_from_slice(b"Q\n");

        let mut ops = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();

        // Collect all injected Cm operators
        let cm_ops: Vec<_> = ops
            .iter()
            .filter_map(|op| {
                if let Operator::Cm { a, .. } = op {
                    Some(*a)
                } else {
                    None
                }
            })
            .collect();

        // Should have at least 2 Cm injections (one for each BT region)
        assert!(cm_ops.len() >= 2, "expected at least 2 Cm operators, got {:?}", cm_ops);

        // The second Cm (for "Normal" text) should NOT have the 10x scale.
        // It should be ~1.0 (identity outer CTM).
        let last_cm = cm_ops.last().unwrap();
        assert!(
            (*last_cm - 1.0).abs() < 0.1,
            "CTM after nested Q should be restored to ~1.0, got {}",
            last_cm
        );
    }

    #[test]
    fn test_prescan_forward_ctm_multiple_depths() {
        // Multiple BT blocks at different nesting depths should each get
        // the correct CTM for their position in the graphics state stack.
        let mut cs = Vec::new();

        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"0.5 0 0 0.5 100 100 cm\n"); // outer: 0.5x scale + translate

        // Filler
        for i in 0..13000u32 {
            let line = format!(
                "{}.0 {}.0 m {}.0 {}.0 l n\n",
                i % 500,
                (i * 7) % 500,
                (i * 3) % 500,
                (i * 11) % 500
            );
            cs.extend_from_slice(line.as_bytes());
        }
        assert!(cs.len() > 256 * 1024);

        // BT at depth 1 (inside 0.5x scaling)
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 20 Tf\n");
        cs.extend_from_slice(b"(Depth1) Tj\n");
        cs.extend_from_slice(b"ET\n");

        // BT at depth 2 (inside 0.5x + additional 2x = net 1x)
        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"2 0 0 2 0 0 cm\n");
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 20 Tf\n");
        cs.extend_from_slice(b"(Depth2) Tj\n");
        cs.extend_from_slice(b"ET\n");
        cs.extend_from_slice(b"Q\n");

        cs.extend_from_slice(b"Q\n");

        let mut ops = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();

        let cm_ops: Vec<_> = ops
            .iter()
            .filter_map(|op| {
                if let Operator::Cm { a, .. } = op {
                    Some(*a)
                } else {
                    None
                }
            })
            .collect();

        assert!(
            cm_ops.len() >= 2,
            "expected at least 2 Cm operators for 2 BT blocks, got {:?}",
            cm_ops
        );

        // First Cm should have scale ~0.5 (outer only)
        assert!(
            (cm_ops[0] - 0.5).abs() < 0.05,
            "First BT should get outer 0.5x CTM, got {}",
            cm_ops[0]
        );

        // Second Cm should have scale ~1.0 (0.5 × 2.0)
        assert!(
            (cm_ops[1] - 1.0).abs() < 0.1,
            "Second BT should get composed 0.5×2.0=1.0 CTM, got {}",
            cm_ops[1]
        );
    }

    // ── Error handling / malformed streams ───────────────────────────

    #[test]
    fn test_parse_recovers_from_garbage_bytes() {
        // Garbage followed by valid operators
        let mut stream = vec![0xFF, 0xFE, 0xFD];
        stream.extend_from_slice(b" BT (Hello) Tj ET");
        let ops = parse_content_stream(&stream).unwrap();
        // Should recover and parse the text block
        assert!(ops.iter().any(|op| matches!(op, Operator::BeginText)));
        assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
    }

    #[test]
    fn test_parse_truncated_inline_image() {
        // BI without matching EI
        let stream = b"BI /W 2 /H 2 ID AAAA";
        let ops = parse_content_stream(stream).unwrap();
        // Should not crash; may produce 0 ops or recover gracefully
        // The parser should handle the missing EI
        let _ = ops; // just ensure no panic
    }

    #[test]
    fn test_parse_unbalanced_bt_et() {
        // Extra ET without matching BT
        let stream = b"ET";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Operator::EndText));
    }

    #[test]
    fn test_parse_missing_operands() {
        // Td with no operands cannot be run (ISO 32000-1 §9.4.2 gives it two):
        // it is skipped, as an inert `Other`, not run with zero defaults.
        let stream = b"Td";
        let ops = parse_content_stream(stream).unwrap();
        assert!(
            ops.iter().all(|op| !matches!(op, Operator::Td { .. })),
            "an operator without its operands is skipped: {ops:?}"
        );
    }

    #[test]
    fn test_parse_stream_with_only_comments() {
        let stream = b"% This is a comment\n% Another comment\n";
        let ops = parse_content_stream(stream).unwrap();
        // Comments should be skipped, resulting in no operators
        // The parser skips unknown bytes, so comments are handled gracefully
        let _ = ops;
    }

    // ── Complex / combined streams ──────────────────────────────────

    #[test]
    fn test_parse_complete_page_stream() {
        // Simulates a realistic mini-page content stream
        let stream = b"q\n\
            1 0 0 1 72 720 cm\n\
            /GS0 gs\n\
            BT\n\
            /F1 12 Tf\n\
            0 0 Td\n\
            14 TL\n\
            (First line) Tj\n\
            T*\n\
            (Second line) Tj\n\
            ET\n\
            Q\n\
            0 0 612 792 re\n\
            S";
        let ops = parse_content_stream(stream).unwrap();
        assert!(ops.len() >= 10);

        // Check key operators are present
        assert!(matches!(ops[0], Operator::SaveState));
        assert!(matches!(ops[1], Operator::Cm { .. }));
        assert!(matches!(ops[2], Operator::SetExtGState { .. }));
        assert!(matches!(ops[3], Operator::BeginText));
        assert!(ops.iter().any(|op| matches!(op, Operator::TStar)));
        assert!(ops.iter().any(|op| matches!(op, Operator::EndText)));
        assert!(ops.iter().any(|op| matches!(op, Operator::RestoreState)));
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::Rectangle { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::Stroke)));
    }

    #[test]
    fn test_parse_mixed_text_and_graphics() {
        let stream = b"q\n\
            0 0 100 100 re W n\n\
            BT /F1 10 Tf 0 0 Td (Hello) Tj ET\n\
            1 0 0 rg\n\
            0 0 m 100 0 l 100 100 l h f\n\
            Q";
        let ops = parse_content_stream(stream).unwrap();
        assert!(ops.len() > 5);
        // Verify text and graphics operators are both present
        assert!(ops.iter().any(|op| matches!(op, Operator::BeginText)));
        assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::MoveTo { .. })));
        assert!(ops.iter().any(|op| matches!(op, Operator::Fill)));
    }

    #[test]
    fn test_parse_tj_with_hex_strings_in_array() {
        let stream = b"[<48656C6C6F> -50 <576F726C64>] TJ";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::TJ { array } => {
                assert_eq!(array.len(), 3);
                match &array[0] {
                    TextElement::String(s) => assert_eq!(s, b"Hello"),
                    _ => panic!("Expected string"),
                }
                assert!(matches!(array[1], TextElement::Offset(_)));
                match &array[2] {
                    TextElement::String(s) => assert_eq!(s, b"World"),
                    _ => panic!("Expected string"),
                }
            },
            _ => panic!("Expected TJ"),
        }
    }

    #[test]
    fn test_parse_td_with_varied_whitespace() {
        // Operators separated by various whitespace types
        let stream = b"100\t200\nTd";
        let ops = parse_content_stream(stream).unwrap();
        assert_eq!(ops.len(), 1);
        match &ops[0] {
            Operator::Td { tx, ty } => {
                assert_eq!(*tx, 100.0);
                assert_eq!(*ty, 200.0);
            },
            _ => panic!("Expected Td"),
        }
    }

    #[test]
    fn test_parse_multiple_bt_et_blocks() {
        let stream = b"BT (A) Tj ET BT (B) Tj ET BT (C) Tj ET";
        let ops = parse_content_stream(stream).unwrap();
        // 3 blocks * 3 ops each = 9 ops
        assert_eq!(ops.len(), 9);
        let bt_count = ops
            .iter()
            .filter(|op| matches!(op, Operator::BeginText))
            .count();
        let et_count = ops
            .iter()
            .filter(|op| matches!(op, Operator::EndText))
            .count();
        assert_eq!(bt_count, 3);
        assert_eq!(et_count, 3);
    }

    // ── Fast parser (parse_text_operator_fast) tests via text_only ──

    #[test]
    fn test_fast_parser_tf_operator() {
        let stream = b"BT /Helvetica 14.5 Tf ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert_eq!(ops.len(), 3);
        match &ops[1] {
            Operator::Tf { font, size } => {
                assert_eq!(font, "Helvetica");
                assert!((size - 14.5).abs() < 0.01);
            },
            _ => panic!("Expected Tf from fast parser"),
        }
    }

    #[test]
    fn test_fast_parser_td_operator() {
        let stream = b"BT 72.5 -14.0 Td ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops.iter().any(|op| matches!(op, Operator::Td { tx, ty }
            if (*tx - 72.5).abs() < 0.01 && (*ty - (-14.0)).abs() < 0.01)));
    }

    #[test]
    fn test_fast_parser_td_upper_operator() {
        let stream = b"BT 10 -12 TD ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops.iter().any(|op| matches!(op, Operator::TD { tx, ty }
            if (*tx - 10.0).abs() < 0.01 && (*ty - (-12.0)).abs() < 0.01)));
    }

    #[test]
    fn test_fast_parser_tm_operator() {
        let stream = b"BT 1 0 0 1 72 700 Tm ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::Tm { a, b, c, d, e, f }
            if *a == 1.0 && *b == 0.0 && *c == 0.0 && *d == 1.0 && *e == 72.0 && *f == 700.0)));
    }

    #[test]
    fn test_fast_parser_tstar_operator() {
        let stream = b"BT T* ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops.iter().any(|op| matches!(op, Operator::TStar)));
    }

    #[test]
    fn test_fast_parser_tj_with_hex_string() {
        let stream = b"BT <48656C6C6F> Tj ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops.iter().any(|op| {
            if let Operator::Tj { text } = op {
                text == b"Hello"
            } else {
                false
            }
        }));
    }

    #[test]
    fn test_fast_parser_tj_array() {
        let stream = b"BT [(AB) -100 (CD)] TJ ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::TJ { array } if array.len() == 3)));
    }

    #[test]
    fn test_fast_parser_quote_operator() {
        let stream = b"BT (Line2) ' ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops.iter().any(|op| matches!(op, Operator::Quote { .. })));
    }

    #[test]
    fn test_fast_parser_double_quote_operator() {
        let stream = b"BT 1 2 (text) \" ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::DoubleQuote { .. })));
    }

    #[test]
    fn test_fast_parser_color_ops_inside_bt() {
        let stream = b"BT 1 0 0 rg 0 g ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::SetFillRgb { .. })));
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::SetFillGray { .. })));
    }

    #[test]
    fn test_fast_parser_gs_inside_bt() {
        let stream = b"BT /GS1 gs ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops.iter().any(
            |op| matches!(op, Operator::SetExtGState { ref dict_name } if dict_name == "GS1")
        ));
    }

    #[test]
    fn test_fast_parser_do_inside_bt() {
        let stream = b"BT /XObj1 Do ET";
        let ops = parse_content_stream_text_only(stream).unwrap();
        assert!(ops
            .iter()
            .any(|op| matches!(op, Operator::Do { ref name } if name == "XObj1")));
    }

    // ── Helper function tests ───────────────────────────────────────

    #[test]
    fn test_is_operator_start() {
        assert!(is_operator_start(b'B'));
        assert!(is_operator_start(b'a'));
        assert!(is_operator_start(b'\''));
        assert!(is_operator_start(b'"'));
        assert!(is_operator_start(b'*'));
        assert!(!is_operator_start(b'0'));
        assert!(!is_operator_start(b' '));
        assert!(!is_operator_start(b'('));
        assert!(!is_operator_start(b'/'));
    }

    #[test]
    fn test_is_whitespace() {
        // NUL (0x00) is one of the six PDF white-space chars (ISO 32000-1:2008 §7.2, Table 1).
        assert!(is_whitespace(0x00));
        assert!(is_whitespace(b' '));
        assert!(is_whitespace(b'\t'));
        assert!(is_whitespace(b'\r'));
        assert!(is_whitespace(b'\n'));
        assert!(is_whitespace(0x0C));
        assert!(!is_whitespace(b'A'));
        assert!(!is_whitespace(b'0'));
    }

    #[test]
    fn test_is_whitespace_or_delimiter() {
        assert!(is_whitespace_or_delimiter(b' '));
        assert!(is_whitespace_or_delimiter(b'('));
        assert!(is_whitespace_or_delimiter(b')'));
        assert!(is_whitespace_or_delimiter(b'<'));
        assert!(is_whitespace_or_delimiter(b'>'));
        assert!(is_whitespace_or_delimiter(b'['));
        assert!(is_whitespace_or_delimiter(b']'));
        assert!(is_whitespace_or_delimiter(b'{'));
        assert!(is_whitespace_or_delimiter(b'}'));
        assert!(is_whitespace_or_delimiter(b'/'));
        assert!(is_whitespace_or_delimiter(b'%'));
        assert!(!is_whitespace_or_delimiter(b'A'));
        assert!(!is_whitespace_or_delimiter(b'0'));
    }

    #[test]
    fn test_parse_float_fast() {
        assert_eq!(parse_float_fast(b"123"), Some((123.0, 3)));
        assert_eq!(parse_float_fast(b"-45"), Some((-45.0, 3)));
        assert_eq!(parse_float_fast(b"+10"), Some((10.0, 3)));
        assert_eq!(parse_float_fast(b"0.5"), Some((0.5, 3)));
        assert_eq!(parse_float_fast(b".25"), Some((0.25, 3)));
        assert_eq!(parse_float_fast(b"-0.001"), Some((-0.001, 6)));
        assert_eq!(parse_float_fast(b"0"), Some((0.0, 1)));
        // No digits at all
        assert_eq!(parse_float_fast(b"abc"), None);
        assert_eq!(parse_float_fast(b""), None);
        // Sign only
        assert_eq!(parse_float_fast(b"-"), None);
        assert_eq!(parse_float_fast(b"+"), None);
    }

    #[test]
    fn test_parse_literal_string_fast_simple() {
        let data = b"(Hello)";
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, end) = result.unwrap();
        assert_eq!(bytes, b"Hello");
        assert_eq!(end, 7);
    }

    #[test]
    fn test_parse_literal_string_fast_with_escapes() {
        let data = b"(Hello\\nWorld)";
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _end) = result.unwrap();
        // Should decode \n to newline
        assert!(bytes.contains(&b'\n'));
    }

    /// §7.3.4.2: an unescaped CR, LF or CR LF inside a literal string is one
    /// LINE FEED; the escape `\r` keeps its own byte.
    #[test]
    fn test_parse_literal_string_fast_normalises_end_of_line() {
        let read = |data: &[u8]| parse_literal_string_fast(data, 0).unwrap().0;
        assert_eq!(read(b"(a\r\nb)"), b"a\nb");
        assert_eq!(read(b"(a\rb)"), b"a\nb");
        assert_eq!(read(b"(a\nb)"), b"a\nb");
        assert_eq!(read(b"(a\\rb)"), b"a\rb");
        assert_eq!(read(b"(a\r\n(b)\r)"), b"a\n(b)\n");
        // The end position is past the closing parenthesis.
        assert_eq!(parse_literal_string_fast(b"(a\r\nb) Tj", 0).unwrap().1, 6);
    }

    #[test]
    fn test_parse_literal_string_fast_nested_parens() {
        let data = b"(Hello (World))";
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes, b"Hello (World)");
    }

    #[test]
    fn test_parse_literal_string_fast_octal_escape() {
        let data = b"(\\101)"; // \101 = 'A' in octal
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes, b"A");
    }

    #[test]
    fn test_parse_literal_string_fast_all_escapes() {
        let data = b"(\\n\\r\\t\\b\\f\\\\\\(\\))";
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes, &[b'\n', b'\r', b'\t', 0x08, 0x0C, b'\\', b'(', b')']);
    }

    #[test]
    fn test_parse_literal_string_fast_line_continuation_cr() {
        // Backslash-CR should be ignored (line continuation)
        let data = b"(AB\\\rCD)";
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes, b"ABCD");
    }

    #[test]
    fn test_parse_literal_string_fast_line_continuation_lf() {
        // Backslash-LF should be ignored (line continuation)
        let data = b"(AB\\\nCD)";
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes, b"ABCD");
    }

    #[test]
    fn test_parse_literal_string_fast_line_continuation_crlf() {
        // Backslash-CRLF should be ignored (line continuation)
        let data = b"(AB\\\r\nCD)";
        let result = parse_literal_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes, b"ABCD");
    }

    #[test]
    fn test_parse_literal_string_fast_unterminated() {
        // §7.3.4.2 wants balanced parentheses; when the data ends inside the
        // string it runs to the end, and parsing stops there.
        let data = b"(Hello";
        let result = parse_literal_string_fast(data, 0);
        assert_eq!(result, Some((b"Hello".to_vec(), data.len())));
        let nested = b"(He(llo";
        assert_eq!(parse_literal_string_fast(nested, 0), Some((b"He(llo".to_vec(), nested.len())));
    }

    #[test]
    fn test_parse_hex_string_fast_basic() {
        let data = b"<48656C6C6F>";
        let result = parse_hex_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, end) = result.unwrap();
        assert_eq!(bytes, b"Hello");
        assert_eq!(end, 12);
    }

    #[test]
    fn test_parse_hex_string_fast_with_whitespace() {
        let data = b"<48 65 6C 6C 6F>";
        let result = parse_hex_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes, b"Hello");
    }

    #[test]
    fn test_parse_hex_string_fast_odd_nibbles() {
        let data = b"<ABC>";
        let result = parse_hex_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert_eq!(bytes.len(), 2);
        assert_eq!(bytes[0], 0xAB);
        assert_eq!(bytes[1], 0xC0);
    }

    #[test]
    fn test_parse_hex_string_fast_empty() {
        let data = b"<>";
        let result = parse_hex_string_fast(data, 0);
        assert!(result.is_some());
        let (bytes, _) = result.unwrap();
        assert!(bytes.is_empty());
    }

    #[test]
    fn test_parse_hex_string_fast_unterminated() {
        // Runs to the end of the data, like an unterminated literal string.
        let data = b"<4865";
        let result = parse_hex_string_fast(data, 0);
        assert_eq!(result, Some((b"He".to_vec(), data.len())));
    }

    #[test]
    fn test_hex_nibble() {
        assert_eq!(hex_nibble(b'0'), Some(0));
        assert_eq!(hex_nibble(b'9'), Some(9));
        assert_eq!(hex_nibble(b'a'), Some(10));
        assert_eq!(hex_nibble(b'f'), Some(15));
        assert_eq!(hex_nibble(b'A'), Some(10));
        assert_eq!(hex_nibble(b'F'), Some(15));
        assert_eq!(hex_nibble(b'G'), None);
        assert_eq!(hex_nibble(b' '), None);
    }

    #[test]
    fn test_parse_name_fast() {
        let data = b"/Font1 12";
        let (name, end) = parse_name_fast(data, 0);
        assert_eq!(name, "Font1");
        assert_eq!(end, 6);
    }

    #[test]
    fn test_parse_name_fast_empty() {
        let data = b"/ next";
        let (name, end) = parse_name_fast(data, 0);
        assert_eq!(name, "");
        assert_eq!(end, 1);
    }

    #[test]
    fn test_parse_tj_array_fast_basic() {
        let data = b"[(AB) -100 (CD)]";
        let result = parse_tj_array_fast(data, 0);
        assert!(result.is_some());
        let (elements, end) = result.unwrap();
        assert_eq!(elements.len(), 3);
        assert_eq!(end, 16);
        assert!(matches!(&elements[0], TextElement::String(s) if s == b"AB"));
        assert!(matches!(elements[1], TextElement::Offset(f) if (f + 100.0).abs() < 0.01));
        assert!(matches!(&elements[2], TextElement::String(s) if s == b"CD"));
    }

    #[test]
    fn test_parse_tj_array_fast_with_hex() {
        let data = b"[<4142> 50 <4344>]";
        let result = parse_tj_array_fast(data, 0);
        assert!(result.is_some());
        let (elements, _) = result.unwrap();
        assert_eq!(elements.len(), 3);
    }

    #[test]
    fn test_parse_tj_array_fast_empty() {
        let data = b"[]";
        let result = parse_tj_array_fast(data, 0);
        assert!(result.is_some());
        let (elements, _) = result.unwrap();
        assert!(elements.is_empty());
    }

    #[test]
    fn test_parse_tj_array_fast_unterminated() {
        let data = b"[(AB) -100";
        let result = parse_tj_array_fast(data, 0);
        assert!(result.is_none());
    }

    #[test]
    fn test_parse_six_floats_valid() {
        let data = b"1 0 0 1 72 700";
        let result = parse_six_floats(data);
        assert!(result.is_some());
        let (a, b, c, d, e, f) = result.unwrap();
        assert_eq!(a, 1.0);
        assert_eq!(b, 0.0);
        assert_eq!(c, 0.0);
        assert_eq!(d, 1.0);
        assert_eq!(e, 72.0);
        assert_eq!(f, 700.0);
    }

    #[test]
    fn test_parse_six_floats_too_few() {
        let data = b"1 0 0";
        let result = parse_six_floats(data);
        assert!(result.is_none());
    }

    #[test]
    fn test_parse_six_floats_with_negatives() {
        let data = b"-1 0.5 0 -0.5 -72 700.5";
        let result = parse_six_floats(data);
        assert!(result.is_some());
        let (a, _b, _c, d, e, f) = result.unwrap();
        assert_eq!(a, -1.0);
        assert_eq!(d, -0.5);
        assert_eq!(e, -72.0);
        assert!((f - 700.5).abs() < 0.01);
    }

    #[test]
    fn test_parse_six_floats_invalid() {
        let data = b"not numbers";
        let result = parse_six_floats(data);
        assert!(result.is_none());
    }

    // ── scan_to_et tests ────────────────────────────────────────────

    #[test]
    fn test_scan_to_et_basic() {
        let data = b"/F1 12 Tf (Hello) Tj ET";
        let result = scan_to_et(data);
        assert!(result.is_some());
        // Should return data after ET
        let remaining = result.unwrap();
        assert!(remaining.is_empty() || remaining[0] != b'E');
    }

    #[test]
    fn test_scan_to_et_with_string_containing_et() {
        // "ET" inside a string should not be matched
        let data = b"(text ET here) Tj ET";
        let result = scan_to_et(data);
        assert!(result.is_some());
    }

    #[test]
    fn test_scan_to_et_no_et() {
        let data = b"/F1 12 Tf (Hello) Tj";
        let result = scan_to_et(data);
        assert!(result.is_none());
    }

    fn unended_text_reports() -> usize {
        crate::extractors::warnings::drain_global_warnings()
            .iter()
            .filter(|w| {
                w.category == crate::extractors::warnings::WarningCategory::SpecViolation
                    && w.message.contains("with no ET")
            })
            .count()
    }

    /// The path operators after a text object with no `ET` are read, and the
    /// malformed text object is reported.
    #[test]
    fn test_paths_after_a_text_object_with_no_end_are_read_and_reported() {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let ops =
            parse_content_stream_paths_only(b"BT /F1 12 Tf (Hello) Tj 10 10 m 90 90 l S").unwrap();
        assert!(
            ops.iter().any(|o| matches!(o, Operator::MoveTo { .. })),
            "the moveto was dropped: {ops:?}"
        );
        assert!(ops.iter().any(|o| matches!(o, Operator::LineTo { .. })), "{ops:?}");
        assert!(ops.iter().any(|o| matches!(o, Operator::Stroke)), "{ops:?}");
        assert_eq!(unended_text_reports(), 1);

        // **The control.** A whole text object is skipped with no report.
        let ops = parse_content_stream_paths_only(b"BT (Hello) Tj ET 10 10 m 90 90 l S").unwrap();
        assert!(ops.iter().any(|o| matches!(o, Operator::MoveTo { .. })), "{ops:?}");
        assert_eq!(unended_text_reports(), 0);
    }

    /// The byte-level reading of colour-space, colour and `gs` operators gives
    /// what the full parser gives, and what it cannot read it leaves to it.
    #[test]
    fn test_the_path_reader_reads_colour_operators_as_the_full_parser_does() {
        let streams: [&[u8]; 21] = [
            b"/CS0 cs",
            b"/CS0 CS",
            b"/GS1 gs",
            b"0.5 sc",
            b"1 0 0 sc",
            b"1 0 0 0 SC",
            b"0.25 0.5 scn",
            b"1 SCN",
            b"sc",
            b"9 /CS0 cs",
            b"/Esc#20ape cs",
            b"1 0 /P1 scn",
            b"/A /B cs",
            b"+.5 -.25 1. sc",
            b"(a) 1 sc",
            b"[1 2] 1 sc",
            b"1 %c\n2 sc",
            b"true 1 sc",
            b"<</A 1>> 1 sc",
            b"1 /A cs",
            b"/A /B gs",
        ];
        for stream in streams {
            let fast = parse_content_stream_paths_only(stream).unwrap();
            let full = parse_content_stream(stream).unwrap();
            assert_eq!(
                format!("{fast:?}"),
                format!("{full:?}"),
                "{}",
                String::from_utf8_lossy(stream)
            );
        }
    }

    /// The path reader keeps the operators that set a colour in a colour
    /// space, and the graphics state `gs` names: a path is painted in them.
    #[test]
    fn test_the_path_reader_keeps_colour_space_and_graphics_state_operators() {
        let ops = parse_content_stream_paths_only(
            b"/CS0 cs 1 sc /CS1 CS 0.5 0.25 SC /P1 scn /GS1 gs 0 0 10 10 re f",
        )
        .unwrap();
        assert!(
            matches!(&ops[0], Operator::SetFillColorSpace { name } if name == "CS0"),
            "{ops:?}"
        );
        assert!(
            matches!(&ops[1], Operator::SetFillColor { components } if components == &[1.0]),
            "{ops:?}"
        );
        assert!(
            matches!(&ops[2], Operator::SetStrokeColorSpace { name } if name == "CS1"),
            "{ops:?}"
        );
        assert!(
            matches!(&ops[3], Operator::SetStrokeColor { components } if components == &[0.5, 0.25]),
            "{ops:?}"
        );
        assert!(matches!(&ops[4], Operator::SetFillColorN { name: Some(_), .. }), "{ops:?}");
        assert!(
            matches!(&ops[5], Operator::SetExtGState { dict_name } if dict_name == "GS1"),
            "{ops:?}"
        );
        assert!(matches!(&ops[6], Operator::Rectangle { .. }), "{ops:?}");
    }

    /// An image drawn after a text object with no `ET` is found, and the
    /// malformed text object is reported.
    #[test]
    fn test_an_image_after_a_text_object_with_no_end_is_found_and_reported() {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let ops = parse_content_stream_images_only(
            b"BT /F1 12 Tf (Hello) Tj q 50 0 0 50 0 0 cm /Im0 Do Q",
        )
        .unwrap();
        assert!(
            ops.iter()
                .any(|o| matches!(o, Operator::Do { name } if name == "Im0")),
            "the image was dropped: {ops:?}"
        );
        assert_eq!(unended_text_reports(), 1);
    }

    /// A long run of `BT`s with no `ET` is read in one pass: each `BT` after
    /// the first finds no `ET` without scanning the rest of the stream again.
    /// At one scan per `BT` this stream would cost about 10^11 byte reads.
    #[test]
    fn test_a_long_run_of_text_objects_with_no_end_is_read_in_one_pass() {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let mut data = b"BT ".repeat(200_000);
        data.extend_from_slice(b"10 10 m 90 90 l S");
        let paths = parse_content_stream_paths_only(&data).unwrap();
        assert!(paths.iter().any(|o| matches!(o, Operator::Stroke)), "the stroke was dropped");
        let images = parse_content_stream_images_only(&data).unwrap();
        assert!(images.len() <= 4, "{} operators from a run of BTs", images.len());
        assert_eq!(unended_text_reports(), 1, "reported once, not once per BT");
    }

    #[test]
    fn test_scan_to_et_in_hex_string() {
        // ET inside a hex string should not be matched
        let data = b"<4554> Tj ET";
        let result = scan_to_et(data);
        assert!(result.is_some());
    }

    // ── scan_graphics_region tests ──────────────────────────────────

    #[test]
    fn test_scan_graphics_region_finds_bt() {
        let data = b"100 200 m 300 400 l BT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. }));
    }

    #[test]
    fn test_scan_graphics_region_finds_bi() {
        let data = b"100 200 m BI";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::InlineImage { .. }));
    }

    #[test]
    fn test_scan_graphics_region_end_of_data() {
        let data = b"100 200 300 ";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::EndOfData));
    }

    #[test]
    fn test_scan_graphics_region_skips_path_ops() {
        // A stream with only skippable path operators followed by BT
        let data = b"100 200 m 300 400 l h f BT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. }));
    }

    #[test]
    fn test_scan_graphics_region_unmatched_q() {
        // Q without matching q should yield SimpleOp
        let data = b"Q";
        let result = scan_graphics_region(data);
        assert!(matches!(
            result,
            ScanResult::SimpleOp {
                op: Operator::RestoreState,
                ..
            }
        ));
    }

    #[test]
    fn test_scan_graphics_region_deferred_q_with_trigger() {
        // q followed by Do should yield DeferredThenText
        let data = b"q 1 0 0 1 0 0 cm /Im1 Do";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::DeferredThenText { .. }));
    }

    #[test]
    fn test_scan_graphics_region_cm_with_inline_floats() {
        // cm outside q context should try inline parse
        let data = b"1 0 0 1 72 700 cm";
        let result = scan_graphics_region(data);
        match result {
            ScanResult::SimpleOp {
                op: Operator::Cm { a, b, c, d, e, f },
                ..
            } => {
                assert_eq!(a, 1.0);
                assert_eq!(b, 0.0);
                assert_eq!(c, 0.0);
                assert_eq!(d, 1.0);
                assert_eq!(e, 72.0);
                assert_eq!(f, 700.0);
            },
            _ => panic!(
                "Expected SimpleOp with Cm, got {:?}",
                match result {
                    ScanResult::EndOfData => "EndOfData",
                    ScanResult::FoundBT { .. } => "FoundBT",
                    ScanResult::InlineImage { .. } => "InlineImage",
                    ScanResult::NeedFullParse { .. } => "NeedFullParse",
                    ScanResult::DeferredThenText { .. } => "DeferredThenText",
                    ScanResult::SimpleOp { .. } => "SimpleOp (wrong variant)",
                    ScanResult::ClipPath { .. } => "ClipPath",
                }
            ),
        }
    }

    #[test]
    fn test_nested_clips_carried_to_a_text_region_stay_within_the_bound() {
        // Each level clips to two wide rectangles that overlap every one of
        // the level above, so the intersections would double level by level.
        let mut data = String::new();
        for i in 0..5000 {
            let y = i as f32 * 0.01;
            data.push_str(&format!("q 0 {y} 600 1 re 0 {} 600 1 re W n\n", y + 0.5));
        }
        let bt = data.len();
        data.push_str("BT /F1 12 Tf (x) Tj ET\n");
        for _ in 0..5000 {
            data.push_str("Q\n");
        }
        let states = forward_scan_ctm(data.as_bytes(), &[bt]).expect("states");
        let region = states[0].clip.as_ref().expect("a region");
        assert!(region.len() <= PRESCAN_MAX_CLIP_RECTS, "{} rectangles", region.len());
        assert!(PrescanClip::operators(region).len() <= PRESCAN_MAX_CLIP_RECTS + 2);
    }

    #[test]
    fn test_a_clip_built_of_lines_reaches_the_text_reader_whole() {
        // The text-only reading of a region hands a clip's path on whole,
        // inside a `q` and outside one: every `m` and `l`, then the clip.
        for data in [
            &b"q 75 938 m 6373 938 l 6373 5436 l 75 5436 l 75 938 l W n BT ET Q"[..],
            &b"75 938 m 6373 938 l 6373 5436 l 75 5436 l 75 938 l W n BT ET"[..],
        ] {
            let mut ops = Vec::new();
            parse_region_text_only(
                data,
                &mut |op| {
                    ops.push(op);
                    Ok(())
                },
                true,
            )
            .unwrap();
            let lines = ops
                .iter()
                .filter(|o| matches!(o, Operator::LineTo { .. }))
                .count();
            let moves = ops
                .iter()
                .filter(|o| matches!(o, Operator::MoveTo { .. }))
                .count();
            assert_eq!((moves, lines), (1, 4), "{ops:?}");
            let clip = ops.iter().position(|o| matches!(o, Operator::ClipNonZero));
            let clip = clip.expect("the clip");
            assert!(matches!(ops[clip + 1], Operator::EndPath), "{ops:?}");
        }
    }

    #[test]
    fn test_the_path_of_a_clip_is_read_to_the_operator_that_ends_it() {
        for (after, built, ended) in [
            (" n q", "", Some(" n")),
            ("\nf* BT", "", Some("\nf*")),
            (
                " 0 0 -9.5 9 re % n\n W* h S",
                " 0 0 -9.5 9 re % n\n W* h",
                Some(" 0 0 -9.5 9 re % n\n W* h S"),
            ),
            (" 1 2 l BT n", " 1 2 l", None),
            (" /GS gs n", "", None),
            (" 1 2", "", None),
            ("", "", None),
        ] {
            let data = format!("re W{after}");
            let (to, end) = clip_path_end(data.as_bytes(), 4);
            assert_eq!((&data[4..to], end.map(|end| &data[4..end])), (built, ended), "{data}");
        }
    }

    #[test]
    fn test_the_clips_put_ahead_of_text_regions_count_against_the_operator_cap() {
        let region: PrescanRegion = Some(std::sync::Arc::new(vec![[0.0, 0.0, 10.0, 10.0]; 4]));
        let mut clips = ClipInjection::new(20);
        let per_region = PrescanClip::operators(region.as_ref().unwrap()).len();
        let mut total = 0;
        for _ in 0..100 {
            total += clips.operators(&region).len();
        }
        assert_eq!(total, (20 / per_region) * per_region);
        assert!(total <= 20);
        assert!(clips.operators(&None).is_empty());
    }

    #[test]
    fn test_finding_a_clips_path_stays_linear_on_one_long_line() {
        let line = |n: usize| "q 0 0 10 10 re W n Q ".repeat(n).into_bytes();
        let time = |data: &[u8]| {
            let mut best = std::time::Duration::MAX;
            for _ in 0..3 {
                let started = crate::test_clock::thread_cpu();
                parse_and_execute_text_only(data, |_| Ok(())).unwrap();
                best = best.min(crate::test_clock::thread_cpu().saturating_sub(started));
            }
            best
        };
        let (small, large) = (line(2000), line(32_000));
        let (ts, tl) = (time(&small), time(&large));
        // Sixteen times the clips: linear work takes about sixteen times as
        // long, quadratic 256. The bound lies halfway between as factors.
        assert!(tl < ts * 64, "{tl:?} for 32,000 clips against {ts:?} for 2,000");
    }

    #[test]
    fn test_scan_graphics_region_skips_comments() {
        let data = b"% this is a comment\nBT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. }));
    }

    #[test]
    fn test_scan_graphics_region_skips_strings() {
        let data = b"(some string) BT";
        let result = scan_graphics_region(data);
        // After skipping the string, should eventually find BT
        // (or NeedFullParse since string is an operand to an unknown op)
        assert!(matches!(result, ScanResult::FoundBT { .. } | ScanResult::NeedFullParse { .. }));
    }

    #[test]
    fn test_scan_graphics_region_skips_hex_strings() {
        let data = b"<4142> BT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. } | ScanResult::NeedFullParse { .. }));
    }

    #[test]
    fn test_scan_graphics_region_skips_arrays() {
        let data = b"[1 2 3] BT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. } | ScanResult::NeedFullParse { .. }));
    }

    #[test]
    fn test_scan_graphics_region_skips_dicts() {
        let data = b"<< /K 1 >> BT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. } | ScanResult::NeedFullParse { .. }));
    }

    #[test]
    fn test_scan_graphics_region_skips_names() {
        let data = b"/Name BT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. } | ScanResult::NeedFullParse { .. }));
    }

    #[test]
    fn test_scan_graphics_region_keyword_operands() {
        // "true", "false", "null" should be treated as operands, not operators
        let data = b"true false null BT";
        let result = scan_graphics_region(data);
        assert!(matches!(result, ScanResult::FoundBT { .. }));
    }

    // ── Raw skip functions tests ────────────────────────────────────

    #[test]
    fn test_skip_literal_string_raw_basic() {
        let data = b"(Hello) rest";
        let result = skip_literal_string_raw(data, 0);
        assert_eq!(result, Some(7));
    }

    #[test]
    fn test_skip_literal_string_raw_nested() {
        let data = b"(Hello (World)) rest";
        let result = skip_literal_string_raw(data, 0);
        assert_eq!(result, Some(15));
    }

    #[test]
    fn test_skip_literal_string_raw_escaped() {
        let data = b"(Hello\\)World) rest";
        let result = skip_literal_string_raw(data, 0);
        assert_eq!(result, Some(14));
    }

    #[test]
    fn test_skip_literal_string_raw_unterminated() {
        let data = b"(Hello";
        let result = skip_literal_string_raw(data, 0);
        assert_eq!(result, Some(data.len()), "an unterminated string runs to the end");
    }

    #[test]
    fn test_skip_hex_string_raw_basic() {
        let data = b"<4142> rest";
        let result = skip_hex_string_raw(data, 0);
        assert_eq!(result, Some(6));
    }

    #[test]
    fn test_skip_hex_string_raw_unterminated() {
        let data = b"<4142";
        let result = skip_hex_string_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_name_raw_basic() {
        let data = b"/FontName 12";
        let result = skip_name_raw(data, 0);
        assert_eq!(result, 9);
    }

    #[test]
    fn test_a_dictionary_inside_an_array_is_skipped_past_its_comments_and_strings() {
        let data = b"[<< /A % >> (\n /B (x>>) >> 1] 0 d";
        assert_eq!(skip_array_raw(data, 0), Some(data.len() - 4));
    }

    #[test]
    fn test_skip_array_raw_basic() {
        let data = b"[1 2 3] rest";
        let result = skip_array_raw(data, 0);
        assert_eq!(result, Some(7));
    }

    #[test]
    fn test_skip_array_raw_nested() {
        let data = b"[1 [2 3] 4]";
        let result = skip_array_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_array_raw_with_string() {
        let data = b"[(Hello) 1]";
        let result = skip_array_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_array_raw_with_dict() {
        let data = b"[<< /K 1 >>]";
        let result = skip_array_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_array_raw_with_hex_string() {
        let data = b"[<4142>] rest";
        let result = skip_array_raw(data, 0);
        assert_eq!(result, Some(8));
    }

    #[test]
    fn test_skip_array_raw_unterminated() {
        let data = b"[1 2 3";
        let result = skip_array_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_dict_raw_basic() {
        let data = b"<< /K 1 >>";
        let result = skip_dict_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_dict_raw_nested() {
        let data = b"<< /A << /B 1 >> >>";
        let result = skip_dict_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_dict_raw_with_string() {
        let data = b"<< /K (Hello) >>";
        let result = skip_dict_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_dict_raw_with_hex_string() {
        let data = b"<< /K <4142> >>";
        let result = skip_dict_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    #[test]
    fn test_skip_dict_raw_unterminated() {
        let data = b"<< /K 1";
        let result = skip_dict_raw(data, 0);
        assert_eq!(result, Some(data.len()));
    }

    // ── may_draw_a_path tests ────────────────────────────────────────

    #[test]
    fn test_a_stream_of_text_only_draws_no_path() {
        assert!(!may_draw_a_path(b"BT /F1 12 Tf 72 700 Td (A line) Tj ET"));
        assert!(!may_draw_a_path(b""));
        assert!(!may_draw_a_path(b"q 1 0 0 1 5 5 cm 0.5 g BT (x) Tj ET Q"));
    }

    #[test]
    fn test_each_path_operator_and_a_painted_object_may_draw_a_path() {
        for op in ["m", "l", "c", "v", "y", "re", "Do"] {
            let s = format!("BT (x) Tj ET 1 2 3 4 5 6 {op} S");
            assert!(may_draw_a_path(s.as_bytes()), "{op}");
        }
        assert!(may_draw_a_path(b"/Im1 Do"));
        assert!(may_draw_a_path(b"72 700 m 300 700 l S"));
    }

    #[test]
    fn test_operator_letters_inside_strings_names_and_comments_draw_no_path() {
        assert!(!may_draw_a_path(b"BT (a re l m) Tj ET"));
        assert!(!may_draw_a_path(b"BT (nested (re) and \\) l) Tj ET"));
        assert!(!may_draw_a_path(b"BT <7265206c> Tj ET"));
        assert!(!may_draw_a_path(b"/re gs /l /Do BDC EMC"));
        assert!(!may_draw_a_path(b"% 1 2 m 3 4 l\nBT (x) Tj ET"));
        assert!(!may_draw_a_path(b"<< /re 1 >> BDC EMC"));
    }

    #[test]
    fn test_an_inline_image_s_data_draws_no_path_and_the_stream_after_it_is_read() {
        assert!(!may_draw_a_path(b"BI /W 1 /H 1 ID \x00 re l\xff EI BT (x) Tj ET"));
        assert!(may_draw_a_path(b"BI /W 1 /H 1 ID \x00\x01 EI 1 1 m 2 2 l S"));
    }

    #[test]
    fn test_a_string_or_image_left_open_may_draw_a_path() {
        assert!(may_draw_a_path(b"BT (unclosed Tj ET"));
        assert!(may_draw_a_path(b"BT <7265 Tj ET"));
        assert!(may_draw_a_path(b"BI /W 1 ID \x00\x01"));
    }

    // ── is_skippable_graphics_op_bytes tests ────────────────────────

    #[test]
    fn test_is_skippable_path_construction() {
        assert!(is_skippable_graphics_op_bytes(b"m"));
        assert!(is_skippable_graphics_op_bytes(b"l"));
        assert!(is_skippable_graphics_op_bytes(b"c"));
        assert!(is_skippable_graphics_op_bytes(b"v"));
        assert!(is_skippable_graphics_op_bytes(b"y"));
        assert!(is_skippable_graphics_op_bytes(b"h"));
        assert!(is_skippable_graphics_op_bytes(b"re"));
    }

    #[test]
    fn test_is_skippable_path_painting() {
        assert!(is_skippable_graphics_op_bytes(b"S"));
        assert!(is_skippable_graphics_op_bytes(b"s"));
        assert!(is_skippable_graphics_op_bytes(b"f"));
        assert!(is_skippable_graphics_op_bytes(b"F"));
        assert!(is_skippable_graphics_op_bytes(b"f*"));
        assert!(is_skippable_graphics_op_bytes(b"B"));
        assert!(is_skippable_graphics_op_bytes(b"B*"));
        assert!(is_skippable_graphics_op_bytes(b"b"));
        assert!(is_skippable_graphics_op_bytes(b"b*"));
        assert!(is_skippable_graphics_op_bytes(b"n"));
    }

    #[test]
    fn test_is_skippable_clipping() {
        assert!(is_skippable_graphics_op_bytes(b"W"));
        assert!(is_skippable_graphics_op_bytes(b"W*"));
    }

    #[test]
    fn test_is_skippable_graphics_state() {
        assert!(is_skippable_graphics_op_bytes(b"w"));
        assert!(is_skippable_graphics_op_bytes(b"J"));
        assert!(is_skippable_graphics_op_bytes(b"j"));
        assert!(is_skippable_graphics_op_bytes(b"M"));
        assert!(is_skippable_graphics_op_bytes(b"d"));
        assert!(is_skippable_graphics_op_bytes(b"i"));
        assert!(is_skippable_graphics_op_bytes(b"ri"));
        assert!(is_skippable_graphics_op_bytes(b"sh"));
    }

    #[test]
    fn test_is_skippable_color() {
        assert!(is_skippable_graphics_op_bytes(b"rg"));
        assert!(is_skippable_graphics_op_bytes(b"RG"));
        assert!(is_skippable_graphics_op_bytes(b"g"));
        assert!(is_skippable_graphics_op_bytes(b"G"));
        assert!(is_skippable_graphics_op_bytes(b"k"));
        assert!(is_skippable_graphics_op_bytes(b"K"));
        assert!(is_skippable_graphics_op_bytes(b"cs"));
        assert!(is_skippable_graphics_op_bytes(b"CS"));
        assert!(is_skippable_graphics_op_bytes(b"sc"));
        assert!(is_skippable_graphics_op_bytes(b"SC"));
        assert!(is_skippable_graphics_op_bytes(b"scn"));
        assert!(is_skippable_graphics_op_bytes(b"SCN"));
    }

    #[test]
    fn test_is_not_skippable() {
        assert!(!is_skippable_graphics_op_bytes(b"BT"));
        assert!(!is_skippable_graphics_op_bytes(b"ET"));
        assert!(!is_skippable_graphics_op_bytes(b"Tj"));
        assert!(!is_skippable_graphics_op_bytes(b"TJ"));
        assert!(!is_skippable_graphics_op_bytes(b"Td"));
        assert!(!is_skippable_graphics_op_bytes(b"Tm"));
        assert!(!is_skippable_graphics_op_bytes(b"Tf"));
        assert!(!is_skippable_graphics_op_bytes(b"Do"));
        assert!(!is_skippable_graphics_op_bytes(b"cm"));
        assert!(!is_skippable_graphics_op_bytes(b"q"));
        assert!(!is_skippable_graphics_op_bytes(b"Q"));
        assert!(!is_skippable_graphics_op_bytes(b"gs"));
        assert!(!is_skippable_graphics_op_bytes(b"BI"));
    }

    // ── BYTE_CLASS table tests ──────────────────────────────────────

    #[test]
    fn test_byte_class_whitespace_and_digits() {
        assert_eq!(BYTE_CLASS[b' ' as usize], SCAN_SKIP);
        assert_eq!(BYTE_CLASS[b'\t' as usize], SCAN_SKIP);
        assert_eq!(BYTE_CLASS[b'\n' as usize], SCAN_SKIP);
        assert_eq!(BYTE_CLASS[b'\r' as usize], SCAN_SKIP);
        assert_eq!(BYTE_CLASS[0x0C], SCAN_SKIP);
        assert_eq!(BYTE_CLASS[0x00], SCAN_SKIP);
        for d in b'0'..=b'9' {
            assert_eq!(BYTE_CLASS[d as usize], SCAN_SKIP, "digit {} should be SKIP", d as char);
        }
        assert_eq!(BYTE_CLASS[b'.' as usize], SCAN_SKIP);
        assert_eq!(BYTE_CLASS[b'+' as usize], SCAN_SKIP);
        assert_eq!(BYTE_CLASS[b'-' as usize], SCAN_SKIP);
    }

    #[test]
    fn test_byte_class_alpha() {
        for c in b'A'..=b'Z' {
            assert_eq!(
                BYTE_CLASS[c as usize], SCAN_ALPHA,
                "uppercase {} should be ALPHA",
                c as char
            );
        }
        for c in b'a'..=b'z' {
            assert_eq!(
                BYTE_CLASS[c as usize], SCAN_ALPHA,
                "lowercase {} should be ALPHA",
                c as char
            );
        }
        assert_eq!(BYTE_CLASS[b'\'' as usize], SCAN_ALPHA);
        assert_eq!(BYTE_CLASS[b'"' as usize], SCAN_ALPHA);
        assert_eq!(BYTE_CLASS[b'*' as usize], SCAN_ALPHA);
    }

    #[test]
    fn test_byte_class_delimiters() {
        assert_eq!(BYTE_CLASS[b'(' as usize], SCAN_PAREN);
        assert_eq!(BYTE_CLASS[b'<' as usize], SCAN_ANGLE);
        assert_eq!(BYTE_CLASS[b'[' as usize], SCAN_BRACKET);
        assert_eq!(BYTE_CLASS[b'/' as usize], SCAN_SLASH);
        assert_eq!(BYTE_CLASS[b'%' as usize], SCAN_PERCENT);
    }

    // ── find_ei_operator tests ──────────────────────────────────────

    #[test]
    fn test_find_ei_operator_basic() {
        let data = b"binary data \nEI ";
        let result = find_ei_operator(data);
        assert!(result.is_ok());
    }

    #[test]
    fn test_find_ei_operator_at_end() {
        let data = b"data \nEI";
        let result = find_ei_operator(data);
        assert!(result.is_ok());
    }

    /// An operator with more operands than are kept of them would be checked, and read, with
    /// some of them only.
    #[test]
    fn test_a_strict_check_refuses_more_operands_than_are_kept() {
        let most = crate::parser::MAX_VALUES_OF_AN_OBJECT;
        let strict = |content: String| {
            validate_content_stream(content.as_bytes())
                .err()
                .map(|e| e.to_string())
        };
        let refusal =
            Some("Invalid PDF: content stream has an operator with more operands than are read");
        // The array is one value more.
        let shown = |numbers: usize| format!("[{}] TJ (next) Tj", "0 ".repeat(numbers));
        assert_eq!(strict(shown(most - 1)), None);
        assert_eq!(strict(shown(most)).as_deref(), refusal);
        assert_eq!(strict(shown(most + 1)).as_deref(), refusal);
        assert_eq!(strict(format!("BX {} xx EX", "0 ".repeat(most + 1))).as_deref(), refusal);
        // Each operator has its own.
        assert_eq!(strict(shown(most - 1).repeat(2)), None);
    }

    /// The strict check refuses an inline image with no `EI`, though reading
    /// takes the rest of the stream as its data.
    #[test]
    fn test_the_strict_check_refuses_an_inline_image_with_no_end_marker() {
        assert!(validate_content_stream(b"BI /W 2 /H 1 /BPC 8 /CS /G ID abcdef").is_err());
        assert!(validate_content_stream(b"BI /W 2 /H 1 /BPC 8 /CS /G ID ab EI").is_ok());
    }

    /// An inline image with no `EI` takes the rest of the stream as its data
    /// and leaves nothing behind to read again.
    #[test]
    fn test_an_inline_image_with_no_end_marker_takes_the_rest_of_the_stream() {
        let (rest, op) = parse_inline_image(b" /W 2 /H 1 /BPC 8 /CS /G ID abcdef BI").unwrap();
        assert!(rest.is_empty(), "{rest:?}");
        match op {
            Operator::InlineImage { data, .. } => {
                assert!(data.ends_with(b"abcdef BI"), "{data:?}")
            },
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn test_find_ei_operator_not_found() {
        let data = b"binary data without end marker";
        let result = find_ei_operator(data);
        assert!(result.is_err());
    }

    #[test]
    fn test_find_ei_operator_ei_without_whitespace_prefix() {
        // EI without preceding whitespace should not match
        let data = b"dataEI ";
        let result = find_ei_operator(data);
        assert!(result.is_err());
    }

    // ── Operator limit enforcement ──────────────────────────────────

    #[test]
    fn test_text_only_operator_limit() {
        let count = super::MAX_OPERATORS + 500;
        let mut stream: Vec<u8> = Vec::new();
        stream.extend_from_slice(b"BT\n");
        for _ in 0..count {
            stream.extend_from_slice(b"T*\n");
        }
        stream.extend_from_slice(b"ET\n");
        let ops = parse_content_stream_text_only(&stream).unwrap();
        assert!(ops.len() <= super::MAX_OPERATORS + 1); // +1 for possible BT
    }

    #[test]
    fn test_images_only_operator_limit() {
        let count = super::MAX_OPERATORS + 500;
        let stream: Vec<u8> = "q\n".repeat(count).into_bytes();
        let ops = parse_content_stream_images_only(&stream).unwrap();
        assert!(ops.len() <= super::MAX_OPERATORS);
    }

    // ── Consistency tests ───────────────────────────────────────────

    #[test]
    fn test_full_and_text_only_agree_on_text_operators() {
        let stream = b"BT /F1 12 Tf 72 700 Td (Test) Tj T* (Line2) Tj ET";
        let full = parse_content_stream(stream).unwrap();
        let text_only = parse_content_stream_text_only(stream).unwrap();
        // For a pure-text stream, full and text_only should be identical
        assert_eq!(full.len(), text_only.len());
        for (f, t) in full.iter().zip(text_only.iter()) {
            assert_eq!(f, t);
        }
    }

    #[test]
    fn test_full_parse_and_execute_agree() {
        let stream = b"BT /F1 12 Tf (Hello) Tj ET";
        let full = parse_content_stream(stream).unwrap();
        let mut exec_ops = Vec::new();
        parse_and_execute_text_only(stream, |op| {
            exec_ops.push(op);
            Ok(())
        })
        .unwrap();
        // Both should produce the same text operators
        assert_eq!(full.len(), exec_ops.len());
    }

    // ── Edge cases for operand parsing via nom ──────────────────────

    #[test]
    fn test_skip_operand_token_dict_with_strings() {
        assert_eq!(skip_operand_token(b"<< /Key (value) >> ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_nested_array() {
        assert_eq!(skip_operand_token(b"[1 [2 3] 4] ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_array_with_hex_string() {
        assert_eq!(skip_operand_token(b"[<4142> 1] ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_array_with_dict() {
        assert_eq!(skip_operand_token(b"[<< /K 1 >>] ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_dict_with_nested_dict() {
        assert_eq!(skip_operand_token(b"<< /A << /B 1 >> >> ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_dict_with_hex_string() {
        assert_eq!(skip_operand_token(b"<< /K <4142> >> ").unwrap().0, b" ");
    }

    #[test]
    fn test_skip_operand_token_errors() {
        // Characters that don't start a valid operand
        assert!(skip_operand_token(b"").is_err());
        assert!(skip_operand_token(b"@").is_err());
    }

    /// The byte-level number reader gives exactly what `str::parse::<f32>`
    /// gives, over operands of the shapes content streams carry and the
    /// malformed ones they sometimes do.
    #[test]
    fn test_number_bytes_agree_with_str_parse() {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut tokens: Vec<String> = Vec::new();
        for _ in 0..200_000 {
            let r = next();
            let int = r % 1_000_000;
            let frac_digits = (r >> 20) as usize % 11;
            let frac: String = (0..frac_digits)
                .map(|i| char::from(b'0' + ((r >> (24 + i * 3)) % 10) as u8))
                .collect();
            let sign = ["", "-", "+"][((r >> 60) % 3) as usize];
            let int_part = if (r >> 58) % 4 == 0 {
                String::new()
            } else {
                int.to_string()
            };
            let tok = match (int_part.is_empty(), frac_digits) {
                (true, 0) => format!("{sign}0"),
                (true, _) => format!("{sign}.{frac}"),
                (false, 0) if (r >> 62) % 2 == 0 => format!("{sign}{int_part}."),
                (false, 0) => format!("{sign}{int_part}"),
                (false, _) => format!("{sign}{int_part}.{frac}"),
            };
            tokens.push(tok);
        }
        for odd in [
            ".",
            "-",
            "+",
            "",
            "1.2.3",
            "--1",
            "1e5",
            "inf",
            "NaN",
            "0.0000000000000000001",
            "123456789012345678",
            "3.4028236e38",
            "16777217",
            "0.1",
            "-0",
            "007",
            "1x",
        ] {
            tokens.push(odd.to_string());
        }
        for tok in &tokens {
            let want = tok.parse::<f32>().ok();
            let got = parse_number_bytes(tok.as_bytes());
            assert_eq!(
                got.map(f32::to_bits),
                want.map(f32::to_bits),
                "{tok:?}: {got:?} vs {want:?}"
            );
        }
        // Whole operand lists, whitespace of every ASCII kind between them.
        let list = b" 1.5\t-2 \n.25\r\x0c+3. 4";
        assert_eq!(parse_floats::<5>(list), parse_floats_str::<5>(list));
        assert_eq!(parse_floats::<6>(list), None);
        let non_ascii = "1 2 \u{e9}".as_bytes();
        assert_eq!(parse_floats::<2>(non_ascii), parse_floats_str::<2>(non_ascii));
    }

    #[test]
    fn test_prescan_forward_ctm_preserves_marked_content() {
        // Regression test: when prescan forward CTM builds regions starting at BT,
        // preceding BDC/BMC operators must be preserved so tagged PDF structure
        // (BDC ... BT ... ET ... EMC) is not broken.
        let mut cs = Vec::new();

        // Outer graphics state with a CTM transform
        cs.extend_from_slice(b"q\n");
        cs.extend_from_slice(b"1.5 0 0 1.5 50 50 cm\n");

        // Filler to push beyond 256KB threshold
        for i in 0..13000u32 {
            let line = format!(
                "{}.0 {}.0 m {}.0 {}.0 l n\n",
                i % 500,
                (i * 7) % 500,
                (i * 3) % 500,
                (i * 11) % 500
            );
            cs.extend_from_slice(line.as_bytes());
        }
        assert!(cs.len() > 256 * 1024);

        // Tagged structure: BDC wrapping BT/ET, then EMC
        cs.extend_from_slice(b"/Span << /MCID 0 >> BDC\n");
        cs.extend_from_slice(b"BT\n");
        cs.extend_from_slice(b"/F1 12 Tf\n");
        cs.extend_from_slice(b"(Hello tagged) Tj\n");
        cs.extend_from_slice(b"ET\n");
        cs.extend_from_slice(b"EMC\n");

        cs.extend_from_slice(b"Q\n");

        let mut ops = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            ops.push(op);
            Ok(())
        })
        .unwrap();

        // Verify BeginMarkedContentDict is present in the output
        let has_bdc = ops
            .iter()
            .any(|op| matches!(op, Operator::BeginMarkedContentDict { tag, .. } if tag == "Span"));
        assert!(
            has_bdc,
            "BeginMarkedContentDict(/Span) must be preserved; got ops: {:?}",
            ops.iter()
                .map(|op| format!("{:?}", std::mem::discriminant(op)))
                .collect::<Vec<_>>()
        );

        // Verify EndMarkedContent (EMC) is also present
        let has_emc = ops
            .iter()
            .any(|op| matches!(op, Operator::EndMarkedContent));
        assert!(has_emc, "EndMarkedContent (EMC) must be preserved in tagged PDF output");
    }

    /// A text block in its own `q … cm … Q`, followed by a marked-content
    /// sequence and a second such block, all under one outer scale far back
    /// in the stream: both blocks are shown at the outer scale times their
    /// own, because the `Q` that closes the first block is not swept into the
    /// region with the marked content after it.
    #[test]
    fn test_prescan_marked_content_after_a_block_keeps_the_outer_ctm() {
        let block = |s: &str| format!("q 10 0 0 10 0 0 cm BT /F1 8 Tf ({s}) Tj ET Q\n");
        let mut cs = b"q 0.1 0 0 0.1 0 0 cm\n".to_vec();
        cs.resize(cs.len() + 300 * 1024, b' ');
        cs.extend_from_slice(block("Before").as_bytes());
        cs.extend_from_slice(b"/Figure BMC EMC\n");
        cs.extend_from_slice(block("After").as_bytes());
        cs.extend_from_slice(b"Q\n");

        // Diagonal scale only: every `cm` here is a pure scale.
        let mut stack = vec![1.0f32];
        let mut shown = Vec::new();
        parse_and_execute_text_only(&cs, |op| {
            match op {
                Operator::SaveState => stack.push(*stack.last().unwrap()),
                Operator::RestoreState => {
                    stack.pop();
                },
                Operator::Cm { a, .. } => *stack.last_mut().unwrap() *= a,
                Operator::Tj { text } => shown
                    .push((String::from_utf8_lossy(&text).into_owned(), *stack.last().unwrap())),
                _ => {},
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(shown.len(), 2, "{shown:?}");
        for (text, scale) in &shown {
            assert!((scale - 1.0).abs() < 1e-4, "{text} shown at scale {scale}: {shown:?}");
        }
    }

    #[test]
    fn test_the_operator_cap_answer_is_kept_only_for_the_same_bytes() {
        let cap = super::MAX_OPERATORS;
        // One operator past the cap, and a stream of the same length whose
        // operators are operands inside an array: the first is cut, the
        // second is not, asked in turn and again.
        let over = b"n\n".repeat(cap + 1);
        let mut inside = b"[".to_vec();
        inside.extend_from_slice(&b"n ".repeat(cap));
        inside.truncate(over.len() - 2);
        inside.extend_from_slice(b"]n");
        assert_eq!(inside.len(), over.len());
        for _ in 0..2 {
            assert_eq!(operator_cap_cut(&over), Some(2 * cap - 1));
            assert_eq!(operator_cap_cut(&inside), None);
        }
    }

    #[test]
    fn test_the_operator_cap_is_scanned_once_for_the_same_bytes() {
        let cap = super::MAX_OPERATORS;
        let stream = b"n\n".repeat(cap + 1);
        let before = super::CAP_SCANS.with(|n| n.get());
        for _ in 0..3 {
            assert_eq!(operator_cap_cut(&stream), Some(2 * cap - 1));
        }
        assert_eq!(
            super::CAP_SCANS.with(|n| n.get()) - before,
            1,
            "asked three times, scanned once"
        );
    }

    /// The text parser stops at the operator the renderer stops at: text
    /// drawn past the cap is not returned, text before it is.
    #[test]
    fn test_text_parse_stops_at_the_renderers_operator_cap() {
        let cap = super::MAX_OPERATORS;
        let shown = |cs: &[u8]| {
            let mut shown = Vec::new();
            parse_and_execute_text_only(cs, |op| {
                if let Operator::Tj { text } = op {
                    shown.push(text);
                }
                Ok(())
            })
            .unwrap();
            shown
        };
        let filler = b"0 0 m\n".repeat(cap);
        let text = b"BT /F1 12 Tf (x) Tj ET\n";
        assert!(shown(&[&filler[..], text].concat()).is_empty(), "text past the cap");
        assert_eq!(shown(&[text, &filler[..]].concat()).len(), 1, "text before the cap");
    }

    /// The cut lands just past the cap-th operator, and a keyword inside an
    /// array or dictionary, or a string's contents, is no operator.
    #[test]
    fn test_operator_cap_cut_counts_operators_as_the_parser_does() {
        let cap = super::MAX_OPERATORS;
        let mut cs = b"n\n".repeat(cap);
        assert_eq!(operator_cap_cut(&cs), None, "exactly the cap is not truncated");
        cs.extend_from_slice(b"n\n");
        assert_eq!(operator_cap_cut(&cs), Some(2 * cap - 1));

        let mut operands = b"[".to_vec();
        operands.extend_from_slice(&b"true ".repeat(cap));
        operands.extend_from_slice(b"] << /K null >> (n n n) <6E> 0 TJ\n");
        assert_eq!(operator_cap_cut(&operands), None, "one operator, many operand keywords");
    }

    /// A `q` opened inside the marked-content lead-in is closed by the `Q`
    /// before the `EMC`: that restore is the region's own, so the region
    /// still reaches the `EMC` and the marked-content scope closes.
    #[test]
    fn test_prescan_region_keeps_an_emc_whose_q_it_saved() {
        let mut cs = b"q 0.5 0 0 0.5 0 0 cm\n".to_vec();
        cs.resize(cs.len() + 300 * 1024, b' ');
        cs.extend_from_slice(b"/P << /MCID 0 >> BDC q 2 0 0 2 0 0 cm\n");
        cs.extend_from_slice(b"BT /F1 8 Tf (Tagged) Tj ET Q EMC\nQ\n");
        let mut opened = 0;
        let mut closed = 0;
        parse_and_execute_text_only(&cs, |op| {
            match op {
                Operator::BeginMarkedContentDict { .. } => opened += 1,
                Operator::EndMarkedContent => closed += 1,
                _ => {},
            }
            Ok(())
        })
        .unwrap();
        assert_eq!((opened, closed), (1, 1));
    }

    /// Many `BT`s that share one distant `ET` cost one pass, not one pass
    /// each: the restore check reads only the windows around each region.
    #[test]
    fn test_prescan_restore_check_does_not_rescan_a_shared_text_object() {
        let mut cs = b"q 0.5 0 0 0.5 0 0 cm\n".to_vec();
        cs.resize(cs.len() + 300 * 1024, b' ');
        for _ in 0..20_000 {
            cs.extend_from_slice(b"BT ");
        }
        cs.resize(cs.len() + 2 * 1024 * 1024, b' ');
        cs.extend_from_slice(b"ET Q EMC\n");
        let start = crate::test_clock::thread_cpu();
        parse_and_execute_text_only(&cs, |_| Ok(())).unwrap();
        assert!(
            crate::test_clock::thread_cpu().saturating_sub(start)
                < std::time::Duration::from_secs(20),
            "{:?}",
            crate::test_clock::thread_cpu().saturating_sub(start)
        );
    }

    /// §8.9.7 states no precedence between an abbreviated key and its
    /// spelled-out twin, so a dictionary carrying both is malformed. What it
    /// must not be is inconsistent with itself: a literally repeated key
    /// resolves last-wins in file order, and the same entry spelled two ways
    /// now does the same.
    #[test]
    fn two_spellings_resolve_like_a_repeated_key() {
        let repeated = b"BI /W 2 /W 7 /H 2 /BPC 8 /CS /G ID \x00\x00\x00\x00 EI";
        let two_spellings = b"BI /W 2 /Width 7 /H 2 /BPC 8 /CS /G ID \x00\x00\x00\x00 EI";

        // Read through the expansion every consumer goes through, rather than
        // the raw map: the surviving entry keeps whichever spelling the file
        // used, and what matters is the value the decoder ends up with.
        let width_of = |src: &[u8]| -> Option<i64> {
            let ops = parse_content_stream(src).expect("stream parses");
            ops.iter().find_map(|op| match op {
                Operator::InlineImage { dict, .. } => {
                    crate::extractors::images::expand_inline_image_dict((**dict).clone())
                        .get("Width")
                        .and_then(|o| o.as_integer())
                },
                _ => None,
            })
        };

        let repeated_width = width_of(repeated);
        assert_eq!(
            repeated_width,
            Some(7),
            "a literally repeated key already resolves last-wins in file order"
        );
        // An entry spelled two ways is not a repeat: the abbreviation wins,
        // as it does in MuPDF, pdfium and pdf.js; see
        // `test_the_abbreviation_wins_either_way_as_the_reference_readers_do`.
        assert_eq!(
            width_of(two_spellings),
            Some(2),
            "the same entry spelled two ways takes the abbreviation"
        );
    }

    /// An entry written both ways takes the abbreviation, in either order, as
    /// MuPDF, pdfium and pdf.js do. pdf.js's `InlineAbbreviations.pdf`
    /// writes `/W 20 … /Width 10`, `/F [/AHx] … /Filter [/A85]`,
    /// `/D [0 1 …] … /Decode [1 0 …]`, `/I false … /Interpolate true` and
    /// `/DP [… Predictor …] … /DecodeParms [null null]`, and every reader draws
    /// all eight images the same — the abbreviated value throughout. Taking
    /// the later spelling drew stripes, a solid field, inverted colours, a
    /// blurred image and noise. A null abbreviation is an absent entry
    /// (§7.3.9) and does not shadow the spelled-out key.
    #[test]
    fn test_the_abbreviation_wins_either_way_as_the_reference_readers_do() {
        let width_of = |stream: &[u8]| {
            let ops = parse_content_stream(stream).expect("stream parses");
            ops.iter().find_map(|op| match op {
                Operator::InlineImage { dict, .. } => {
                    crate::extractors::images::expand_inline_image_dict((**dict).clone())
                        .get("Width")
                        .and_then(|o| o.as_integer())
                },
                _ => None,
            })
        };
        assert_eq!(
            width_of(b"BI /W 2 /Width 7 /H 2 /BPC 8 /CS /G ID \x00\x00\x00\x00 EI"),
            Some(2),
            "abbreviation first: the abbreviation"
        );
        assert_eq!(
            width_of(b"BI /Width 7 /W 2 /H 2 /BPC 8 /CS /G ID \x00\x00\x00\x00 EI"),
            Some(2),
            "abbreviation last: still the abbreviation"
        );
        assert_eq!(
            width_of(b"BI /W null /Width 2 /H 2 /BPC 8 /CS /G ID \x00\x00\x00\x00 EI"),
            Some(2),
            "a null abbreviation does not shadow the spelled-out entry"
        );
    }

    /// And the other order, so the assertion above cannot pass by a fixed
    /// abbreviation-wins rule that happens to agree in one direction.
    #[test]
    fn test_later_spelling_wins_whichever_it_is() {
        let abbrev_last = b"BI /Width 7 /W 2 /H 2 /BPC 8 /CS /G ID \x00\x00\x00\x00 EI";
        let ops = parse_content_stream(abbrev_last).expect("stream parses");
        let width = ops.iter().find_map(|op| match op {
            Operator::InlineImage { dict, .. } => {
                crate::extractors::images::expand_inline_image_dict((**dict).clone())
                    .get("Width")
                    .and_then(|o| o.as_integer())
            },
            _ => None,
        });
        assert_eq!(
            width,
            Some(2),
            "with the abbreviation written last it wins — because it is last, \
             not because it is the abbreviation"
        );
    }

    /// A run of bytes that are no operand and no operator does not end the
    /// stream: every scanner skips it and reads the operators after it. The
    /// specification defines no count of bad bytes after which the rest of a
    /// stream is discarded (ISO 32000-1:2008 §8.2: a reader meeting an
    /// unrecognized operator reports an error for that operator, not for the
    /// stream), and readers resume at the next operator.
    fn stream_with_a_junk_run() -> Vec<u8> {
        let mut data = b"q 1 0 0 1 0 0 cm /ImA Do Q BT (before) Tj ET 10 20 m 30 40 l S\n".to_vec();
        data.extend(std::iter::repeat_n(0x01u8, 5000));
        data.extend_from_slice(
            b"\nq 1 0 0 1 0 0 cm /ImB Do Q BT (after) Tj ET 50 60 m 70 80 l S\n",
        );
        data
    }

    #[test]
    fn test_operators_after_a_long_junk_run_are_read_by_every_scanner() {
        let data = stream_with_a_junk_run();
        let shows_after = |ops: &[Operator]| {
            ops.iter()
                .any(|o| matches!(o, Operator::Tj { text } if text.as_slice() == b"after"))
        };
        let strokes =
            |ops: &[Operator]| ops.iter().filter(|o| matches!(o, Operator::Stroke)).count();
        let does = |ops: &[Operator]| {
            ops.iter()
                .filter(|o| matches!(o, Operator::Do { .. }))
                .count()
        };

        let all = parse_content_stream(&data).unwrap();
        assert!(shows_after(&all) && strokes(&all) == 2 && does(&all) == 2, "full scanner");
        let text = parse_content_stream_text_only(&data).unwrap();
        assert!(shows_after(&text), "text scanner");
        let paths = parse_content_stream_paths_only(&data).unwrap();
        assert_eq!(strokes(&paths), 2, "path scanner");
        let images = parse_content_stream_images_only(&data).unwrap();
        assert_eq!(does(&images), 2, "image scanner");
        let mut reader = PathOpReader::new(&data);
        let mut read = Vec::new();
        while let Some(token) = reader.next_token() {
            if let PathToken::Op(op) = token {
                read.push(op);
            }
        }
        assert_eq!(strokes(&read), 2, "streaming path reader");
    }

    /// Skipping a run of unreadable bytes costs time in proportion to its
    /// length: a stream of megabytes of junk is read through, not rescanned
    /// from each byte on.
    #[test]
    fn test_a_megabytes_long_junk_run_is_skipped_in_linear_time() {
        for junk in [0x01u8, 0xFF, b'(', b'<', b'[', b'}'] {
            let mut data = b"q 10 20 m 30 40 l S Q\n".to_vec();
            data.extend(std::iter::repeat_n(junk, 4 << 20));
            data.extend_from_slice(b"\nBT (after) Tj ET 50 60 m 70 80 l S\n");
            let start = crate::test_clock::thread_cpu();
            let _ = parse_content_stream(&data).unwrap();
            let _ = parse_content_stream_text_only(&data).unwrap();
            let _ = parse_content_stream_paths_only(&data).unwrap();
            let _ = parse_content_stream_images_only(&data).unwrap();
            let mut reader = PathOpReader::new(&data);
            while reader.next_token().is_some() {}
            assert!(
                crate::test_clock::thread_cpu().saturating_sub(start)
                    < std::time::Duration::from_secs(20),
                "junk byte {junk:#x}: {:?}",
                crate::test_clock::thread_cpu().saturating_sub(start)
            );
        }
    }

    /// Skipping a run of unreadable bytes at once reads the same operators as
    /// skipping them one at a time. The reference reads in one pass: where
    /// an operand cannot be read after others were, it resumes there, one
    /// byte on — not one byte after the operands' start, which would read
    /// them again and find operators inside them (a `/K` in a dictionary).
    #[test]
    fn test_skipping_a_junk_run_at_once_reads_what_skipping_it_by_byte_reads() {
        fn by_byte(data: &[u8]) -> Vec<Operator> {
            let mut operators = Vec::new();
            let mut input = data;
            while !input.is_empty() {
                input = skip_ws_and_comments(input);
                if input.is_empty() {
                    break;
                }
                match parse_operator_with_operands(input) {
                    Ok((rest, op)) => {
                        operators.push(op);
                        input = rest;
                    },
                    Err(e) => {
                        if operands_ran_to_end(&e) || input.len() <= 1 {
                            break;
                        }
                        input = match &e {
                            nom::Err::Error(err)
                                if err.code == OPERANDS_WITHOUT_OPERATOR
                                    && err.input.len() < input.len()
                                    && !err.input.is_empty() =>
                            {
                                &err.input[1..]
                            },
                            _ => &input[1..],
                        };
                    },
                }
            }
            operators
        }
        let pieces: [&[u8]; 18] = [
            b"q ",
            b" Q ",
            b"1 0 0 1 5 6 cm ",
            b"BT (a) Tj ET ",
            b"/F1 12 Tf ",
            b"<41> ",
            b"<< /K 1 >> ",
            b"[1 2] ",
            b"A",
            b"1",
            b">",
            b")",
            b"]",
            b"{",
            b"}",
            b"\x01",
            b"\xFF",
            b"\n",
        ];
        // A run of openers past the nesting limit, then operators.
        let mut deep = b"q ".to_vec();
        deep.extend(std::iter::repeat_n(b'[', 400));
        deep.extend_from_slice(b" ] Q BT (a) Tj ET 1 0 0 1 5 6 cm");
        assert_eq!(
            format!("{:?}", parse_content_stream(&deep).unwrap()),
            format!("{:?}", by_byte(&deep))
        );
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..400 {
            let mut data = Vec::new();
            for _ in 0..40 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let piece = pieces[(seed >> 33) as usize % pieces.len()];
                for _ in 0..1 + (seed >> 60) as usize % 4 {
                    data.extend_from_slice(piece);
                }
            }
            assert_eq!(
                format!("{:?}", parse_content_stream(&data).unwrap()),
                format!("{:?}", by_byte(&data)),
                "stream {:?}",
                String::from_utf8_lossy(&data)
            );
        }
    }

    /// Openers that nest past the object nesting limit, separated by white
    /// space or by operands, are read through once: the descent resumes where
    /// the limit was exceeded, not one byte after where it began.
    #[test]
    fn test_nested_openers_past_the_nesting_limit_are_read_in_linear_time() {
        let shapes: [&[u8]; 7] = [
            b"[ ", b"1 [ ", b"/A [ ", b"[(a) ", b"[<41> ", b"<< /A ", b"<</A [ ",
        ];
        for shape in shapes {
            let mut data = b"q Q\n".to_vec();
            for _ in 0..50_000 {
                data.extend_from_slice(shape);
            }
            data.extend_from_slice(b"\nBT (after) Tj ET\n");
            let start = crate::test_clock::thread_cpu();
            let _ = parse_content_stream(&data).unwrap();
            let _ = parse_content_stream_text_only(&data).unwrap();
            let _ = parse_content_stream_paths_only(&data).unwrap();
            let _ = parse_content_stream_images_only(&data).unwrap();
            assert!(
                crate::test_clock::thread_cpu().saturating_sub(start)
                    < std::time::Duration::from_secs(20),
                "{:?}: {:?}",
                String::from_utf8_lossy(shape),
                crate::test_clock::thread_cpu().saturating_sub(start)
            );
        }
    }
}

#[cfg(test)]
#[path = "_tests/parser__region_start_tests.rs"]
mod region_start_tests;

#[cfg(test)]
#[path = "_tests/parser__operand_binding_tests.rs"]
mod operand_binding_tests;

#[cfg(test)]
#[path = "_tests/parser__literal_string_agreement_tests.rs"]
mod literal_string_agreement_tests;

#[cfg(test)]
#[path = "_tests/parser__wanted_operator_tests.rs"]
mod wanted_operator_tests;
