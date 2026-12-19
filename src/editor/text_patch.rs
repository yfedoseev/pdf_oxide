//! In-place text replacement inside a page content stream.
//!
//! A text edit changes the strings the text-showing operators paint (ISO
//! 32000-1:2008 §9.4.3: `Tj`, `TJ`, `'`, `"`) and nothing else. Every other
//! operator of the stream (paths, images, form XObjects, clipping, marked
//! content, the text state and the text matrix) is kept as parsed, and the
//! replacement is written in the font the run already uses, through that
//! font's own encoding (§9.6.6, §9.7.5, §9.10.2).
//!
//! The replacement is refused, with an error that says why, when
//!
//! * the matched glyphs sit in a font this module cannot encode through
//!   (a vertical or non-identity composite font, a Type 3 font, a font the
//!   page does not declare);
//! * a character of the new text has no code in the font's existing
//!   encoding (a simple font's 256 codes; for a subset or embedded simple
//!   font, the codes the page shows and those its program has a glyph for;
//!   for a composite font, the codes the page already shows);
//! * the matched text is split across show operators, cuts a glyph that
//!   stands for several characters (a ligature), or covers a code the font
//!   maps to no text, so there is no run of codes to replace faithfully.
//!
//! The text after an edit in the same `Tj`/`TJ` moves with it (the glyph
//! advances of §9.4.4 decide where it lands); other lines are not re-flowed.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::content::operators::TextElement;
use crate::content::parser::parse_content_stream;
use crate::content::Operator;
use crate::error::{Error, Result};
use crate::fonts::font_dict::Encoding;
use crate::fonts::FontInfo;
use crate::redaction::serialize::serialize_operator;

/// Where the text that follows an edit in the same show operator goes when
/// the replacement's advance differs from the text it replaces (ISO 32000-1
/// §9.4.4: each glyph is placed by the advances of the glyphs before it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextEditLayout {
    /// The following glyphs move by the difference of the advances, as the
    /// glyph positioning of §9.4.4 places them after the new glyphs.
    #[default]
    Flow,
    /// The following glyphs keep their positions: a `TJ` displacement equal to
    /// the difference of the advances (glyph widths, `Tc`, and `Tw` on a
    /// single-byte space) is written after each replacement. A longer
    /// replacement then runs into the text after it, a shorter one leaves a gap.
    /// A `Tj`, `'` or `"` that needs one is written as the equivalent `TJ`
    /// (with `T*`, and for `"` the `Tw` and `Tc` it sets, before it).
    KeepFollowingText,
}

/// The text state a show operator is drawn in, as far as an advance depends
/// on it (§9.3: `Tc`, `Tw`, `Tfs`).
#[derive(Debug, Clone, Copy, Default)]
struct AdvanceState {
    char_space: f32,
    word_space: f32,
    font_size: f32,
}

/// The result of a successful in-place replacement.
#[derive(Debug)]
pub(crate) struct PatchOutcome {
    /// The rewritten content stream.
    pub bytes: Vec<u8>,
    /// How many occurrences of the searched text were replaced.
    pub replacements: usize,
    /// How many glyphs and displacements were visited while writing the
    /// edited operators back: linear in their size, whatever the number of
    /// matches.
    pub work: usize,
}

/// How a font's show strings split into codes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CodeWidth {
    /// One byte per code (a simple font, §9.6).
    One,
    /// Two bytes per code, the code being the CID (Identity-H, §9.7.5.2).
    Two,
}

/// One code of a show string. Its text is `unit_text[text_start..][..text_len]`;
/// a length of zero is a code the font maps to no text.
#[derive(Clone, Copy, Debug)]
struct Glyph {
    code: u32,
    bytes: u8,
    text_start: usize,
    text_len: usize,
}

/// One element of a show unit: a glyph, or a `TJ` displacement that sits
/// between glyphs.
#[derive(Clone, Copy, Debug)]
enum Item {
    Glyph(Glyph),
    Offset(f32),
}

/// A code and its width in bytes.
type Code = (u32, u8);

fn code_width(font: &FontInfo) -> Result<CodeWidth> {
    if font.subtype == "Type0" {
        if matches!(font.encoding, Encoding::Identity) && font.wmode == 0 {
            return Ok(CodeWidth::Two);
        }
        return Err(Error::Unsupported(format!(
            "text in the composite font {} uses a code map other than Identity-H, so its \
             codes cannot be rebuilt in place",
            font.base_font
        )));
    }
    if font.subtype == "Type3" {
        return Err(Error::Unsupported(format!(
            "text in the Type 3 font {} cannot be edited in place: its glyphs are content \
             streams, not encoded characters",
            font.base_font
        )));
    }
    Ok(CodeWidth::One)
}

/// Decode one show string into `items`, appending its text to `text`.
/// Returns `false` when the string is malformed (an odd length for a
/// two-byte font): its whole codes are decoded, the last byte is not.
fn decode_string(
    font: &FontInfo,
    width: CodeWidth,
    bytes: &[u8],
    items: &mut Vec<Item>,
    text: &mut String,
) -> bool {
    let mut push = |code: u32, n: u8| {
        let start = text.len();
        if let Some(t) = font.char_to_unicode(code) {
            text.push_str(&t);
        }
        items.push(Item::Glyph(Glyph {
            code,
            bytes: n,
            text_start: start,
            text_len: text.len() - start,
        }));
    };
    match width {
        CodeWidth::One => {
            for &b in bytes {
                push(u32::from(b), 1);
            }
            true
        },
        CodeWidth::Two => {
            for pair in bytes.as_chunks::<2>().0.iter() {
                push(u32::from(u16::from_be_bytes([pair[0], pair[1]])), 2);
            }
            bytes.len().is_multiple_of(2)
        },
    }
}

/// Whether a font name carries the six-capital-letter subset tag of §9.6.4.
fn is_subset_tagged(base_font: &str) -> bool {
    let b = base_font.as_bytes();
    b.len() > 7 && b[6] == b'+' && b[..6].iter().all(u8::is_ascii_uppercase)
}

/// The characters a font can show, by the code that shows them.
///
/// A simple font that is neither subset nor embedded offers each of its 256
/// codes that maps to one character and whose width is declared (a zero
/// width marks a glyph a producer left out). A simple font with an embedded
/// program offers the codes the page shows and each code the program has a
/// glyph for (§9.6.6: a subset keeps the `/Widths` of the glyphs it dropped,
/// so only the program says which remain). Any other font (a composite font,
/// a subset or embedded font whose program cannot be read) offers only the
/// codes the page already shows with it, so a code that was never shown and
/// may have no glyph is not used.
fn encodable(font: &FontInfo, width: CodeWidth, seen: &BTreeSet<u16>) -> BTreeMap<char, Code> {
    let mut map: BTreeMap<char, Code> = BTreeMap::new();
    let mut offer = |code: u32, n: u8| {
        let Some(text) = font.char_to_unicode(code) else {
            return;
        };
        let mut chars = text.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            return;
        };
        if c == '\u{FFFD}' {
            return;
        }
        map.entry(c).or_insert((code, n));
    };
    let from_page_only = width == CodeWidth::Two
        || is_subset_tagged(&font.base_font)
        || font.embedded_font_data.is_some();
    if from_page_only {
        let n = if width == CodeWidth::Two { 2 } else { 1 };
        // The program, where it can be read, says which codes have a glyph:
        // a code the page shows without one draws a blank, and is not one
        // to write either.
        let present = trusted_glyph_codes(
            (width == CodeWidth::One)
                .then(|| font.embedded_glyph_codes())
                .flatten(),
            seen,
        );
        for &code in seen {
            let drawn = present
                .as_ref()
                .is_none_or(|p| p.get(usize::from(code)).copied().unwrap_or(false));
            if drawn {
                offer(u32::from(code), n);
            }
        }
        if let Some(present) = &present {
            for code in 0..=255u32 {
                if present[code as usize] {
                    offer(code, 1);
                }
            }
        }
    } else {
        let declared = font.has_explicit_widths();
        for code in 0..=255u32 {
            if declared && font.get_glyph_width(code as u16) <= 0.0 {
                continue;
            }
            offer(code, 1);
        }
    }
    map
}

/// The codes an embedded program has glyphs for, as `present` reads them,
/// unless that reading cannot be right: a page draws the codes it shows, so a
/// reading that finds none of `seen` among the program's glyphs is a program
/// read wrongly (a symbolic font whose glyphs are reached by another route),
/// and the codes the page shows are trusted instead.
fn trusted_glyph_codes(
    present: Option<Box<[bool; 256]>>,
    seen: &BTreeSet<u16>,
) -> Option<Box<[bool; 256]>> {
    present.filter(|p| {
        seen.is_empty()
            || seen
                .iter()
                .any(|&c| p.get(usize::from(c)).copied().unwrap_or(false))
    })
}

/// Longest common prefix and suffix (in chars) of `a` and `b`, the suffix
/// not overlapping the prefix.
fn common_affixes(a: &str, b: &str) -> (usize, usize) {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let max = a.len().min(b.len());
    let mut prefix = 0;
    while prefix < max && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < max - prefix && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix] {
        suffix += 1;
    }
    (prefix, suffix)
}

/// The text-showing operator's strings, in order.
fn strings_of(op: &Operator) -> Vec<&[u8]> {
    match op {
        Operator::Tj { text } | Operator::Quote { text } | Operator::DoubleQuote { text, .. } => {
            vec![text.as_slice()]
        },
        Operator::TJ { array } => array
            .iter()
            .filter_map(|e| match e {
                TextElement::String(s) => Some(s.as_slice()),
                TextElement::Offset(_) => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Replace the text `find` with `replace` in the page content `content`.
///
/// `fonts` maps the page's font resource names to their parsed fonts.
/// Returns the rewritten stream and the number of occurrences replaced.
///
/// # Errors
/// [`Error::InvalidOperation`] when `find` is empty, is not shown by a single
/// text-showing operator, is split across several, or covers a code the font
/// maps to no text; [`Error::Encode`] when a character of `replace` is not in
/// the font's existing encoding; [`Error::Unsupported`] when the font cannot
/// be encoded through.
pub(crate) fn replace_text_in_stream(
    content: &[u8],
    fonts: &HashMap<String, Arc<FontInfo>>,
    find: &str,
    replace: &str,
) -> Result<PatchOutcome> {
    replace_text_in_stream_with(content, fonts, find, replace, TextEditLayout::Flow)
}

/// [`replace_text_in_stream`], the text after each edit placed as `layout` says.
pub(crate) fn replace_text_in_stream_with(
    content: &[u8],
    fonts: &HashMap<String, Arc<FontInfo>>,
    find: &str,
    replace: &str,
    layout: TextEditLayout,
) -> Result<PatchOutcome> {
    if find.is_empty() {
        return Err(Error::InvalidOperation("the text to replace is empty".to_string()));
    }
    let ops = parse_content_stream(content)?;

    // Pass 1: the font in force at each show operator, and the codes each
    // font shows on the page.
    // The text state is part of the graphics state (§9.3.1), saved and restored
    // with it.
    let mut font_stack: Vec<(Option<String>, AdvanceState)> = Vec::new();
    let mut current: Option<String> = None;
    let mut state = AdvanceState::default();
    let mut unit_font: Vec<Option<String>> = vec![None; ops.len()];
    let mut unit_state: Vec<AdvanceState> = vec![AdvanceState::default(); ops.len()];
    let mut seen: HashMap<String, BTreeSet<u16>> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        match op {
            Operator::SaveState => {
                if font_stack.len() < crate::content::graphics_state::MAX_SAVE_DEPTH {
                    font_stack.push((current.clone(), state));
                }
            },
            Operator::RestoreState => {
                if let Some((f, st)) = font_stack.pop() {
                    current = f;
                    state = st;
                }
            },
            Operator::Tf { font, size } => {
                current = Some(font.clone());
                state.font_size = *size;
            },
            Operator::Tc { char_space } => state.char_space = *char_space,
            Operator::Tw { word_space } => state.word_space = *word_space,
            Operator::Tj { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. }
            | Operator::TJ { .. } => {
                if let Operator::DoubleQuote {
                    word_space,
                    char_space,
                    ..
                } = op
                {
                    state.word_space = *word_space;
                    state.char_space = *char_space;
                }
                unit_font[i] = current.clone();
                unit_state[i] = state;
                note_codes(fonts, current.as_deref(), &strings_of(op), &mut seen);
            },
            _ => {},
        }
    }

    // Pass 2: find the matches, per show operator.
    let mut replacements = 0usize;
    let mut work = 0usize;
    let mut text_object = String::new();
    let mut concatenated_matches = 0usize;
    let mut unit_matches = 0usize;
    let mut new_ops: Vec<(usize, Vec<Operator>)> = Vec::new();
    let mut encode_maps: HashMap<String, BTreeMap<char, Code>> = HashMap::new();
    let mut new_codes: HashMap<String, Vec<Code>> = HashMap::new();
    let (prefix_chars, suffix_chars) = common_affixes(find, replace);
    let find_chars = find.chars().count();
    let old_mid: String = find
        .chars()
        .skip(prefix_chars)
        .take(find_chars - prefix_chars - suffix_chars)
        .collect();
    let new_mid: String = replace
        .chars()
        .skip(prefix_chars)
        .take(replace.chars().count() - prefix_chars - suffix_chars)
        .collect();
    let mid_offset = find
        .char_indices()
        .nth(prefix_chars)
        .map_or(find.len(), |(b, _)| b);

    for (i, op) in ops.iter().enumerate() {
        match op {
            Operator::BeginText => text_object.clear(),
            Operator::EndText => {
                concatenated_matches += text_object.matches(find).count();
                text_object.clear();
            },
            Operator::Tj { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. }
            | Operator::TJ { .. } => {
                let Some(name) = unit_font[i].as_deref() else {
                    continue;
                };
                let Some(font) = fonts.get(name) else {
                    continue;
                };
                let strings = strings_of(op);
                let width = match code_width(font) {
                    Ok(w) => w,
                    Err(e) => {
                        // A font that cannot be encoded through is an error
                        // only when it shows the text being replaced. Its
                        // codes are split as its code map's codespace has
                        // them (ISO 32000-1 §9.7.6.2), not byte by byte: a
                        // two-byte code means nothing one byte at a time.
                        let shown: String = strings
                            .iter()
                            .flat_map(|s| {
                                crate::fonts::unicode_decode::TextCharIter::new(s, Some(font))
                            })
                            .map(|(code, _)| font.char_to_unicode(code).unwrap_or_default())
                            .collect();
                        if shown.contains(find) {
                            return Err(e);
                        }
                        // Its text is the text object's all the same, so a
                        // match split across its strings is found below.
                        text_object.push_str(&shown);
                        continue;
                    },
                };
                let mut items: Vec<Item> = Vec::new();
                let mut unit_text = String::new();
                let mut well_formed = true;
                if let Operator::TJ { array } = op {
                    for e in array {
                        match e {
                            TextElement::String(s) => {
                                well_formed &=
                                    decode_string(font, width, s, &mut items, &mut unit_text);
                            },
                            TextElement::Offset(n) => items.push(Item::Offset(*n)),
                        }
                    }
                } else {
                    for s in &strings {
                        well_formed &= decode_string(font, width, s, &mut items, &mut unit_text);
                    }
                }
                text_object.push_str(&unit_text);

                if !unit_text.contains(find) {
                    continue;
                }
                if !well_formed {
                    // Only a string that holds the text asked for fails.
                    return Err(Error::Unsupported(
                        "a show string of a two-byte font has an odd length, so its codes \
                         cannot be told apart"
                            .to_string(),
                    ));
                }
                // The item whose text starts at a byte offset, the item
                // after the one whose text ends at one, and the number of
                // unmapped codes before each item.
                let mut item_starting_at: HashMap<usize, usize> = HashMap::new();
                let mut item_ending_at: HashMap<usize, usize> = HashMap::new();
                let mut unmapped_before: Vec<usize> = Vec::with_capacity(items.len() + 1);
                let mut unmapped = 0usize;
                for (k, it) in items.iter().enumerate() {
                    unmapped_before.push(unmapped);
                    if let Item::Glyph(g) = it {
                        if g.text_len == 0 {
                            unmapped += 1;
                        } else {
                            item_starting_at.entry(g.text_start).or_insert(k);
                            item_ending_at.insert(g.text_start + g.text_len, k + 1);
                        }
                    }
                }
                unmapped_before.push(unmapped);

                if !encode_maps.contains_key(name) {
                    let none = BTreeSet::new();
                    let codes = seen.get(name).unwrap_or(&none);
                    encode_maps.insert(name.to_string(), encodable(font, width, codes));
                }
                if !new_codes.contains_key(name) {
                    let map = &encode_maps[name];
                    let mut codes = Vec::new();
                    for c in new_mid.chars() {
                        let Some(code) = map.get(&c) else {
                            return Err(Error::Encode(format!(
                                "the character U+{:04X} has no code in the existing encoding \
                                 of the font {} (resource /{name}) among the codes it can be \
                                 relied on to draw; replacing a page's text in place does not \
                                 add glyphs to a font",
                                u32::from(c),
                                font.base_font
                            )));
                        };
                        codes.push(*code);
                    }
                    new_codes.insert(name.to_string(), codes);
                }
                let with = &new_codes[name];

                let end_of_text = unit_text.len();
                let mut edits: Vec<(usize, usize)> = Vec::new();
                for (pos, _) in unit_text.match_indices(find) {
                    unit_matches += 1;
                    // Byte offsets of the changed middle inside the unit text.
                    let mid_start = pos + mid_offset;
                    let mid_end = mid_start + old_mid.len();
                    // Item range [from, to) covering [mid_start, mid_end).
                    let from = if old_mid.is_empty() {
                        // Insertion point: before the glyph that starts at
                        // `mid_start`, or at the end of the unit.
                        match item_starting_at.get(&mid_start) {
                            Some(&k) => k,
                            None if mid_start == end_of_text => items.len(),
                            None => return Err(split_error(find)),
                        }
                    } else {
                        *item_starting_at
                            .get(&mid_start)
                            .ok_or_else(|| split_error(find))?
                    };
                    let to = if old_mid.is_empty() {
                        from
                    } else {
                        // The item whose text ends where the middle does.
                        item_ending_at
                            .get(&mid_end)
                            .copied()
                            .filter(|&to| to > from)
                            .ok_or_else(|| split_error(find))?
                    };
                    if unmapped_before[to] != unmapped_before[from] {
                        return Err(Error::InvalidOperation(format!(
                            "the text {find:?} covers a code its font maps to no text, which \
                             replacing it in place would drop without a trace"
                        )));
                    }
                    edits.push((from, to));
                }
                replacements += edits.len();
                // The displacement that keeps the text after each edit in place:
                // the new run's advance less the old one's, in thousandths of a
                // text space unit (§9.4.4, §9.4.3: a TJ number n moves the next
                // glyph by -n/1000 x Tfs).
                let st = unit_state[i];
                let hold = (layout == TextEditLayout::KeepFollowingText && st.font_size != 0.0)
                    .then(|| {
                        let glyph_advance = |code: u32, n: u8| {
                            font.get_glyph_width(code as u16) * st.font_size / 1000.0
                                + st.char_space
                                + if n == 1 && code == 32 {
                                    st.word_space
                                } else {
                                    0.0
                                }
                        };
                        let new: f32 = with.iter().map(|&(c, n)| glyph_advance(c, n)).sum();
                        edits
                            .iter()
                            .map(|&(from, to)| {
                                let old: f32 = items[from..to]
                                    .iter()
                                    .map(|it| match *it {
                                        Item::Glyph(g) => glyph_advance(g.code, g.bytes),
                                        Item::Offset(n) => -n / 1000.0 * st.font_size,
                                    })
                                    .sum();
                                (new - old) * 1000.0 / st.font_size
                            })
                            .collect::<Vec<f32>>()
                    });
                new_ops.push((i, write_unit(op, &items, &edits, with, hold.as_deref(), &mut work)));
            },
            _ => {},
        }
    }

    if replacements == 0 {
        if concatenated_matches > 0 {
            return Err(split_error(find));
        }
        return Err(Error::InvalidOperation(
            "the text to replace is not shown by any text-showing operator of the page content \
             (it may be in a form XObject, an annotation, or drawn as outlines)"
                .to_string(),
        ));
    }
    if concatenated_matches > unit_matches {
        return Err(split_error(find));
    }

    // Pass 3: put the new operators in place and write the stream.
    let mut replaced: HashMap<usize, Vec<Operator>> = new_ops.into_iter().collect();
    let mut bytes = Vec::with_capacity(content.len() + 64);
    for (i, op) in ops.iter().enumerate() {
        match replaced.remove(&i) {
            Some(new) => new.iter().for_each(|op| serialize_operator(&mut bytes, op)),
            None => serialize_operator(&mut bytes, op),
        }
    }
    Ok(PatchOutcome {
        bytes,
        replacements,
        work,
    })
}

fn split_error(find: &str) -> Error {
    Error::InvalidOperation(format!(
        "the text {find:?} is split across text-showing operators or cuts a glyph that stands \
         for several characters, so it has no single run of codes to replace in place"
    ))
}

fn note_codes(
    fonts: &HashMap<String, Arc<FontInfo>>,
    current: Option<&str>,
    strings: &[&[u8]],
    seen: &mut HashMap<String, BTreeSet<u16>>,
) {
    let Some(name) = current else { return };
    let Some(font) = fonts.get(name) else { return };
    let Ok(width) = code_width(font) else { return };
    let entry = seen.entry(name.to_string()).or_default();
    for s in strings {
        match width {
            CodeWidth::One => entry.extend(s.iter().map(|&b| u16::from(b))),
            CodeWidth::Two => {
                for pair in s.as_chunks::<2>().0.iter() {
                    entry.insert(u16::from_be_bytes([pair[0], pair[1]]));
                }
            },
        }
    }
}

/// The operators for `op` showing `items` with the glyph ranges `edits`
/// (sorted, disjoint, `[from, to)`) replaced by `with`: one forward pass,
/// whatever the number of edits. Displacements inside a replaced range go with
/// it. With `hold`, one displacement per edit is written after its replacement
/// (none when it is zero), and an operator that cannot carry one becomes its
/// `TJ` equivalent.
fn write_unit(
    op: &Operator,
    items: &[Item],
    edits: &[(usize, usize)],
    with: &[Code],
    hold: Option<&[f32]>,
    work: &mut usize,
) -> Vec<Operator> {
    let mut array: Vec<TextElement> = Vec::new();
    let mut run: Vec<u8> = Vec::new();
    fn push_code(run: &mut Vec<u8>, (code, n): Code) {
        if n == 1 {
            run.push(code as u8);
        } else {
            run.extend_from_slice(&(code as u16).to_be_bytes());
        }
    }
    fn emit(it: Item, run: &mut Vec<u8>, array: &mut Vec<TextElement>, work: &mut usize) {
        *work += 1;
        match it {
            Item::Glyph(g) => push_code(run, (g.code, g.bytes)),
            Item::Offset(n) => {
                if !run.is_empty() {
                    array.push(TextElement::String(std::mem::take(run)));
                }
                array.push(TextElement::Offset(n));
            },
        }
    }
    let mut k = 0usize;
    let mut displaced = false;
    for (e, &(from, to)) in edits.iter().enumerate() {
        while k < from {
            emit(items[k], &mut run, &mut array, work);
            k += 1;
        }
        for &code in with {
            push_code(&mut run, code);
            *work += 1;
        }
        if let Some(d) = hold
            .and_then(|h| h.get(e))
            .copied()
            .filter(|d| d.abs() > 1e-3)
        {
            emit(Item::Offset(d), &mut run, &mut array, work);
            displaced = true;
        }
        k = to;
    }
    while k < items.len() {
        emit(items[k], &mut run, &mut array, work);
        k += 1;
    }
    if !displaced {
        let single = match op {
            Operator::Tj { .. } => Some(Operator::Tj { text: run.clone() }),
            Operator::Quote { .. } => Some(Operator::Quote { text: run.clone() }),
            Operator::DoubleQuote {
                word_space,
                char_space,
                ..
            } => Some(Operator::DoubleQuote {
                word_space: *word_space,
                char_space: *char_space,
                text: run.clone(),
            }),
            _ => None,
        };
        if let Some(single) = single {
            if array.is_empty() {
                return vec![single];
            }
        }
    }
    if !run.is_empty() {
        array.push(TextElement::String(run));
    }
    // §9.4.3: ' is T* then Tj, and " is Tw, Tc, then '.
    match op {
        Operator::Quote { .. } => vec![Operator::TStar, Operator::TJ { array }],
        Operator::DoubleQuote {
            word_space,
            char_space,
            ..
        } => vec![
            Operator::Tw {
                word_space: *word_space,
            },
            Operator::Tc {
                char_space: *char_space,
            },
            Operator::TStar,
            Operator::TJ { array },
        ],
        _ => vec![Operator::TJ { array }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::PdfDocument;

    /// The parsed font object 5 of a small document whose font is `body`.
    fn font_of(body: &str) -> Arc<FontInfo> {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
            "<< >>".to_string(),
            body.to_string(),
        ];
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let doc = PdfDocument::from_bytes(pdf).expect("fixture opens");
        let font = doc
            .load_object(crate::object::ObjectRef::new(5, 0))
            .expect("font object");
        Arc::new(FontInfo::from_dict(&font, &doc).expect("font parses"))
    }

    fn helvetica() -> HashMap<String, Arc<FontInfo>> {
        let font = font_of(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        );
        HashMap::from([("F1".to_string(), font)])
    }

    fn shown(bytes: &[u8]) -> Vec<Vec<u8>> {
        parse_content_stream(bytes)
            .expect("parses")
            .into_iter()
            .flat_map(|op| match op {
                Operator::Tj { text } => vec![text],
                Operator::TJ { array } => array
                    .into_iter()
                    .filter_map(|e| match e {
                        TextElement::String(s) => Some(s),
                        TextElement::Offset(_) => None,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .collect()
    }

    #[test]
    fn test_common_affixes_leave_the_changed_middle() {
        assert_eq!(common_affixes("Hello World", "Hello Earth"), (6, 0));
        assert_eq!(common_affixes("abcde", "abXde"), (2, 2));
        assert_eq!(common_affixes("aa", "aaa"), (2, 0));
        assert_eq!(common_affixes("same", "same"), (4, 0));
    }

    #[test]
    fn test_only_the_changed_glyphs_are_rewritten() {
        let out = replace_text_in_stream(
            b"BT /F1 12 Tf (Hello World) Tj ET",
            &helvetica(),
            "Hello World",
            "Hello Earth",
        )
        .expect("replace");
        assert_eq!(out.replacements, 1);
        assert_eq!(shown(&out.bytes), vec![b"Hello Earth".to_vec()]);
    }

    #[test]
    fn test_every_occurrence_in_every_operator_is_replaced() {
        let out = replace_text_in_stream(
            b"BT /F1 12 Tf (aXb aXb) Tj [(aX) 10 (b)] TJ ET",
            &helvetica(),
            "aXb",
            "aYb",
        )
        .expect("replace");
        // Two in the Tj, one in the TJ; the TJ's displacement lies outside
        // the changed middle and stays.
        assert_eq!(out.replacements, 3);
        assert_eq!(shown(&out.bytes), vec![b"aYb aYb".to_vec(), b"aY".to_vec(), b"b".to_vec()]);
    }

    #[test]
    fn test_the_font_in_force_follows_the_graphics_state_stack() {
        let mut fonts = helvetica();
        fonts.insert(
            "F2".to_string(),
            font_of("<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"),
        );
        // After Q the font is F1 again; the Tj is shown in F1.
        let out =
            replace_text_in_stream(b"BT /F1 12 Tf q /F2 9 Tf Q (one) Tj ET", &fonts, "one", "two")
                .expect("replace");
        assert_eq!(shown(&out.bytes), vec![b"two".to_vec()]);
    }

    #[test]
    fn test_a_character_outside_the_encoding_is_an_encode_error() {
        let err =
            replace_text_in_stream(b"BT /F1 12 Tf (abc) Tj ET", &helvetica(), "abc", "a\u{4e2d}c")
                .expect_err("no code");
        assert!(matches!(err, Error::Encode(_)), "{err:?}");
    }

    #[test]
    fn test_a_match_split_across_operators_is_refused() {
        let err =
            replace_text_in_stream(b"BT /F1 12 Tf (ab) Tj (cd) Tj ET", &helvetica(), "bc", "xx")
                .expect_err("split");
        assert!(err.to_string().contains("split"), "{err}");
    }

    #[test]
    fn test_text_that_is_absent_and_an_empty_search_are_errors() {
        let fonts = helvetica();
        assert!(replace_text_in_stream(b"BT /F1 12 Tf (abc) Tj ET", &fonts, "zzz", "y").is_err());
        assert!(replace_text_in_stream(b"BT /F1 12 Tf (abc) Tj ET", &fonts, "", "y").is_err());
    }

    #[test]
    fn test_pure_insertion_and_pure_deletion_are_replacements_too() {
        let fonts = helvetica();
        let ins = replace_text_in_stream(b"BT /F1 12 Tf (ab) Tj ET", &fonts, "ab", "aXb")
            .expect("insertion");
        assert_eq!(shown(&ins.bytes), vec![b"aXb".to_vec()]);
        let del = replace_text_in_stream(b"BT /F1 12 Tf (aXb) Tj ET", &fonts, "aXb", "ab")
            .expect("deletion");
        assert_eq!(shown(&del.bytes), vec![b"ab".to_vec()]);
    }

    #[test]
    fn test_other_operators_survive_the_rewrite() {
        let out = replace_text_in_stream(
            b"q 1 0 0 rg 0 0 5 5 re f Q BT /F1 12 Tf 1 0 0 1 10 20 Tm (x) Tj ET",
            &helvetica(),
            "x",
            "y",
        )
        .expect("replace");
        let ops = parse_content_stream(&out.bytes).expect("parses");
        assert!(ops.iter().any(|o| matches!(o, Operator::Rectangle { .. })));
        assert!(ops
            .iter()
            .any(|o| matches!(o, Operator::Tm { e, f, .. } if *e == 10.0 && *f == 20.0)));
    }

    #[test]
    fn test_a_stream_of_forty_thousand_show_operators_is_handled_in_bounded_time() {
        let mut content = b"BT /F1 12 Tf ".to_vec();
        for _ in 0..40_000 {
            content.extend_from_slice(b"(ab) Tj ");
        }
        content.extend_from_slice(b"ET");
        let start = std::time::Instant::now();
        let out = replace_text_in_stream(&content, &helvetica(), "ab", "ba").expect("replace");
        assert_eq!(out.replacements, 40_000);
        assert!(start.elapsed() < std::time::Duration::from_secs(20), "{:?}", start.elapsed());
    }

    #[test]
    fn test_a_subset_font_offers_only_the_codes_the_page_shows() {
        // The producer kept the /Widths of the glyphs it dropped from the
        // subset: a width says nothing about a glyph being there.
        let widths = vec!["500"; 95].join(" ");
        let font = font_of(&format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Test /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
        ));
        let fonts = HashMap::from([("F1".to_string(), font)]);
        let content = b"BT /F1 12 Tf (ab) Tj ET";
        let ok = replace_text_in_stream(content, &fonts, "ab", "ba").expect("shown codes");
        assert_eq!(shown(&ok.bytes), vec![b"ba".to_vec()]);
        let err = replace_text_in_stream(content, &fonts, "ab", "az").expect_err("z never shown");
        assert!(matches!(err, Error::Encode(_)), "{err:?}");
    }

    /// Holding the following text in place writes the advance difference as a
    /// TJ displacement after the replacement: Helvetica's "W" is 944 units and
    /// "i" 222, so "i" -> "W" at 12 pt with Tc 1 is (944 - 222) + 0 (the same
    /// glyph count) = 722 thousandths. A Tj becomes a TJ and a ' becomes T* TJ;
    /// a replacement of the same advance needs no displacement and keeps the
    /// operator.
    #[test]
    fn test_keeping_the_following_text_writes_the_advance_difference() {
        let keep = |content: &[u8], find: &str, replace: &str| {
            let out = replace_text_in_stream_with(
                content,
                &helvetica(),
                find,
                replace,
                TextEditLayout::KeepFollowingText,
            )
            .unwrap();
            parse_content_stream(&out.bytes).unwrap()
        };
        let ops = keep(b"BT /F1 12 Tf 1 Tc (aib) Tj ET", "i", "W");
        let array = ops
            .iter()
            .find_map(|op| match op {
                Operator::TJ { array } => Some(array.clone()),
                _ => None,
            })
            .expect("the Tj is written as a TJ");
        let offsets: Vec<f32> = array
            .iter()
            .filter_map(|e| match e {
                TextElement::Offset(n) => Some(*n),
                _ => None,
            })
            .collect();
        assert_eq!(offsets.len(), 1, "{array:?}");
        assert!((offsets[0] - 722.0).abs() < 0.01, "{offsets:?}");

        let ops = keep(b"BT /F1 12 Tf 14 TL (aib) ' ET", "i", "W");
        let at = ops
            .iter()
            .position(|op| matches!(op, Operator::TStar))
            .expect("T*");
        assert!(matches!(ops[at + 1], Operator::TJ { .. }), "{ops:?}");

        // "i" -> "l": both 222 units, nothing to hold.
        let ops = keep(b"BT /F1 12 Tf (aib) Tj ET", "i", "l");
        assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })), "{ops:?}");
    }

    #[test]
    fn test_one_operator_with_many_matches_is_written_in_one_pass() {
        let n = 200_000usize;
        let mut content = b"BT /F1 12 Tf (".to_vec();
        content.extend(std::iter::repeat_n(b'a', n));
        content.extend_from_slice(b") Tj ET");
        let out = replace_text_in_stream(&content, &helvetica(), "a", "b").expect("replace");
        assert_eq!(out.replacements, n);
        // Every glyph and every new code is visited once: no per-match copy
        // of the rest of the string.
        assert!(out.work <= 2 * n + 16, "work {} for {n} matches", out.work);
        assert!(shown(&out.bytes)[0].iter().all(|&b| b == b'b'));
    }

    #[test]
    fn test_a_malformed_string_fails_only_an_edit_that_is_about_it() {
        let font = font_of(
            "<< /Type /Font /Subtype /Type0 /BaseFont /T /Encoding /Identity-H \
             /DescendantFonts [<< /Type /Font /Subtype /CIDFontType2 /BaseFont /T \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>] >>",
        );
        let fonts = HashMap::from([("F1".to_string(), font)]);
        // An odd-length show, and a well-formed one: an edit that finds its
        // text only in the well-formed one is not stopped by the other.
        let content = b"BT /F1 12 Tf <000100020003> Tj <0001> Tj ET";
        let probe = replace_text_in_stream(content, &fonts, "zzz", "y");
        assert!(probe.is_err());
        assert!(!probe
            .expect_err("absent")
            .to_string()
            .contains("odd length"));
    }

    /// A program reading that finds none of the page's shown codes is not
    /// trusted; one that finds some of them is.
    #[test]
    fn test_a_glyph_reading_with_none_of_the_shown_codes_is_not_trusted() {
        let seen: BTreeSet<u16> = [65u16, 66].into_iter().collect();
        let mut none = Box::new([false; 256]);
        none[90] = true;
        assert!(trusted_glyph_codes(Some(none), &seen).is_none());
        let mut some = Box::new([false; 256]);
        some[65] = true;
        assert!(trusted_glyph_codes(Some(some), &seen).is_some());
        assert!(trusted_glyph_codes(None, &seen).is_none());
        let empty = BTreeSet::new();
        assert!(trusted_glyph_codes(Some(Box::new([false; 256])), &empty).is_some());
    }
}
