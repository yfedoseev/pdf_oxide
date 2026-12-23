//! The glyph decoder shared by the extraction and rendering text paths.
//! (`TjBuffer`'s simple-font fast path and a few extraction loops still
//! decode inline.)
//!
//! `decode_text_to_unicode` and its helpers (`fallback_char_to_unicode`,
//! `get_byte_mode`, `TextCharIter`) used to exist twice — an extraction copy
//! in `extractors/text.rs` and a rendering copy in
//! `rendering/text_rasterizer.rs` — and the copies drifted in both
//! directions: UTF-8 codespace CMaps and `preserve_unmapped_glyphs` existed
//! only in extraction; ligature decomposition and dropped-glyph accounting
//! only in rendering. A Type0 font with a UTF-8 CMap extracted right and
//! rendered garbage. (Extraction ligatures were never lossy — they decompose
//! downstream in `ligature_processor`.) This module is the union; the
//! genuine policy differences are expressed in [`DecodePolicy`], not by
//! forking the decoder.

use crate::fonts::FontInfo;

/// Per-surface decoding policy — the only intended differences between the
/// extraction and rendering paths.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DecodePolicy {
    /// Keep U+FFFD for unmapped codes instead of dropping them.
    /// Extraction honours the `preserve_unmapped_glyphs()` toggle; rendering
    /// always drops (a U+FFFD has no glyph to paint).
    pub preserve_unmapped: bool,
    /// Expand presentation-form ligature code points (fi, fl, ffi, …) into
    /// component letters. The rasterizer needs this so the shaper doesn't
    /// drop the cluster; extraction decomposes downstream in
    /// `ligature_processor`, so it must stay off here or chars would change.
    pub decompose_ligatures: bool,
    /// Emit '?' for codes that are no valid Unicode scalar value
    /// (surrogate-range CIDs, multi-byte codes past U+10FFFF) instead of
    /// dropping them. Extraction has always printed '?' here and its output
    /// bytes depend on it; rendering keeps this off — there is
    /// no glyph for such a code, so it is dropped and tallied like any other
    /// unmappable code.
    pub question_mark_for_invalid: bool,
}

/// Fallback function to map common character codes to Unicode when ToUnicode CMap fails.
///
/// PDF Spec Compliance: ISO 32000-1:2008 Section 9.10.2
/// This function implements Priority 6 (enhanced fallback) after the standard 5-tier
/// encoding system (ToUnicode CMap, predefined encodings, Adobe Glyph List, etc.) fails.
///
/// Multi-tier fallback strategy:
/// 1. Common punctuation and symbols (em dash, en dash, quotes, bullets)
/// 2. Mathematical operators (∂, ∇, ∑, ∏, ∫, √, ∞, ≤, ≥, ≠)
/// 3. Greek letters (α, β, γ, δ, θ, λ, μ, π, σ, ω - both cases)
/// 4. Currency symbols (€, £, ¥, ¢)
/// 5. Direct Unicode (if char_code is in valid Unicode range)
/// 6. Private Use Area visual description (U+E000-U+F8FF)
/// 7. Replacement character "?" as last resort
///
/// # Arguments
/// * `char_code` - 16-bit character code that failed to decode via standard system
///
/// # Returns
/// Best-effort Unicode string representation, or "?" if no mapping possible
pub(crate) fn fallback_char_to_unicode(char_code: u32) -> String {
    // Every code that is a valid Unicode scalar value decodes to itself.
    //
    // This function used to carry 100 explicit arms — roughly 160 lines —
    // ahead of this one, each mapping a code to the character that code
    // already is. All 100 were verified identical to the fall-through before
    // being deleted; `the_fallback_is_the_identity_on_every_valid_scalar`
    // pins the property they were redundant with, so a future arm that is
    // *not* an identity has to justify itself against a failing test.
    let Some(ch) = char::from_u32(char_code) else {
        log::warn!("Character code 0x{:04X} is not a valid Unicode code point", char_code);
        return "?".to_string();
    };
    // A scalar value is not the same thing as a character fit to emit. Rust's
    // `char` rejects surrogates and anything above U+10FFFF and nothing else,
    // so the 66 noncharacters arrive here as `Some` and used to decode to
    // themselves.
    if is_unicode_noncharacter(char_code) {
        log::warn!("Character code 0x{:04X} is a Unicode noncharacter", char_code);
        return "?".to_string();
    }
    if (0xE000..=0xF8FF).contains(&char_code) {
        log::debug!("Private Use Area character: U+{:04X}", char_code);
    }
    ch.to_string()
}

/// The 66 code points Unicode permanently reserves and never assigns.
///
/// **Neither ISO 32000-1 nor any sentence in `docs/spec/pdf.md` settles this**;
/// the governing statements are outside the PDF spec, and the commit says so
/// rather than manufacturing a clause:
///
/// - Unicode defines a noncharacter as permanently reserved and **not for
///   interchange** — U+FFFE and U+FFFF in every one of the 17 planes, plus the
///   contiguous run U+FDD0..=U+FDEF.
/// - XML 1.0's `Char` production **excludes them from character data**, so a
///   single one makes the whole `.html` surface unparseable by any conforming
///   XML reader. That is the reported symptom, and it is a property of the
///   output document, not of one glyph.
///
/// The nearest PDF-side licence is §9.10.2's "a conforming reader may supply a
/// mapping of its choosing", which *permits* choosing the placeholder and does
/// not compel emitting U+FFFF.
///
/// U+FFFD REPLACEMENT CHARACTER is **not** one of these — it is an assigned,
/// interchangeable character and the one this crate uses to say "unmappable".
/// A predicate that caught it would erase that distinction.
pub(crate) fn is_unicode_noncharacter(code: u32) -> bool {
    (0xFDD0..=0xFDEF).contains(&code) || (code & 0xFFFE) == 0xFFFE
}

/// The code [`TextCharIter`] yields for a code the string cuts short — a
/// final byte that only partially matches the codespace: an invalid code
/// (§9.7.6.2), mapped to no character. It lies outside every codespace of
/// fewer than four bytes, so no `/ToUnicode` entry of such a font can claim
/// it, and with no CMap it selects CID 0, the notdef glyph.
pub(crate) const INVALID_CODE: u32 = u32::MAX;

/// Byte grouping mode for CID font character code decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ByteMode {
    /// Single-byte codes (simple fonts, some predefined CMaps)
    OneByte,
    /// Always 2-byte codes (Identity-H/V, UCS2)
    TwoByte,
    /// Shift-JIS variable-width (1 or 2 bytes depending on lead byte)
    ShiftJIS,
    /// UTF-8 variable width (1–4 bytes by lead byte), for a CMap whose
    /// codes are UTF-8 sequences (`UniJIS-UTF8-H`, a producer's own
    /// `…-UTF8-H` stream). A code of more than two bytes has no `u16`
    /// form and is yielded as `INVALID_CODE`, which no width table or CMap
    /// maps; the decode path reads these codes as `u32` through
    /// [`char_codes_with_widths`] instead. Before this mode the width
    /// loops walked such text one byte at a time and paired each byte with
    /// a width of its own, which the CID-keyed `/W` lookup then
    /// resolved differently per byte and tore lines apart.
    Utf8,
    /// Lead-byte variable width: one byte below `0x81`, two bytes for a lead
    /// byte in `0x81..=0xFE`.
    ///
    /// The codespace shape shared by the legacy predefined CMaps of §9.7.5.2
    /// (Table 118): GBK-EUC, GBpc-EUC, GB-EUC, ETen-B5, B5pc, HKscs-B5,
    /// KSC-EUC, KSCms-UHC, and the EUC-JP `EUC-H/V` — each declares a
    /// one-byte range `00`–`80` and two-byte ranges whose lead bytes lie in
    /// `81`–`FE`. Reading them as fixed two-byte codes paired a trailing
    /// ASCII digit with the next byte.
    ///
    /// Also for a **simple** font whose `/BaseFont` declares a GB codepage.
    /// Such a font routinely also declares `/Encoding /WinAnsiEncoding`,
    /// which is not true of its content bytes; see
    /// [`font_declares_gb_codepage`].
    Gbk,
    /// Mixed-width codes segmented by the embedded `/Encoding` CMap's
    /// `begincodespacerange` (§9.7.6.2): the iterator carries the CMap and
    /// asks it how many bytes each code takes.
    Codespace,
}

/// Does a simple font's `/BaseFont` name say its content bytes are GB-encoded?
///
/// A Chinese document draws its text through
/// `/Subtype /TrueType` fonts with `/Encoding /WinAnsiEncoding`, so byte-wise
/// Latin-1 decoding gives mojibake — which poppler produces too. MuPDF recovers
/// the Chinese, so this is a *split* panel and MuPDF is the target rather than a
/// consensus.
///
/// What there is to go on is the font's own name. That file's two fonts are
/// `/#CB#CE#CC#E5` — `CB CE CC E5`, which is 宋体 in GBK — and
/// `/#B7#C2#CB#CE_GB2312`, which is 仿宋 plus an explicit tag. Both are evidence
/// about the codepage rather than a guess about the bytes, which is the
/// distinction that matters: a guess about the bytes is exactly what overrode an
/// explicit `/Differences` in a reported file.
///
/// Two forms count, and nothing else:
///
/// * an explicit `GB2312` / `GBK` / `GB-EUC` tag in the name, and
/// * a name whose own bytes are a well-formed GBK sequence decoding to CJK,
///   which is how a Chinese-language authoring tool writes a Chinese font name.
///
/// A Latin font is untouched even when its bytes happen to form a valid GBK
/// pair, because its *name* says nothing about GB.
pub(crate) fn font_declares_gb_codepage(font: &FontInfo) -> bool {
    font.name_flags().gb_codepage
}

/// The name test behind [`font_declares_gb_codepage`], run once per font and
/// memoised on it (`FontInfo::name_flags`).
pub(crate) fn name_declares_gb_codepage(font: &FontInfo) -> bool {
    if font.subtype == "Type0" || font.subtype == "Type3" {
        // A composite font declares its encoding properly, and a Type 3 font's
        // name comes from its descriptor and says nothing of its codes; this is
        // only for simple fonts that misdeclare WinAnsi.
        return false;
    }
    // A subset's name opens with a tag of six uppercase letters and a plus
    // sign, chosen arbitrarily (§9.6.4). `GBKQRS+SerifText-Regular` is a
    // Latin face whose random tag happens to spell GBK; reading the tag sent
    // its single-byte ligature codes through the GBK decoder, which kept them
    // as control characters that were then dropped (`conflict` → `conict`).
    let name = strip_subset_tag(&font.base_font);
    let upper = name.to_ascii_uppercase();
    if upper.contains("GB2312") || upper.contains("GBK") || upper.contains("GB-EUC") {
        return true;
    }
    // The name itself written in GBK. Require at least one CJK ideograph so an
    // ordinary Latin name cannot qualify by accident.
    // The name's bytes as the file wrote them (§7.3.5): a GBK name is not
    // valid UTF-8, and the lexer keeps its bytes recoverable.
    let bytes = crate::lexer::name_to_bytes(name);
    if bytes.len() < 2 || bytes.is_ascii() {
        return false;
    }
    let (decoded, _, had_errors) = encoding_rs::GBK.decode(&bytes);
    !had_errors
        && decoded
            .chars()
            .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

/// `name` without a leading subset tag: exactly six uppercase ASCII letters
/// and a plus sign (ISO 32000-1:2008 §9.6.4).
pub(crate) fn strip_subset_tag(name: &str) -> &str {
    let b = name.as_bytes();
    if b.len() > 7 && b[6] == b'+' && b[..6].iter().all(u8::is_ascii_uppercase) {
        &name[7..]
    } else {
        name
    }
}

/// True when a Type0 font's `/Encoding` is a UTF-8 (variable-width) CMap —
/// `Uni-Utf8-H` (embedded, as some files do) or the Adobe predefined
/// `UniGB-UTF8-H` / `UniCNS-UTF8-H` / `UniJIS-UTF8-H` / `UniKS-UTF8-H` family.
/// Such codes are 1–4 bytes and must be segmented by UTF-8 lead-byte rules
/// (see `decode_text_to_unicode`), not the fixed 1/2-byte `ByteMode`. Matching
/// on the CMap name keeps the behaviour isolated to these fonts.
pub(crate) fn font_has_utf8_cmap(font: &FontInfo) -> bool {
    if font.subtype != "Type0" {
        return false;
    }
    if let crate::fonts::Encoding::Standard(name) = &font.encoding {
        let lower = name.to_ascii_lowercase();
        lower.contains("utf8") || lower.contains("utf-8")
    } else {
        false
    }
}

/// Get byte grouping mode for a font (v0.3.14).
pub(crate) fn get_byte_mode(font: Option<&FontInfo>) -> ByteMode {
    if let Some(font) = font {
        if font.subtype == "Type0" {
            // A UTF-8 CMap's codespace is the UTF-8 lead-byte structure; the
            // decode path already segments it that way (`utf8_codes`), and
            // the width loops must agree with it.
            if font_has_utf8_cmap(font) {
                return ByteMode::Utf8;
            }
            // The /Encoding CMap itself is the authority on the code width
            // (§9.7.5, `begincodespacerange`); an embedded stream whose every
            // range is two bytes wide is read two bytes per code even when
            // no ToUnicode says so.
            if font
                .encoding_cmap
                .as_ref()
                .is_some_and(|m| m.all_codes_two_byte)
            {
                return ByteMode::TwoByte;
            }
            // A codespace of mixed widths — `<20> <7E>` beside
            // `<8140> <9FFC>` — segments the string itself (§9.7.6.2),
            // ahead of the ToUnicode CMap's width (a lookup keyed by the
            // codes, not their source) and of the encoding's name.
            if font
                .encoding_cmap
                .as_ref()
                .is_some_and(|m| m.has_mixed_codespaces())
            {
                return ByteMode::Codespace;
            }
            // Any other codespace the Encoding CMap declares — one-byte codes
            // only, or four-byte — segments the string itself (§9.7.6.2): the
            // Encoding CMap's codespace, not the ToUnicode CMap's, decides how
            // long a code is.
            if font
                .encoding_cmap
                .as_ref()
                .is_some_and(|m| !m.codespaces.is_empty())
            {
                return ByteMode::Codespace;
            }
            // If the ToUnicode CMap declares a 2-byte codespace range, always use
            // TwoByte mode regardless of the encoding name. This handles CJK fonts
            // whose /Encoding name is a custom CMap stream that doesn't match the
            // well-known keyword patterns below (e.g. "H", "V", "UniCNS-H", …).
            // See PDF Spec §9.7.5 — `begincodespacerange` is authoritative.
            if let Some(ref lazy_cmap) = font.to_unicode {
                if lazy_cmap.code_width() == 2 {
                    return ByteMode::TwoByte;
                }
            }

            match &font.encoding {
                crate::fonts::Encoding::Identity => ByteMode::TwoByte,
                crate::fonts::Encoding::Standard(name) => {
                    if (name.contains("Identity") && !name.contains("OneByteIdentity"))
                        || name.contains("UCS2")
                        || name.contains("UTF16")
                        // CORPUS-3: bare Adobe predefined horizontal/vertical CMaps
                        // ("H"/"V", e.g. Adobe-Japan1-H) are 2-byte by definition;
                        // without this they were read single-byte → CJK garbage
                        // ("あいうえお" → "CACCCECGCI" on noembed-jis7).
                        || name == "H"
                        || name == "V"
                    {
                        ByteMode::TwoByte
                    } else if name.contains("RKSJ") {
                        ByteMode::ShiftJIS
                    } else if name.contains("EUC")
                        || name.contains("GBK")
                        || name.contains("GBpc")
                        || name.contains("GB-")
                        || name.contains("CNS")
                        || name.contains("B5")
                        || name.contains("KSC")
                        || name.contains("KSCms")
                    {
                        // Mixed-width codespaces: see `ByteMode::Gbk`.
                        ByteMode::Gbk
                    } else {
                        ByteMode::OneByte
                    }
                },
                _ => ByteMode::OneByte,
            }
        } else if font_declares_gb_codepage(font) {
            ByteMode::Gbk
        } else {
            ByteMode::OneByte
        }
    } else {
        ByteMode::OneByte
    }
}

/// Iterator over characters in a PDF string based on font encoding (v0.3.14).
pub(crate) struct TextCharIter<'a> {
    bytes: &'a [u8],
    byte_mode: ByteMode,
    index: usize,
    /// The embedded `/Encoding` CMap, held only under
    /// [`ByteMode::Codespace`], whose ranges segment the string.
    codespace: Option<std::sync::Arc<crate::fonts::cmap::CidCMap>>,
}

impl<'a> TextCharIter<'a> {
    pub(crate) fn new(bytes: &'a [u8], font: Option<&FontInfo>) -> Self {
        let byte_mode = get_byte_mode(font);
        let codespace = match byte_mode {
            ByteMode::Codespace => font.and_then(|f| f.encoding_cmap.clone()),
            _ => None,
        };
        Self {
            bytes,
            byte_mode,
            index: 0,
            codespace,
        }
    }
}

impl<'a> Iterator for TextCharIter<'a> {
    type Item = (u32, usize); // (char_code, bytes_consumed)

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.bytes.len() {
            return None;
        }

        let (char_code, bytes_consumed): (u32, usize) = match self.byte_mode {
            ByteMode::TwoByte if self.index + 1 < self.bytes.len() => {
                (((self.bytes[self.index] as u32) << 8) | (self.bytes[self.index + 1] as u32), 2)
            },
            // One byte left under a two-byte codespace. §9.7.6.2: the bytes
            // match no range, the partially matching range is the two-byte
            // one, and "the length of the codes in the chosen codespace range
            // determines the total number of bytes to consume" — this is a
            // two-byte code missing its second byte, an invalid code for
            // which a substitute glyph is chosen. It is not the single-byte
            // code 32, which is the only code word spacing applies to
            // (§9.3.3); falling through to `(byte, 1)` made a trailing 0x20
            // collect `Tw` and emit a space. It is no code of the
            // font either: code 0xFFFF is a valid two-byte code a
            // `/ToUnicode` may map, so the invalid one is yielded as
            // `INVALID_CODE`, which no two-byte codespace holds.
            ByteMode::TwoByte => (INVALID_CODE, 1),
            ByteMode::Codespace => {
                let rest = &self.bytes[self.index..];
                let wanted = self
                    .codespace
                    .as_ref()
                    .map_or(1, |m| m.code_len_wanted(rest))
                    .max(1);
                if wanted > rest.len() {
                    // The string ends part-way through a code (§9.7.6.2):
                    // an invalid code, not the shorter code its bytes spell.
                    self.index = self.bytes.len();
                    return Some((INVALID_CODE, rest.len()));
                }
                let n = wanted;
                // Codes of up to four bytes (§9.7.6.2), big-endian.
                let code = rest[..n.min(4)]
                    .iter()
                    .fold(0u32, |c, &b| (c << 8) | u32::from(b));
                (code, n)
            },
            ByteMode::Gbk => {
                // GBK lead bytes are 0x81..=0xFE; a trail byte follows.
                let b = self.bytes[self.index];
                if (0x81..=0xFE).contains(&b) && self.index + 1 < self.bytes.len() {
                    (((b as u32) << 8) | (self.bytes[self.index + 1] as u32), 2)
                } else {
                    (b as u32, 1)
                }
            },
            ByteMode::ShiftJIS => {
                let b = self.bytes[self.index];
                let is_lead = (0x81..=0x9F).contains(&b) || (0xE0..=0xFC).contains(&b);
                if is_lead && self.index + 1 < self.bytes.len() {
                    (((b as u32) << 8) | (self.bytes[self.index + 1] as u32), 2)
                } else {
                    (b as u32, 1)
                }
            },
            ByteMode::Utf8 => {
                let b = self.bytes[self.index];
                let wanted = match b {
                    0x00..=0x7F => 1,
                    0xC0..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF7 => 4,
                    _ => 1,
                };
                let remaining = self.bytes.len() - self.index;
                let width = wanted.min(remaining);
                // A sequence the string cuts short is an invalid code, and a
                // code of three or four bytes has no two-byte form: both are
                // `INVALID_CODE`, never 0xFFFF, which is a code of its own.
                let code = match (wanted, width) {
                    (1, _) => b as u32,
                    (2, 2) => ((b as u32) << 8) | (self.bytes[self.index + 1] as u32),
                    _ => INVALID_CODE,
                };
                (code, width)
            },
            _ => (self.bytes[self.index] as u32, 1),
        };

        self.index += bytes_consumed;
        Some((char_code, bytes_consumed))
    }
}

/// Segment `bytes` into UTF-8-CMap character codes (1–4 bytes each, by
/// lead-byte width; invalid lead bytes consume one byte so the scan can't
/// stall). Both `decode_text_to_unicode` and `char_codes_with_widths` read this same
/// segmentation, so decoded text and per-code lookups stay aligned.
fn utf8_codes(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    let mut i = 0;
    std::iter::from_fn(move || {
        if i >= bytes.len() {
            return None;
        }
        let width = match bytes[i] {
            0x00..=0x7F => 1,
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => 1,
        }
        .min(bytes.len() - i);
        let mut code: u32 = 0;
        for &b in &bytes[i..i + width] {
            code = (code << 8) | b as u32;
        }
        i += width;
        Some(code)
    })
}

/// The character codes of `bytes` with their byte widths, one entry per code
/// in the order [`decode_text_with_origins`] numbers them.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))]
pub(crate) fn codes_as_decoded(bytes: &[u8], font: &FontInfo) -> Vec<(u32, usize)> {
    // The segmentation [`decode_text_with_origins`] uses, so position `i`
    // here is the code whose chars carry `CharOrigin::index == i`: one byte a
    // code for a simple font, the font's codespace for a composite one.
    if font.subtype != "Type0" {
        bytes.iter().map(|&b| (u32::from(b), 1)).collect()
    } else {
        char_codes_with_widths(bytes, font)
    }
}

/// [`TextCharIter`], paired with each code's byte width in `bytes`. Callers
/// that need the decode's own segmentation *and* a per-code Tw-eligibility
/// gate (ISO 32000-1 §9.3.3: word spacing applies only to the single-byte
/// code 32, never a byte value 32 inside a multi-byte code) should use this
/// rather than `TextCharIter` — width is exactly the piece plain iteration
/// throws away.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))]
pub(crate) fn char_codes_with_widths(bytes: &[u8], font: &FontInfo) -> Vec<(u32, usize)> {
    if font_has_utf8_cmap(font) {
        let mut i = 0;
        utf8_codes(bytes)
            .map(|code| {
                let width = match bytes[i] {
                    0x00..=0x7F => 1,
                    0xC0..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF7 => 4,
                    _ => 1,
                }
                .min(bytes.len() - i);
                i += width;
                (code, width)
            })
            .collect()
    } else {
        TextCharIter::new(bytes, Some(font)).collect()
    }
}

/// `char_to_unicode` then the shared fallback, except that a code outside
/// the Unicode scalar range only becomes '?' under
/// `DecodePolicy::question_mark_for_invalid` — otherwise it is returned as
/// U+FFFD so the caller's drop/tally branch sees it.
///
/// A decode the font keeps is borrowed, not copied: a run's text is built
/// without a string per glyph.
fn resolve_char(font: &FontInfo, code: u32, policy: DecodePolicy) -> std::borrow::Cow<'_, str> {
    if let Some(char_str) = font.char_to_unicode_str(code) {
        return char_str;
    }
    if char::from_u32(code).is_none() && !policy.question_mark_for_invalid {
        return std::borrow::Cow::Borrowed("\u{FFFD}");
    }
    std::borrow::Cow::Owned(font.text_of_unmapped_code(code))
}

/// The character meant by a C1 control (U+0080 to U+009F) in a mapping made
/// of WinAnsiEncoding's codes; any other character is itself.
///
/// No glyph shows a C1 control: it is a code copied into Unicode as if it
/// were Latin-1, by a `/ToUnicode` that maps each code to itself or by the
/// reading of a code no method of ISO 32000-1 §9.10.2 maps. What was copied
/// is a code of WinAnsiEncoding, which has Latin-1's characters everywhere
/// else and quotation marks, dashes and the like here (Annex D.2). This
/// departs from the letter of §9.10.2, by which a `/ToUnicode` entry stands.
/// The codes the encoding leaves unused are its bullet (Annex D.2, note 3).
///
/// A font of symbols has no such codes: see `FontInfo::meaning_of_c1`.
pub(crate) fn win_ansi_for_c1(c: char) -> char {
    if !('\u{80}'..='\u{9F}').contains(&c) {
        return c;
    }
    u8::try_from(u32::from(c))
        .ok()
        .and_then(super::annex_d_names::win_ansi)
        .and_then(super::character_mapper::glyph_name_to_unicode)
        .and_then(|s| s.chars().next())
        .unwrap_or('\u{2022}')
}

/// The text of a code the font maps to no character.
///
/// A C0 control code other than tab, or DEL, that the font's encoding leaves
/// undefined — WinAnsiEncoding has nothing at 10 or 13 (Annex D, Table D.2) —
/// names no character, so it is no text. Read as itself it put a line break
/// or a carriage return into the text where the page shows nothing. Any
/// other code falls back to itself ([`fallback_char_to_unicode`]).
pub(crate) fn unmapped_code_text(code: u32) -> String {
    if code < 0x20 && code != 0x09 || code == 0x7F {
        return String::new();
    }
    if (0x80..=0x9F).contains(&code) {
        return char::from_u32(code)
            .map_or('\u{FFFD}', win_ansi_for_c1)
            .to_string();
    }
    fallback_char_to_unicode(code)
}

pub(crate) fn decode_text_to_unicode(
    bytes: &[u8],
    font: Option<&FontInfo>,
    policy: DecodePolicy,
) -> String {
    decode_text_with_origins(bytes, font, policy).0
}

/// Which character code produced one `char` of a decoded string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CharOrigin {
    /// The character code.
    pub(crate) code: u32,
    /// How many bytes the code takes in the string.
    pub(crate) width: usize,
    /// The code's position among the string's codes, 0 for the first. Every
    /// `char` one code decodes to carries the same position, which is how a
    /// code decoding to several characters is told from the same code
    /// written several times.
    pub(crate) index: usize,
}

/// [`decode_text_to_unicode`], plus which character code produced each `char`
/// of the result, one [`CharOrigin`] per `char`.
///
/// **The two are returned together because they cannot be recomputed apart.**
/// The decode is not one char per code — a `/Differences` entry can map one
/// code to a multi-character string, a ligature is decomposed into its
/// components under `decompose_ligatures`, and control characters are dropped
/// entirely by the filter at the end. Any caller that decoded the text and
/// then re-walked the codes to line them up would drift on all three, silently.
///
/// The caller that needs this is word spacing. ISO 32000-1:2008 §9.3.3
/// (`docs/spec/pdf.md:16970`) applies `Tw` to *"the single-byte character code
/// 32 … when using a simple font or a composite font that defines code 32 as a
/// single-byte code"* — so eligibility is a property of the **code**, not of
/// the font and not of the decoded character. The shaped paint path had only
/// the decoded character in hand and tested `char == ' '` against a
/// once-per-font flag, which is wrong in both directions on a font whose
/// codespace mixes one- and two-byte ranges.
pub(crate) fn decode_text_with_origins(
    bytes: &[u8],
    font: Option<&FontInfo>,
    policy: DecodePolicy,
) -> (String, Vec<CharOrigin>) {
    // Origin of each char of `raw_result`, filled in step with it.
    let mut raw_origins: Vec<CharOrigin> = Vec::new();
    let origin = |code: u32, width: usize, index: usize| CharOrigin { code, width, index };
    let raw_result = if let Some(font) = font {
        let mut result = String::new();
        // Use pre-computed lookup table for performance if it's a simple font
        if font.subtype != "Type0" {
            // Each byte decoded as it is first shown: a font shows a few of
            // its 256 codes.
            for (index, &byte) in bytes.iter().enumerate() {
                let c = font.byte_char(byte);
                if c != '\0' {
                    result.push(c);
                    raw_origins.push(origin(byte as u32, 1, index));
                } else {
                    // Fallback: multi-char mapping or unmapped byte
                    let char_str = resolve_char(font, byte as u32, policy);
                    if char_str != "\u{FFFD}" || policy.preserve_unmapped {
                        result.push_str(&char_str);
                        raw_origins.extend(char_str.chars().map(|_| origin(byte as u32, 1, index)));
                    }
                }
            }
        } else if font_has_utf8_cmap(font) {
            // Type0 font whose /Encoding is an embedded CMap with a UTF-8
            // (variable-width) codespace — e.g. `Uni-Utf8-H` (pdf.js
            // some files) and the Adobe predefined `Uni*-UTF8-H` family.
            // Codes are 1–4 bytes segmented by UTF-8 lead-byte rules, which
            // exceed the u16 of `TextCharIter`. Segment into u32 codes and
            // resolve via the (present) ToUnicode CMap, which is keyed by
            // the same multi-byte codes. Isolated to UTF-8-CMap fonts: every
            // other font keeps the path below unchanged.
            let mut at = 0usize;
            for (index, code) in utf8_codes(bytes).enumerate() {
                let width = match bytes[at] {
                    0x00..=0x7F => 1,
                    0xC0..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF7 => 4,
                    _ => 1,
                }
                .min(bytes.len() - at);
                at += width;
                let char_str = resolve_char(font, code, policy);
                if char_str != "\u{FFFD}" || policy.preserve_unmapped {
                    result.push_str(&char_str);
                    raw_origins.extend(char_str.chars().map(|_| origin(code, width, index)));
                }
            }
        } else {
            // Complex font: use unified iterator for robust multi-byte decoding
            for (index, (char_code, width)) in TextCharIter::new(bytes, Some(font)).enumerate() {
                let char_str = resolve_char(font, char_code, policy);

                if char_str != "\u{FFFD}" || policy.preserve_unmapped {
                    result.push_str(&char_str);
                    raw_origins.extend(char_str.chars().map(|_| origin(char_code, width, index)));
                }
            }
        }
        result
    } else {
        // No font - fallback to Latin-1 (ISO 8859-1) encoding
        // Per PDF Spec ISO 32000-1:2008, Section 9.6.6, Latin-1 maps bytes 0x00-0xFF
        // directly to Unicode code points U+0000-U+00FF
        log::warn!(
            "⚠️  No font provided for {} bytes, using Latin-1 fallback (PDF spec compliant)",
            bytes.len()
        );
        raw_origins.extend(
            bytes
                .iter()
                .enumerate()
                .map(|(index, &b)| origin(b as u32, 1, index)),
        );
        bytes.iter().map(|&b| char::from(b)).collect()
    };

    // Filter control characters from failed encoding resolution
    // Keep: \t (0x09), \n (0x0A), \r (0x0D), and all printable chars (>= 0x20)
    let mut filtered = String::with_capacity(raw_result.len());
    let mut origins: Vec<CharOrigin> = Vec::with_capacity(raw_origins.len());
    // `raw_origins` is one entry per char of `raw_result` by construction
    // above; zip rather than index so a future arm that forgets to push
    // truncates visibly here instead of misaligning the tail.
    debug_assert_eq!(
        raw_result.chars().count(),
        raw_origins.len(),
        "every decoded char must carry the code it came from"
    );
    for (c, origin) in raw_result.chars().zip(raw_origins) {
        if c < '\x20' && c != '\t' && c != '\n' && c != '\r' {
            continue;
        }
        if policy.decompose_ligatures {
            if let Some(components) = crate::text::ligature_processor::get_ligature_components(c) {
                filtered.push_str(components);
                // A decomposed ligature is several chars from one code.
                origins.extend(components.chars().map(|_| origin));
                continue;
            }
        }
        filtered.push(c);
        origins.push(origin);
    }
    (filtered, origins)
}

#[cfg(test)]
#[path = "_tests/unicode_decode__tests.rs"]
mod tests;
