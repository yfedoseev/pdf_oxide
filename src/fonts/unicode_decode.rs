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
    std::borrow::Cow::Owned(unmapped_code_text(code))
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
mod tests {
    use super::*;

    /// A legacy mixed-width CMap is segmented by lead byte: one byte below
    /// 0x81, two from 0x81.
    #[test]
    fn test_legacy_cmap_codes_are_segmented_by_lead_byte() {
        let mut font = utf8_cmap_font();
        font.encoding = crate::fonts::Encoding::Standard("GBK-EUC-H".to_string());
        let codes: Vec<(u32, usize)> =
            TextCharIter::new(&[0xD5, 0xFD, 0x31, 0x32, 0x33], Some(&font)).collect();
        assert_eq!(codes, vec![(0xD5FD, 2), (0x31, 1), (0x32, 1), (0x33, 1)]);
        font.encoding = crate::fonts::Encoding::Standard("ETen-B5-H".to_string());
        let codes: Vec<(u32, usize)> =
            TextCharIter::new(&[0x41, 0xA4, 0x40], Some(&font)).collect();
        assert_eq!(codes, vec![(0x41, 1), (0xA440, 2)]);
    }

    /// A predefined CMap's codespace (§9.7.6.2) segments the string, codes
    /// of four bytes included: GBK2K-H has one-, two- and four-byte codes.
    #[test]
    fn test_predefined_cmap_codespace_segments_four_byte_codes() {
        let mut font = utf8_cmap_font();
        font.encoding = crate::fonts::Encoding::Standard("GBK2K-H".to_string());
        font.encoding_cmap = crate::fonts::predefined_cmap::predefined_cmap("GBK2K-H");
        let codes: Vec<(u32, usize)> =
            TextCharIter::new(&[0x41, 0x81, 0x30, 0x84, 0x36, 0xB0, 0xA1], Some(&font)).collect();
        assert_eq!(codes, vec![(0x41, 1), (0x8130_8436, 4), (0xB0A1, 2)]);
    }
    /// The subset tag is six uppercase letters and `+` (§9.6.4); anything
    /// else is part of the name.
    #[test]
    fn test_strip_subset_tag_removes_only_a_six_letter_tag() {
        assert_eq!(strip_subset_tag("GBKQRS+SerifText-Regular"), "SerifText-Regular");
        assert_eq!(strip_subset_tag("ABCDEF+FangSong_GB2312"), "FangSong_GB2312");
        assert_eq!(strip_subset_tag("GBK+Song"), "GBK+Song");
        assert_eq!(strip_subset_tag("abcdef+Times"), "abcdef+Times");
        assert_eq!(strip_subset_tag("ABCDEF+"), "ABCDEF+");
        assert_eq!(strip_subset_tag("Times-Roman"), "Times-Roman");
    }

    #[test]
    fn test_gb_codepage_is_read_from_the_name_after_the_tag() {
        let mut font = utf8_cmap_font();
        font.subtype = "Type1".to_string();
        font.base_font = "GBKQRS+SerifText-Regular".to_string();
        assert!(!name_declares_gb_codepage(&font), "a random tag spelling GBK");
        font.base_font = "ABCDEF+FangSong_GB2312".to_string();
        assert!(name_declares_gb_codepage(&font), "GB2312 after the tag");
        font.base_font = "SimSun-GBK".to_string();
        assert!(name_declares_gb_codepage(&font), "untagged GBK name");
    }

    use crate::fonts::{CIDToGIDMap, Encoding, FontInfo, VerticalMetrics};
    use std::collections::HashMap;

    fn utf8_cmap_font() -> FontInfo {
        FontInfo {
            base_font: "TestUtf8CMap".to_string(),
            subtype: "Type0".to_string(),
            encoding: Encoding::Standard("UniFull-UTF8-H".to_string()),
            to_unicode: None,
            font_weight: None,
            flags: None,
            stem_v: None,
            ascent: crate::model::text::DEFAULT_ASCENT_EM,
            declared_ascent: None,
            declared_descent: None,
            descent: crate::model::text::DEFAULT_DESCENT_EM,
            embedded_font_data: None,
            truetype_cmap: std::sync::OnceLock::new(),
            embedded_glyph_names: std::sync::OnceLock::new(),
            cid_unicode_guessed: std::sync::OnceLock::new(),
            load_warnings: Vec::new(),
            cid_codes_are_glyph_ids: std::sync::OnceLock::new(),
            cid_font_described: false,
            names_font_program: false,
            is_truetype_font: false,
            widths: None,
            first_char: None,
            last_char: None,
            font_matrix_a: 0.001,
            type3_em: None,
            default_width: 1000.0,
            cid_to_gid_map: Some(CIDToGIDMap::Identity),
            cid_system_info: None,
            cid_font_type: Some("CIDFontType2".to_string()),
            cid_widths: None,
            cid_default_width: 1000.0,
            has_explicit_dw: false,
            cff_gid_map: None,
            cff_cid_to_gid: None,
            encoding_cmap: None,
            multi_char_map: HashMap::new(),
            byte_to_char_table: std::sync::OnceLock::new(),
            glyph_tables: Default::default(),
            type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
            byte_to_width_table: std::sync::OnceLock::new(),
            weight_memo: std::sync::OnceLock::new(),
            italic_memo: std::sync::OnceLock::new(),
            std14_memo: std::sync::OnceLock::new(),
            name_flags_memo: std::sync::OnceLock::new(),
            space_width_memo: std::sync::OnceLock::new(),
            diff_glyph_names: HashMap::new(),
            base_encoding: None,
            wmode: 0,
            cid_vertical_metrics: None,
            cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
            cjk_substitution: None,
            missing_width: None,
        }
    }

    /// A simple font's codes are numbered one byte each, as its decode
    /// numbers them, whatever its name says about a two-byte codepage.
    #[test]
    fn test_a_simple_fonts_codes_are_one_byte_each() {
        let mut font = utf8_cmap_font();
        font.subtype = "TrueType".to_string();
        font.base_font = "SimSun-GBK".to_string();
        font.cid_to_gid_map = None;
        font.cid_font_type = None;
        assert_eq!(
            codes_as_decoded(&[0x81, 0x40, 0x20], &font),
            vec![(0x81, 1), (0x40, 1), (0x20, 1)]
        );
    }

    /// A code that decodes to several characters gives each of them its own
    /// position among the codes, so a consumer can count the code once; the
    /// same code written twice gives two positions.
    #[test]
    fn test_each_char_carries_the_position_of_the_code_it_came_from() {
        let mut font = utf8_cmap_font();
        font.subtype = "TrueType".to_string();
        font.cid_to_gid_map = None;
        font.cid_font_type = None;
        font.encoding = Encoding::Custom(HashMap::from([(0xDE, '\u{FB01}'), (0x61, 'a')]));
        let (text, origins) = decode_text_with_origins(
            &[0xDE, 0x61, 0x61],
            Some(&font),
            DecodePolicy {
                preserve_unmapped: false,
                decompose_ligatures: true,
                question_mark_for_invalid: false,
            },
        );
        assert_eq!(text, "fiaa");
        let positions: Vec<(u32, usize, usize)> =
            origins.iter().map(|o| (o.code, o.width, o.index)).collect();
        assert_eq!(positions, vec![(0xDE, 1, 0), (0xDE, 1, 0), (0x61, 1, 1), (0x61, 1, 2)]);
    }

    /// A final byte cut short under a two-byte codespace is an invalid code,
    /// not code 0xFFFF, which a `/ToUnicode` may map to a character.
    #[test]
    fn test_a_dangling_byte_under_two_byte_codes_is_no_code_ffff() {
        let mut font = utf8_cmap_font();
        font.encoding = Encoding::Identity;
        let codes: Vec<(u32, usize)> =
            TextCharIter::new(&[0x00, 0x41, 0xFF], Some(&font)).collect();
        assert_eq!(codes, vec![(0x0041, 2), (INVALID_CODE, 1)]);
        let whole: Vec<(u32, usize)> = TextCharIter::new(&[0xFF, 0xFF], Some(&font)).collect();
        assert_eq!(whole, vec![(0xFFFF, 2)], "a whole 0xFFFF is a code");
    }

    /// Under a mixed-width codespace, a lead byte the string ends after is
    /// an invalid code, not the one-byte code its byte spells.
    #[test]
    fn test_a_code_cut_short_under_a_mixed_codespace_is_an_invalid_code() {
        let mut font = utf8_cmap_font();
        font.encoding = Encoding::Standard("Sample-H".to_string());
        font.encoding_cmap = Some(std::sync::Arc::new(crate::fonts::cmap::parse_cid_cmap(
            b"2 begincodespacerange <00> <7F> <8140> <9FFC> endcodespacerange",
        )));
        let codes: Vec<(u32, usize)> = TextCharIter::new(&[0x41, 0x81], Some(&font)).collect();
        assert_eq!(codes, vec![(0x41, 1), (INVALID_CODE, 1)]);
        let whole: Vec<(u32, usize)> = TextCharIter::new(&[0x81, 0x40], Some(&font)).collect();
        assert_eq!(whole, vec![(0x8140, 2)]);
    }

    /// Under a UTF-8 CMap, a sequence the string cuts short and a code of
    /// three bytes are both `INVALID_CODE` for widths, never the lead byte
    /// or 0xFFFF, which are codes of their own.
    #[test]
    fn test_a_utf8_code_cut_short_or_wider_than_two_bytes_is_no_short_code() {
        let font = utf8_cmap_font();
        let cut: Vec<(u32, usize)> = TextCharIter::new(&[0x41, 0xE4, 0xB8], Some(&font)).collect();
        assert_eq!(cut, vec![(0x41, 1), (INVALID_CODE, 2)]);
        let lead: Vec<(u32, usize)> = TextCharIter::new(&[0xC3], Some(&font)).collect();
        assert_eq!(lead, vec![(INVALID_CODE, 1)]);
        let three: Vec<(u32, usize)> =
            TextCharIter::new(&[0xE4, 0xB8, 0xAD], Some(&font)).collect();
        assert_eq!(three, vec![(INVALID_CODE, 3)]);
    }

    /// UTF-8-CMap codes are lead-byte-width segmented; an invalid lead byte
    /// consumes exactly one byte, and a truncated tail clamps rather than
    /// stalling the scan.
    #[test]
    fn utf8_codes_segments_by_lead_byte_width() {
        let bytes = [
            0x41, // 1-byte
            0xC3, 0xA9, // 2-byte
            0xE4, 0xB8, 0xAD, // 3-byte
            0xF0, 0x9F, 0x98, 0x80, // 4-byte
            0x80, // invalid lead: one byte
            0xE4, 0xB8, // truncated 3-byte tail: clamps to the 2 bytes left
        ];
        let codes: Vec<u32> = utf8_codes(&bytes).collect();
        assert_eq!(codes, vec![0x41, 0xC3A9, 0xE4B8AD, 0xF09F_9880, 0x80, 0xE4B8]);
    }

    /// The rasterizer's parallel CID/width arrays must be built from the same
    /// segmentation the decode uses: for a UTF-8 codespace CMap that is
    /// variable-width, not `TextCharIter`'s fixed grouping.
    #[test]
    fn char_codes_with_widths_uses_decode_segmentation_for_utf8_cmaps() {
        let font = utf8_cmap_font();
        assert!(font_has_utf8_cmap(&font), "fixture font must select the UTF-8 route");
        let bytes = [0x41, 0xC3, 0xA9, 0xE4, 0xB8, 0xAD];
        assert_eq!(
            char_codes_with_widths(&bytes, &font),
            vec![(0x41, 1), (0xC3A9, 2), (0xE4B8AD, 3)]
        );
    }

    /// A control code the font maps to nothing is no text; tab and printable
    /// codes fall back to themselves.
    #[test]
    fn test_unmapped_control_code_is_no_text() {
        for code in [0x00u32, 0x0A, 0x0D, 0x1F, 0x7F] {
            assert_eq!(unmapped_code_text(code), "", "{code:#04x}");
        }
        assert_eq!(unmapped_code_text(0x09), "\t");
        assert_eq!(unmapped_code_text(0x41), "A");
        assert_eq!(unmapped_code_text(0x20AC), "\u{20AC}");
    }

    /// `fallback_char_to_unicode` is the identity on every valid scalar value.
    ///
    /// It carried 100 explicit arms — roughly 160 lines — every one of which
    /// mapped a code to the character that code already *is*, computing what
    /// the fall-through computes. Verified mechanically across all 100 before
    /// deleting them: 100 arms, 100 identities, none differing.
    ///
    /// This is the test that makes the deletion safe. It is not red on the
    /// unfixed tree and should not be: a deletion's guarantee is that nothing
    /// moves, so the assertion is the invariant the arms were redundant with,
    /// and it holds equally before and after. Keeping it means a future arm
    /// that is *not* an identity has to justify itself against a failing test.
    ///
    /// **Two codes left the sample when the noncharacter fix landed** — 0xFFFF and 0x10FFFF,
    /// both noncharacters, both previously asserted here to decode to
    /// themselves. They are the defect this test used to pin, and they are now
    /// pinned the other way by
    /// `test_a_noncharacter_code_does_not_reach_output`. The scalar range's
    /// upper end is covered by U+10FFFD instead, which is the highest scalar
    /// that is not a noncharacter.
    #[test]
    fn test_fallback_is_the_identity_on_every_valid_scalar() {
        // Every code the arms covered, plus the boundaries of each range the
        // fall-through distinguishes.
        let sample = (0x20u32..=0x7E)
            .chain(0xA0..=0x2FF)
            .chain(0x2000..=0x20CF)
            .chain([0xD7FF, 0xE000, 0xF8FF, 0xFFFD, 0x10000, 0x10FFFD]);
        for code in sample {
            let Some(expected) = char::from_u32(code) else {
                continue;
            };
            assert_eq!(
                fallback_char_to_unicode(code),
                expected.to_string(),
                "U+{code:04X} must decode to itself"
            );
        }
    }

    /// A Unicode noncharacter must not reach output.
    ///
    /// `char::from_u32` returns `Some` for all 66 of them — Rust's `char` is a
    /// scalar value, which excludes surrogates and anything above U+10FFFF and
    /// nothing else — so before the guard they decoded to themselves and were
    /// emitted as ordinary text. XML 1.0's `Char` production excludes them from
    /// character data, so **one of them makes the whole `.html` surface
    /// unparseable by any conforming XML reader**: the damage is to the
    /// document, not to the glyph.
    ///
    /// The three shapes the range takes are all covered: the contiguous
    /// Arabic-presentation run, the two at the top of the BMP, and the pair at
    /// the top of each of the 16 supplementary planes.
    #[test]
    fn test_a_noncharacter_code_does_not_reach_output() {
        let cases = [
            (0xFDD0u32, "first of the contiguous run"),
            (0xFDEF, "last of the contiguous run"),
            (0xFFFE, "BMP, byte-order-mark reverse"),
            (0xFFFF, "BMP, the reported one"),
            (0x1FFFE, "plane 1"),
            (0x1FFFF, "plane 1"),
            (0x10FFFE, "plane 16, the last two scalars"),
            (0x10FFFF, "plane 16, the last two scalars"),
        ];
        for (code, label) in cases {
            assert!(
                char::from_u32(code).is_some(),
                "premise: U+{code:04X} IS a scalar value, which is why it got \
                 this far ({label})"
            );
            assert_eq!(
                fallback_char_to_unicode(code),
                "?",
                "U+{code:04X} is a Unicode noncharacter and must not be emitted \
                 as text ({label})"
            );
        }
    }

    /// The counter-case. U+FFFD REPLACEMENT CHARACTER sits next to the
    /// noncharacters numerically and is the opposite of one: assigned,
    /// interchangeable, and the character this crate emits to *say* a code was
    /// unmappable. A predicate written as a range rather than as the two
    /// Unicode rules would swallow it and erase that distinction.
    #[test]
    fn test_the_replacement_character_is_still_allowed() {
        for code in [0xFFFCu32, 0xFFFD] {
            assert_eq!(
                fallback_char_to_unicode(code),
                char::from_u32(code).unwrap().to_string(),
                "U+{code:04X} is an assigned character, not a noncharacter"
            );
        }
    }

    /// The surrogate range is not a scalar value, so there is no character to
    /// return. §7.9.2.2 encodes text as UTF-16BE, where a lone surrogate is
    /// malformed; the fall-through answers "?" rather than inventing one.
    #[test]
    fn test_lone_surrogate_has_no_character() {
        for code in [0xD800u32, 0xDBFF, 0xDC00, 0xDFFF] {
            assert_eq!(
                fallback_char_to_unicode(code),
                "?",
                "U+{code:04X} is a surrogate and not a scalar value"
            );
        }
    }

    /// Above the Unicode maximum there is likewise nothing to return.
    #[test]
    fn test_code_past_the_unicode_maximum_has_no_character() {
        assert_eq!(fallback_char_to_unicode(0x110000), "?");
        assert_eq!(fallback_char_to_unicode(u32::MAX), "?");
    }

    /// The property the 100 deleted identity arms were redundant with.
    ///
    /// `fallback_char_to_unicode` carried 100 explicit arms — about 160 lines —
    /// each mapping a code to the character that code already is. All were
    /// verified identical to the fall-through and deleted in `5420d3b1`, and
    /// the comment left at the deletion site says this test pins the property.
    ///
    /// **It did not exist.** `grep -rn
    /// the_fallback_is_the_identity_on_every_valid_scalar` returned one hit —
    /// that comment. The deletion was correct; for a while its justification
    /// pointed at nothing. Same shape as a note claiming a defect is guarded by
    /// a test that does not cover it.
    ///
    /// It lives here, beside the tests that already call this function
    /// directly, rather than as an integration test. An integration fixture
    /// cannot reach it for most of the range: `resolve_char` calls the fallback
    /// only when `FontInfo::char_to_unicode` returns `None`, and a Type0 font
    /// resolves the interesting codes through CID-as-Unicode first. A fixture
    /// written that way passed with an arm deliberately broken — it never
    /// reached the code at all.
    ///
    /// The two exceptions are asserted, not assumed. A bare identity over the
    /// scalar range would be **false**: noncharacters are scalar values that
    /// Stopped emitting.
    #[test]
    fn test_the_fallback_is_the_identity_on_every_valid_scalar() {
        // Sample every plane's assigned space plus the populations the deleted
        // arms drew from: Latin, Latin-1, Greek, Cyrillic, Hebrew, punctuation,
        // currency, arrows, maths, symbols, CJK, fullwidth, and astral.
        let cases: [u32; 20] = [
            0x0041, 0x007A, 0x00C4, 0x00FF, 0x0141, 0x03A9, 0x0416, 0x05D0, 0x2013, 0x201C, 0x20AC,
            0x2192, 0x2211, 0x266B, 0x4E2D, 0xFF21, 0xE000, 0xF8FF, 0x1F600, 0x10FFFD,
        ];
        for code in cases {
            let expected = char::from_u32(code).expect("a valid scalar value");
            assert_eq!(
                fallback_char_to_unicode(code),
                expected.to_string(),
                "U+{code:04X} must decode to itself; 100 arms were deleted on \
                 that basis"
            );
        }
    }

    /// The first exception: a surrogate is not a scalar value, so the identity
    /// does not apply and the fallback says so.
    #[test]
    fn test_the_fallback_rejects_a_non_scalar() {
        for code in [0xD800u32, 0xDFFF, 0x110000, u32::MAX] {
            assert_eq!(
                fallback_char_to_unicode(code),
                "?",
                "U+{code:04X} is not a Unicode scalar value"
            );
        }
    }

    /// The second exception, and the one a bare identity test would get wrong:
    /// the 66 noncharacters *are* scalar values, and a fix stopped them
    /// reaching a caller.
    #[test]
    fn test_the_fallback_does_not_emit_a_noncharacter() {
        for code in [0xFFFE_u32, 0xFFFF, 0xFDD0, 0xFDEF, 0x1FFFE, 0x10FFFF] {
            assert!(
                char::from_u32(code).is_some() || code == 0xD800,
                "premise: U+{code:04X} is a scalar value, so only the \
                 noncharacter rule can exclude it"
            );
            assert_eq!(
                fallback_char_to_unicode(code),
                "?",
                "U+{code:04X} is a Unicode noncharacter and must not be \
                 emitted"
            );
        }
    }
}
