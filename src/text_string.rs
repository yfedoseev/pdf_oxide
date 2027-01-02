//! Text strings (ISO 32000-1:2008 §7.9.2.2): the one decoder.
//!
//! A text string is UTF-16BE behind the byte-order mark `FE FF`, or
//! PDFDocEncoding (Annex D.3); PDF 2.0 adds UTF-8 behind `EF BB BF`
//! (ISO 32000-2 §7.9.2.2.1). Annotation contents, field names and values,
//! bookmark titles, document information, file names and structure text all
//! use it, and each reader of one used to carry its own copy of this — some
//! with the UTF-16LE mark, some with a UTF-8 guess, some with `from_utf8_lossy`
//! and none at all.

use crate::fonts::font_dict::pdfdoc_encoding_lookup;

/// Decode a text string.
///
/// * `FE FF` — UTF-16BE. An unpaired surrogate becomes U+FFFD. Language
///   escapes — "an escape sequence … delimited by the escape character
///   (U+001B)" marking a language and country code (§7.9.2.2) — are removed.
/// * `EF BB BF` — UTF-8 (PDF 2.0).
/// * `FF FE` — UTF-16LE. Not a text string encoding, but written by enough
///   producers to read (pdf.js reads it too).
/// * Anything else is PDFDocEncoding (Annex D, Table D.2), as §7.9.2.2 says
///   and pdf.js reads it. Bytes that happen to be valid UTF-8 are not read as
///   UTF-8: PDFDocEncoding text such as `É…` (`C9 83`) is valid UTF-8 for an
///   unrelated character, and this crate's own writer stores Latin-1 text in
///   PDFDocEncoding.
pub fn decode_text_string(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        strip_language_escapes(String::from_utf16_lossy(&units))
    } else if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8_lossy(rest).into_owned()
    } else if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        strip_language_escapes(String::from_utf16_lossy(&units))
    } else {
        bytes
            .iter()
            .filter_map(|&b| pdfdoc_encoding_lookup(b))
            .collect()
    }
}

/// The text string `bytes` decoded, `None` when `allowance` has no room for it.
pub(crate) fn decode_within(bytes: &[u8], allowance: &crate::limits::Allowance) -> Option<String> {
    if !allowance.take(bytes.len()) {
        return None;
    }
    let text = decode_text_string(bytes);
    allowance
        .take(text.len().saturating_sub(bytes.len()))
        .then_some(text)
}

/// Remove `ESC … ESC` language escapes from decoded UTF-16 text.
fn strip_language_escapes(s: String) -> String {
    if !s.contains('\u{1B}') {
        return s;
    }
    let mut out = String::with_capacity(s.len());
    let mut in_escape = false;
    for c in s.chars() {
        if c == '\u{1B}' {
            in_escape = !in_escape;
        } else if !in_escape {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
#[path = "_tests/text_string__tests.rs"]
mod tests;
