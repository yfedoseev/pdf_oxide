//! Bundled fallback fonts.
//!
//! These TTFs ship inside the pdf_oxide binary so that markdown / DOCX /
//! PPTX → PDF rendering paths can fall back to a Unicode-capable face when
//! the requested text contains characters absent from the standard 14 PDF
//! fonts (Greek, Latin Extended, Cyrillic, etc.). The fonts are subset on
//! emit, so the cost in the output PDF is just the glyphs actually used.
//!
//! License: DejaVu Sans is distributed under a BSD-style license that
//! permits redistribution; see `src/fonts/assets/LICENSE-DejaVu`.
//!
//! Binary size impact when this module is included:
//!   DejaVu Sans Regular  → 760 KB
//!   DejaVu Sans Bold     → 709 KB

/// DejaVu Sans Regular — covers Latin (incl. Extended-A/B), Greek, Cyrillic,
/// Vietnamese, IPA, common math symbols, and many punctuation/typographic
/// characters that the standard 14 PDF fonts (WinAnsiEncoding) lack.
pub const DEJAVU_SANS: &[u8] = include_bytes!("assets/DejaVuSans.ttf");

/// DejaVu Sans Bold — same Unicode coverage as `DEJAVU_SANS`, bold weight.
pub const DEJAVU_SANS_BOLD: &[u8] = include_bytes!("assets/DejaVuSans-Bold.ttf");

/// Quick check: does the string contain any character that the standard
/// 14 PDF fonts (WinAnsiEncoding) cannot render? If yes, the rendering
/// path should embed [`DEJAVU_SANS`] for those runs.
///
/// We treat math-alphanumeric symbols as renderable because the writer
/// normalizes them to plain Latin/Greek before encoding.
pub fn needs_unicode_font(s: &str) -> bool {
    s.chars().any(|c| {
        let cp = c as u32;
        let normalized = super::encoding::math_alphanumeric_base(cp).unwrap_or(cp);
        super::encoding::unicode_to_winansi(normalized).is_none()
    })
}

#[cfg(test)]
#[path = "_tests/bundled__tests.rs"]
mod tests;
