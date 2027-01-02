//! Font scrubbing for destructive redaction (T9 — completes
//! guarantee G2: no width/shift side channel).
//!
//! Removing the glyph *shows* (text_prune) is not enough. Bland et al.
//! (PETS 2023) reconstruct redacted words from a font's `/Widths`
//! array, `/MissingWidth` and `/ToUnicode` CMap even after the visible
//! glyphs are gone: a per-code advance or a code→Unicode mapping that
//! exists *only* for a redacted glyph still leaks it.
//!
//! So for every glyph code that was removed and is **not** used by any
//! surviving run, this module (feature plan §4 / G2):
//!
//! - resets its `/Widths` entry to `/MissingWidth` (erasing the
//!   per-glyph advance fingerprint), and
//! - drops its `/ToUnicode` mapping.
//!
//! Codes still used by surviving text keep their width and mapping (we
//! must not break visible glyphs). This is the pure transform over an
//! abstract per-font model so the security-critical logic is
//! exhaustively unit-testable in isolation. It performs no I/O.
//!
//! A save of a redacted document does not use it: with the entries of a font
//! for a whole alphabet, the ones reset here are the ones that were redacted.
//! The editor writes what is still shown instead, and nothing else.

use std::collections::{BTreeMap, BTreeSet};

/// One font's redaction-relevant state. `widths[i]` is the advance for
/// glyph code `first_char + i` (PDF `/Widths` semantics); codes outside
/// `first_char .. first_char + widths.len()` use `missing_width`.
#[derive(Debug, Clone, PartialEq)]
pub struct FontScrubInput {
    /// `/FirstChar` — code of `widths[0]`.
    pub first_char: u32,
    /// `/Widths` array (advances, glyph-space /1000 units as stored).
    pub widths: Vec<f32>,
    /// `/MissingWidth` (default `0.0`) — the neutral advance a scrubbed
    /// code is reset to so it no longer fingerprints the removed glyph.
    pub missing_width: f32,
    /// `/ToUnicode` mappings: glyph code → UTF-8 text.
    pub to_unicode: BTreeMap<u32, String>,
    /// Glyph codes removed by text pruning (this resource).
    pub removed_codes: BTreeSet<u32>,
    /// Glyph codes still used by at least one *surviving* run.
    pub surviving_codes: BTreeSet<u32>,
}

/// The scrubbed font metrics.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FontScrubResult {
    /// `/Widths` with redaction-only codes reset to `missing_width`.
    pub widths: Vec<f32>,
    /// `/ToUnicode` with redaction-only mappings dropped.
    pub to_unicode: BTreeMap<u32, String>,
    /// Distinct codes actually scrubbed (removed and not surviving).
    pub codes_scrubbed: usize,
}

/// A code is *redaction-only* — safe to scrub — iff it was removed and
/// no surviving run still uses it.
fn is_redaction_only(code: u32, input: &FontScrubInput) -> bool {
    input.removed_codes.contains(&code) && !input.surviving_codes.contains(&code)
}

/// Scrub one font: reset redaction-only `/Widths` entries to
/// `/MissingWidth` and drop their `/ToUnicode` mappings. Codes still
/// used by surviving text are left untouched (must not break visible
/// glyphs — G2 conservative on the *surviving* side).
pub fn scrub_font(input: &FontScrubInput) -> FontScrubResult {
    let mut scrubbed: BTreeSet<u32> = BTreeSet::new();

    let mut widths = input.widths.clone();
    for (i, w) in widths.iter_mut().enumerate() {
        let code = input.first_char + i as u32;
        if is_redaction_only(code, input) {
            *w = input.missing_width;
            scrubbed.insert(code);
        }
    }

    let mut to_unicode = BTreeMap::new();
    for (&code, text) in &input.to_unicode {
        if is_redaction_only(code, input) {
            scrubbed.insert(code);
        } else {
            to_unicode.insert(code, text.clone());
        }
    }

    FontScrubResult {
        widths,
        to_unicode,
        codes_scrubbed: scrubbed.len(),
    }
}

#[cfg(test)]
#[path = "_tests/font_scrub__tests.rs"]
mod tests;
