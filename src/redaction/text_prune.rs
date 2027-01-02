//! Text-run pruning for destructive redaction (T5 — guarantees
//! G1 "no recoverable text" and G2 "no width/shift side channel").
//!
//! A `Tj`/`TJ`/`'`/`"` show is a sequence of glyphs. To redact text we
//! must (feature plan §4.3):
//!
//! 1. Drop **every** glyph whose box touches a redaction region — the
//!    conservative "any overlap ⇒ remove" rule (never under-redact).
//! 2. Re-emit each maximal run of *surviving* glyphs with a **fresh
//!    absolute** text matrix and **no inter-glyph offsets**. Discarding
//!    the original `TJ` deltas is what kills the Bland et al. (PETS 2023)
//!    width/shift side channel: a positional delta can otherwise encode
//!    the count/advance of removed neighbours (G2).
//! 3. Record the removed glyph codes so `font_scrub` can strip their
//!    `/Widths` / `/ToUnicode` entries later.
//!
//! This module owns *only* that pure segmentation algorithm. Extracting
//! real per-glyph boxes from a content stream (sharing the metric path
//! with `extractors::text`) and re-serializing is the integration step
//! (plan T4/T11); here the input is the abstract [`Glyph`] so the
//! security-critical logic is exhaustively unit-testable in isolation and
//! cannot itself under-redact (it makes no I/O and is not yet wired in).

use std::collections::HashSet;

use super::region::RegionSet;
use crate::content::graphics_state::Matrix;
use crate::geometry::Rect;

/// One shown glyph, already mapped to page space by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct Glyph {
    /// Encoded bytes of this glyph within its show string (for re-emit).
    pub bytes: Vec<u8>,
    /// Page-space box (ink ∪ advance) used for the overlap test.
    pub bbox: Rect,
    /// Absolute text-rendering matrix `[a,b,c,d,e,f]` at this glyph — the
    /// `Tm` to emit when a surviving run *starts* here (absolute
    /// re-anchoring, G2).
    pub render_matrix: [f32; 6],
    /// `(resource_id, glyph_code)` — recorded into the removed set when
    /// this glyph is pruned, so fonts can be scrubbed (G2).
    pub code: (u32, u32),
}

/// A surviving run, re-anchored absolutely with no inter-glyph offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct PrunedRun {
    /// Absolute text matrix to emit (`Tm`) before this run's bytes.
    pub anchor: [f32; 6],
    /// Concatenated surviving glyph bytes (emit as a single `Tj`, no
    /// `TJ` deltas — kills the width/shift side channel).
    pub bytes: Vec<u8>,
}

/// Result of pruning one show.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextPruneResult {
    /// Surviving runs in document order. Empty ⇒ the whole show was
    /// inside a region and is emitted as nothing (no compensating
    /// offset).
    pub runs: Vec<PrunedRun>,
    /// Distinct `(resource_id, glyph_code)` pairs removed (deduped, in
    /// first-seen order) for `font_scrub`.
    pub removed_codes: Vec<(u32, u32)>,
    /// Total glyphs physically removed.
    pub glyphs_removed: usize,
}

/// Prune one glyph sequence against the page's regions.
///
/// Conservative (feature plan §4.3 / §9 risk 6): a glyph is removed if
/// its box intersects *any* edge-padded region — never "only if the
/// centre is inside". Surviving glyphs are grouped into maximal runs,
/// each re-anchored at its first glyph's absolute `render_matrix`; the
/// original inter-glyph spacing is intentionally discarded so no
/// positional delta can encode a removed glyph (G2).
pub fn prune_run(glyphs: &[Glyph], regions: &RegionSet, min_padding: f32) -> TextPruneResult {
    let mut pruning = Pruning::new(regions, min_padding);
    for glyph in glyphs {
        if pruning.reaches(&glyph.bbox, None) {
            pruning.remove(glyph.code);
        } else {
            let [a, b, c, d, e, f] = glyph.render_matrix;
            pruning.keep(&glyph.bytes, &Matrix { a, b, c, d, e, f });
        }
    }
    pruning.finish()
}

/// [`prune_run`], glyph by glyph: what is kept of a show that may be as long as
/// the file is grows only with its bytes.
pub(super) struct Pruning<'a> {
    regions: &'a RegionSet,
    min_padding: f32,
    result: TextPruneResult,
    /// The run the next glyph kept goes on with.
    run: Option<PrunedRun>,
    seen_codes: HashSet<(u32, u32)>,
    /// How many runs are kept; what comes after them is dropped.
    most_runs: usize,
    is_cut: bool,
}

impl<'a> Pruning<'a> {
    pub(super) fn new(regions: &'a RegionSet, min_padding: f32) -> Self {
        Self {
            regions,
            min_padding,
            result: TextPruneResult::default(),
            run: None,
            seen_codes: HashSet::new(),
            most_runs: usize::MAX,
            is_cut: false,
        }
    }

    /// Keep no more than `runs`.
    pub(super) fn at_most(self, runs: usize) -> Self {
        Self {
            most_runs: runs,
            ..self
        }
    }

    /// Whether what is kept falls into more runs than are kept: it is not whole.
    pub(super) fn is_cut(&self) -> bool {
        self.is_cut
    }

    /// Whether a glyph in `bbox` touches a region; `on_its_line` is the part of it that
    /// a line of text is held against, where that is not all. A box that is not finite
    /// cannot be placed against one, so it is taken to touch.
    pub(super) fn reaches(&self, bbox: &Rect, on_its_line: Option<&Rect>) -> bool {
        let is_finite = [bbox.x, bbox.y, bbox.width, bbox.height]
            .iter()
            .all(|v| v.is_finite());
        !is_finite
            || match on_its_line {
                Some(part) => self.regions.any_takes_glyph(bbox, part, self.min_padding),
                None => self.regions.any_intersects(bbox, self.min_padding),
            }
    }

    /// Ends the run: what is kept next has a place of its own.
    pub(super) fn begin_string(&mut self) {
        let Some(run) = self.run.take() else {
            return;
        };
        if self.result.runs.len() < self.most_runs {
            self.result.runs.push(run);
        } else {
            self.is_cut = true;
        }
    }

    pub(super) fn remove(&mut self, code: (u32, u32)) {
        self.begin_string();
        self.result.glyphs_removed += 1;
        if self.seen_codes.insert(code) {
            self.result.removed_codes.push(code);
        }
    }

    /// Keeps a glyph of these bytes, at `at` if it begins a run.
    pub(super) fn keep(&mut self, bytes: &[u8], at: &Matrix) {
        let run = self.run.get_or_insert_with(|| PrunedRun {
            anchor: [at.a, at.b, at.c, at.d, at.e, at.f],
            bytes: Vec::new(),
        });
        run.bytes.extend_from_slice(bytes);
    }

    pub(super) fn finish(mut self) -> TextPruneResult {
        self.end();
        self.result
    }

    /// Nothing comes after: what is kept is complete, or [cut](Self::is_cut).
    pub(super) fn end(&mut self) {
        self.begin_string();
    }
}

#[cfg(test)]
#[path = "_tests/text_prune__tests.rs"]
mod tests;
