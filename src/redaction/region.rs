//! Geometric model for redaction regions (ISO 32000-1:2008 §12.5.6.23).
//!
//! A [`RedactionRegion`] is an axis-aligned (optionally rotated-quad) target
//! in PDF default user space. This module is *pure geometry*: it normalizes
//! coordinates, computes the conservative edge padding the spec's "remove
//! all traces" diligence requires, and answers intersection / containment
//! queries. Mapping marks (glyphs / images / paths) through the CTM and the
//! precise polygon classification live in `classify.rs`; keeping the region
//! model free of graphics-state concerns is the SRP boundary for an earlier report.
//!
//! Safety rule (feature plan §4.3 / §9 risk 6): over-redaction is acceptable,
//! **under-redaction is not**. Every primitive here errs toward "inside".

use crate::error::{Error, Result};
use crate::geometry::{Point, Rect};
use std::cell::Cell;

/// Default minimum edge padding, in points — the `0.5pt` floor that keeps an
/// anti-aliased glyph sliver from surviving at a region boundary
/// (feature plan §4.1).
pub const DEFAULT_EDGE_PADDING: f32 = 0.5;

/// Padding applied proportionally to region height (feature plan §4.1):
/// `epsilon = max(min_padding, PROPORTIONAL_PADDING * height)`.
const PROPORTIONAL_PADDING: f32 = 0.02;

/// A redaction target in PDF default user space (page coordinates, points).
///
/// `bbox` is always stored normalized so `x0 <= x1` and `y0 <= y1`. When the
/// source supplied `QuadPoints` (a possibly-rotated quadrilateral) the `quad`
/// is retained for precise classification and `bbox` becomes the
/// axis-aligned envelope of that quad.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RedactionRegion {
    /// Normalized axis-aligned bounding box `[x0, y0, x1, y1]`.
    pub bbox: [f32; 4],
    /// Optional rotated quad: four corners `[x0,y0, x1,y1, x2,y2, x3,y3]`.
    pub quad: Option<[f32; 8]>,
    /// Overlay fill colour (DeviceRGB, each component in `0.0..=1.0`).
    /// `None` mirrors an absent `/IC` entry (feature plan §4.2 / Table 192).
    pub fill: Option<[f32; 3]>,
    /// Along which axis what only touches the region is to stay.
    spares_beside: Option<Axis>,
}

/// An axis of the page's user space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Axis {
    X,
    Y,
}

impl RedactionRegion {
    /// Build a region from an axis-aligned rectangle.
    ///
    /// Corners may be given in any order; the stored `bbox` is normalized so
    /// `x0 <= x1` and `y0 <= y1`. A component that is no number stays one, so
    /// that the region is refused where it is applied, not made empty here.
    pub fn from_rect(x0: f32, y0: f32, x1: f32, y1: f32, fill: Option<[f32; 3]>) -> Self {
        let in_order = |a: f32, b: f32| if b < a { (b, a) } else { (a, b) };
        let ((x0, x1), (y0, y1)) = (in_order(x0, x1), in_order(y0, y1));
        Self {
            bbox: [x0, y0, x1, y1],
            quad: None,
            fill,
            spares_beside: None,
        }
    }

    /// Build a region from a `QuadPoints`-style quadrilateral.
    ///
    /// `quad` is `[x0,y0, x1,y1, x2,y2, x3,y3]`. The `bbox` is the
    /// axis-aligned envelope of the four corners.
    pub fn from_quad(quad: [f32; 8], fill: Option<[f32; 3]>) -> Self {
        let xs = [quad[0], quad[2], quad[4], quad[6]];
        let ys = [quad[1], quad[3], quad[5], quad[7]];
        let x0 = xs.iter().copied().fold(f32::INFINITY, f32::min);
        let x1 = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let y0 = ys.iter().copied().fold(f32::INFINITY, f32::min);
        let y1 = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        Self {
            bbox: [x0, y0, x1, y1],
            quad: Some(quad),
            fill,
            spares_beside: None,
        }
    }

    /// Width of the normalized bounding box.
    pub fn width(&self) -> f32 {
        self.bbox[2] - self.bbox[0]
    }

    /// Height of the normalized bounding box.
    pub fn height(&self) -> f32 {
        self.bbox[3] - self.bbox[1]
    }

    /// The bounding box as the canonical [`Rect`] (DRY: reuse geometry).
    pub fn rect(&self) -> Rect {
        Rect::from_points(self.bbox[0], self.bbox[1], self.bbox[2], self.bbox[3])
    }

    /// The region of a line of text along `line`, beside which other text may stand that is
    /// to stay: along the line it is not padded, and what only touches it there is outside.
    pub(crate) fn sparing_beside(mut self, line: Axis) -> Self {
        self.spares_beside = Some(line);
        self
    }

    /// Effective edge padding, `epsilon = max(min_padding, 0.02 * height)`.
    ///
    /// `min_padding` is the caller's `RedactionOptions::edge_padding`; a
    /// negative or non-finite value falls back to [`DEFAULT_EDGE_PADDING`].
    pub fn effective_padding(&self, min_padding: f32) -> f32 {
        let floor = if min_padding.is_finite() && min_padding >= 0.0 {
            min_padding
        } else {
            DEFAULT_EDGE_PADDING
        };
        floor.max(PROPORTIONAL_PADDING * self.height().abs())
    }

    /// The bounding box expanded by [`effective_padding`], as a [`Rect`].
    ///
    /// [`effective_padding`]: RedactionRegion::effective_padding
    pub fn padded_rect(&self, min_padding: f32) -> Rect {
        /// What the edges of two glyphs side by side differ by in rounding.
        const EDGE_ROUNDING: f32 = 0.02;
        let e = self.effective_padding(min_padding);
        let along = |line: Axis, length: f32| match self.spares_beside {
            Some(spared) if spared == line => -EDGE_ROUNDING.min(length / 4.0),
            _ => e,
        };
        let (x, y) = (along(Axis::X, self.width()), along(Axis::Y, self.height()));
        Rect::from_points(self.bbox[0] - x, self.bbox[1] - y, self.bbox[2] + x, self.bbox[3] + y)
    }

    /// Whether every number of the region, padded, is finite. One that is not
    /// compares as outside of everything: the region would remove nothing.
    pub(crate) fn is_finite(&self, min_padding: f32) -> bool {
        let padded = self.padded_rect(min_padding);
        [padded.x, padded.y, padded.width, padded.height]
            .iter()
            .chain(self.quad.iter().flatten())
            .all(|n| n.is_finite())
    }

    /// Whether a mark's bounding box (same user space) intersects this region
    /// under the conservative overlap rule: *any* overlap of the
    /// edge-padded region counts as inside (feature plan §4.3 / G1). The
    /// padded bbox is a superset of any rotated quad, so this never
    /// under-redacts; the tighter polygon test is applied by the classifier.
    pub fn intersects_rect(&self, mark: &Rect, min_padding: f32) -> bool {
        self.padded_rect(min_padding).intersects(mark)
    }

    /// Whether `p` lies in this region under the conservative (padded-bbox)
    /// rule. Safe superset for rotated quads; see [`quad_contains_point`] for
    /// the precise polygon test the classifier composes with padding.
    ///
    /// [`quad_contains_point`]: RedactionRegion::quad_contains_point
    pub fn contains_point(&self, p: &Point, min_padding: f32) -> bool {
        self.padded_rect(min_padding).contains_point(p)
    }

    /// Precise point-in-quad test, or `None` when the region has no quad.
    ///
    /// Exact for convex quadrilaterals (all `QuadPoints` quads are convex),
    /// winding-order independent, edge-inclusive. The classifier (T3) pads
    /// this; on its own it is the *unpadded* polygon and must not be used
    /// directly for under-redaction-sensitive decisions.
    pub fn quad_contains_point(&self, p: &Point) -> Option<bool> {
        self.quad.map(|q| point_in_convex_quad(p, &q))
    }
}

/// Edge-inclusive point-in-convex-quad test, independent of winding order.
///
/// For each directed edge the sign of the cross product `edge × (p - v)`
/// must be consistent (all `>= 0` or all `<= 0`). A point on any edge
/// (cross product `0`) is treated as inside (conservative).
fn point_in_convex_quad(p: &Point, q: &[f32; 8]) -> bool {
    let v = [(q[0], q[1]), (q[2], q[3]), (q[4], q[5]), (q[6], q[7])];
    let mut saw_pos = false;
    let mut saw_neg = false;
    for i in 0..4 {
        let (ax, ay) = v[i];
        let (bx, by) = v[(i + 1) % 4];
        let cross = (bx - ax) * (p.y - ay) - (by - ay) * (p.x - ax);
        if cross > 0.0 {
            saw_pos = true;
        } else if cross < 0.0 {
            saw_neg = true;
        }
        if saw_pos && saw_neg {
            return false;
        }
    }
    true
}

/// All redaction regions targeting a single page.
///
/// `page_index` is zero-based. Regions are merged from `/Redact`
/// annotations, programmatic rectangles, and text-search matches
/// (feature plan §4.1); this type only stores and queries them.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct RegionSet {
    /// Zero-based page index these regions apply to.
    pub page_index: usize,
    /// The regions, in insertion order.
    pub regions: Vec<RedactionRegion>,
}

impl RegionSet {
    /// An empty region set for `page_index` (zero-based).
    pub fn new(page_index: usize) -> Self {
        Self {
            page_index,
            regions: Vec::new(),
        }
    }

    /// Append a region.
    pub fn push(&mut self, region: RedactionRegion) {
        self.regions.push(region);
    }

    /// Whether there are no regions.
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Number of regions.
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// Whether any region intersects `mark` (conservative padded test).
    pub fn any_intersects(&self, mark: &Rect, min_padding: f32) -> bool {
        // Past the limit the redaction is refused: what is removed until then does not count.
        let Some(regions) = self.looked_at() else {
            return true;
        };
        regions.iter().any(|r| r.intersects_rect(mark, min_padding))
    }

    /// Whether one of the regions is a line of text, as an edit takes it away.
    pub(crate) fn has_lines(&self) -> bool {
        self.regions.iter().any(|r| r.spares_beside.is_some())
    }

    /// Whether a glyph is in one of the regions: one in `bbox`, of which `on_its_line` is
    /// the part that no other line of text has anything in. A region that is a line of text
    /// is held against that part, and any other against all of it.
    pub(crate) fn any_takes_glyph(
        &self,
        bbox: &Rect,
        on_its_line: &Rect,
        min_padding: f32,
    ) -> bool {
        let Some(regions) = self.looked_at() else {
            return true;
        };
        regions.iter().any(|region| {
            let glyph = match region.spares_beside {
                Some(_) => on_its_line,
                None => bbox,
            };
            region.intersects_rect(glyph, min_padding)
        })
    }

    /// The regions, for a look at each of them; `None` when the redaction that is going on has
    /// looked at as many as it may.
    pub(crate) fn looked_at(&self) -> Option<&[RedactionRegion]> {
        if let Some(left) = LOOKS_LEFT.get() {
            let left = left.checked_sub(self.regions.len());
            LOOKS_LEFT.set(Some(left.unwrap_or(0)));
            left?;
        }
        Some(&self.regions)
    }
}

/// The most looks at a region in the redaction of one page: one for each region at each glyph,
/// path, picture and annotation. A page of 50,000 glyphs may have 20,000 regions.
const MAX_LOOKS: usize = if cfg!(test) { 1_000_000 } else { 1_000_000_000 };

thread_local! {
    /// How many more looks the redaction going on here may take; `None` when there is none.
    static LOOKS_LEFT: Cell<Option<usize>> = const { Cell::new(None) };
}

/// While it lives, the looks at regions on this thread are those of one redaction.
pub(crate) struct RegionLooks {
    outer: Option<usize>,
}

impl RegionLooks {
    pub(crate) fn begin() -> Self {
        let outer = LOOKS_LEFT.get();
        LOOKS_LEFT.set(outer.or(Some(MAX_LOOKS)));
        Self { outer }
    }

    /// Refuses the redaction when it has looked at more regions than it may.
    pub(crate) fn check(&self) -> Result<()> {
        if LOOKS_LEFT.get() != Some(0) {
            return Ok(());
        }
        Err(Error::Unsupported(format!(
            "the page has too many regions for what is drawn on it: to compare them takes more \
             than {MAX_LOOKS} steps, so redaction is refused"
        )))
    }
}

impl Drop for RegionLooks {
    fn drop(&mut self) {
        // What is redacted within a page counts for it.
        if self.outer.is_none() {
            LOOKS_LEFT.set(None);
        }
    }
}

#[cfg(test)]
#[path = "_tests/region__tests.rs"]
mod tests;
