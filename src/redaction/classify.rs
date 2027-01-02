//! Classify content marks against redaction regions in page space (T3).
//!
//! A content stream is a sequence of operators drawn in *local* coordinate
//! systems nested by `q … cm … Q`. Deciding whether a mark (glyph run,
//! image, path) is redacted requires mapping its local-space bounding box
//! through the composed CTM into page (default user) space and comparing it
//! to the page's [`RegionSet`].
//!
//! This module owns *only* that mapping + classification (SRP). The region
//! geometry lives in [`super::region`]; the CTM stack machinery is reused
//! from [`crate::content::graphics_state`] (DRY) rather than reimplemented.
//!
//! Coordinate-space errors are the worst failure for redaction
//! (feature plan §9 risk 1: a mis-composed CTM silently *under*-redacts a
//! glyph that visually sits in the region). The envelope transform here is
//! exact for translation/scale and a conservative superset under
//! rotation/shear — i.e. it errs toward over-redaction, never under.

use super::region::RegionSet;
use crate::content::graphics_state::{GraphicsStateStack, Matrix};
use crate::content::operators::Operator;
use crate::geometry::Rect;

/// How a mark relates to the redaction regions on its page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Classification {
    /// No region overlaps the mark — keep it verbatim.
    Outside,
    /// The mark lies wholly within a (padded) region — remove entirely.
    Inside,
    /// The mark crosses a region boundary — split (text) or geometry-clip
    /// (image/path). Conservatively treated as "affected".
    Straddle,
}

impl Classification {
    /// Whether the mark is affected by redaction (`Inside` or `Straddle`).
    ///
    /// Conservative rule (feature plan §4.3): *any* overlap ⇒ affected.
    pub fn is_affected(self) -> bool {
        !matches!(self, Classification::Outside)
    }
}

/// Map a local-space axis-aligned bbox through `ctm` into a page-space
/// [`Rect`] (the envelope of the four transformed corners).
///
/// Exact for translation/scale; a conservative *superset* under
/// rotation/shear — the safe direction (never under-redact).
pub fn transform_bbox(local: &Rect, ctm: &Matrix) -> Rect {
    let corners = [
        ctm.transform_point(local.left(), local.top()),
        ctm.transform_point(local.right(), local.top()),
        ctm.transform_point(local.right(), local.bottom()),
        ctm.transform_point(local.left(), local.bottom()),
    ];
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for p in corners {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    Rect::from_points(x0, y0, x1, y1)
}

/// Classify a mark given its local-space bbox and the active CTM, against
/// the page's regions (each compared by its conservative padded box).
///
/// - `Outside`  — no region's padded box overlaps the mapped mark.
/// - `Inside`   — every overlapping region's padded box fully contains it.
/// - `Straddle` — it overlaps but is not contained (crosses a boundary).
pub fn classify(
    local_bbox: &Rect,
    ctm: &Matrix,
    regions: &RegionSet,
    min_padding: f32,
) -> Classification {
    let page = transform_bbox(local_bbox, ctm);
    let mut any = false;
    let mut all_contained = true;
    for r in regions.looked_at().unwrap_or_default() {
        let padded = r.padded_rect(min_padding);
        if padded.intersects(&page) {
            any = true;
            if !padded.contains_rect(&page) {
                all_contained = false;
            }
        }
    }
    match (any, all_contained) {
        (false, _) => Classification::Outside,
        (true, true) => Classification::Inside,
        (true, false) => Classification::Straddle,
    }
}

/// Update a [`GraphicsStateStack`]'s CTM for one operator.
///
/// Handles only the transformation-affecting operators (`q` → save,
/// `Q` → restore, `cm` → concat); every other operator leaves the CTM
/// unchanged. Pruners call this while iterating so the CTM is correct at
/// each mark. `Q` at the base stack is a safe no-op (malformed input must
/// not panic — feature plan §4.2 no-panic property).
pub fn apply_ctm(stack: &mut GraphicsStateStack, op: &Operator) {
    match op {
        Operator::SaveState => stack.save(),
        Operator::RestoreState => stack.restore(),
        Operator::Cm { a, b, c, d, e, f } => {
            let m = Matrix {
                a: *a,
                b: *b,
                c: *c,
                d: *d,
                e: *e,
                f: *f,
            };
            // PDF `cm` pre-concatenates: CTM' = M × CTM_old. This
            // codebase's `Matrix::multiply(self, other)` applies `self`
            // first then `other` (row-vector p·self·other); the
            // established convention is `cm_matrix.multiply(&old_ctm)`
            // (mirrors src/content/parser.rs:687).
            let old = stack.current().ctm;
            stack.current_mut().ctm = m.multiply(&old);
        },
        _ => {},
    }
}

#[cfg(test)]
#[path = "_tests/classify__tests.rs"]
mod tests;
