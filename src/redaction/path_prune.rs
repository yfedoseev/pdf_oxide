//! Vector-path geometry primitives for destructive redaction (T7).
//!
//! Path redaction (feature plan §4.2 step d / G4) drops subpaths fully
//! inside a region and rewrites straddling subpaths to the clipped
//! polygon — never a `W` clip operator, which would leave the original
//! path data recoverable in the stream (ISO 32000-1:2008 §8.5.4).
//!
//! This module provides the *pure* clipping primitive — Sutherland–
//! Hodgman of a polygon against an axis-aligned rectangle — plus a
//! bounding-box helper. It owns no operator-stream logic (SRP); the path
//! walker that accumulates `m l c v y re h` and reacts to the paint
//! operators composes these. Pure deterministic geometry with a known
//! reference algorithm, independently testable, not yet wired into any
//! redaction decision (so it cannot itself under-redact).

use crate::geometry::{Point, Rect};

/// Axis-aligned bounding box of a point set, or `None` if `< 1` point.
pub fn polygon_bbox(poly: &[Point]) -> Option<Rect> {
    let first = poly.first()?;
    let mut x0 = first.x;
    let mut y0 = first.y;
    let mut x1 = first.x;
    let mut y1 = first.y;
    for p in &poly[1..] {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    Some(Rect::from_points(x0, y0, x1, y1))
}

/// The four axis-aligned clip half-planes of a [`Rect`], each as a
/// predicate "is `p` on the inside of this edge" plus the segment-edge
/// intersection. `Rect::from_points` normalizes so `left<=right` and
/// `top<=bottom`; inside means `left<=x<=right && top<=y<=bottom`.
#[derive(Clone, Copy)]
enum Edge {
    Left(f32),
    Right(f32),
    Top(f32),
    Bottom(f32),
}

impl Edge {
    fn inside(self, p: Point) -> bool {
        match self {
            Edge::Left(l) => p.x >= l,
            Edge::Right(r) => p.x <= r,
            Edge::Top(t) => p.y >= t,
            Edge::Bottom(b) => p.y <= b,
        }
    }

    /// Intersection of segment `a→b` with this (infinite) edge line.
    /// Only called when `a` and `b` are on opposite sides, so the
    /// denominator is non-zero for the relevant axis.
    fn intersect(self, a: Point, b: Point) -> Point {
        match self {
            Edge::Left(x) | Edge::Right(x) => {
                let t = (x - a.x) / (b.x - a.x);
                Point::new(x, a.y + t * (b.y - a.y))
            },
            Edge::Top(y) | Edge::Bottom(y) => {
                let t = (y - a.y) / (b.y - a.y);
                Point::new(a.x + t * (b.x - a.x), y)
            },
        }
    }
}

fn clip_against_edge(subject: &[Point], edge: Edge) -> Vec<Point> {
    if subject.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(subject.len() + 4);
    let n = subject.len();
    for i in 0..n {
        let cur = subject[i];
        let prev = subject[(i + n - 1) % n];
        let cur_in = edge.inside(cur);
        let prev_in = edge.inside(prev);
        match (prev_in, cur_in) {
            (true, true) => out.push(cur),
            (true, false) => out.push(edge.intersect(prev, cur)),
            (false, true) => {
                out.push(edge.intersect(prev, cur));
                out.push(cur);
            },
            (false, false) => {},
        }
    }
    out
}

/// Clip convex-or-simple polygon `subject` to the interior of axis-aligned
/// rectangle `clip` (Sutherland–Hodgman).
///
/// Returns the clipped polygon's vertices in order. An empty result means
/// the subject lies entirely outside `clip` (or had `< 3` vertices, or
/// `clip` has zero area). Exact for translation/scale geometry; the
/// classic algorithm — used here only as a building block, never alone to
/// decide what survives redaction.
pub fn clip_polygon_to_rect(subject: &[Point], clip: &Rect) -> Vec<Point> {
    if subject.len() < 3 || clip.width <= 0.0 || clip.height <= 0.0 {
        return Vec::new();
    }
    let edges = [
        Edge::Left(clip.left()),
        Edge::Right(clip.right()),
        Edge::Top(clip.top()),
        Edge::Bottom(clip.bottom()),
    ];
    let mut poly = subject.to_vec();
    for e in edges {
        poly = clip_against_edge(&poly, e);
        if poly.is_empty() {
            return Vec::new();
        }
    }
    poly
}

#[cfg(test)]
#[path = "_tests/path_prune__tests.rs"]
mod tests;
