//! What a path paints, as far as the check after a redaction has to know it:
//! the path in device space, and how far a stroke reaches around it.

use super::text_engine::PenChange;
use crate::content::graphics_state::Matrix;

/// The factor by which the corner of a square lies farther from its middle than
/// its sides: a projecting cap (§8.4.3.3) and a mitered join of two lines at a
/// right angle reach that much farther than half the line width.
const SQUARE_CORNER: f32 = std::f32::consts::SQRT_2;

/// A box in device space, kept by its corners: a width would lose the far edge
/// of a box whose near edge is a large number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Area {
    pub(super) x0: f32,
    pub(super) y0: f32,
    pub(super) x1: f32,
    pub(super) y1: f32,
}

impl Area {
    /// The box around `points`; `None` if there are none or one is not finite.
    pub(super) fn around(points: &[(f32, f32)]) -> Option<Self> {
        let &(x, y) = points.first()?;
        let mut area = Self {
            x0: x,
            y0: y,
            x1: x,
            y1: y,
        };
        for &(x, y) in points {
            if !(x.is_finite() && y.is_finite()) {
                return None;
            }
            area.x0 = area.x0.min(x);
            area.y0 = area.y0.min(y);
            area.x1 = area.x1.max(x);
            area.y1 = area.y1.max(y);
        }
        Some(area)
    }

    /// The box with `reach` added on every side.
    pub(super) fn grown(self, reach: f32) -> Self {
        Self {
            x0: self.x0 - reach,
            y0: self.y0 - reach,
            x1: self.x1 + reach,
            y1: self.y1 + reach,
        }
    }

    /// What two boxes share. A box without width or height still paints a line
    /// one pixel wide (§10.6.4), so what they share can be as thin.
    pub(super) fn overlap(self, other: Self) -> Option<Self> {
        let shared = Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        };
        (shared.x0 <= shared.x1 && shared.y0 <= shared.y1).then_some(shared)
    }

    /// Whether the inside of `self` and `other` have a point in common.
    pub(super) fn meets(self, other: Self) -> bool {
        self.x0 < other.x1 && self.x1 > other.x0 && self.y0 < other.y1 && self.y1 > other.y0
    }

    /// Whether `other` lies in the box, on its edge included.
    pub(super) fn covers(self, other: Self) -> bool {
        self.x0 <= other.x0 && self.y0 <= other.y0 && self.x1 >= other.x1 && self.y1 >= other.y1
    }
}

/// A path under construction (§8.5.2). Each point is in device space, mapped
/// through the matrix in force when it was given.
#[derive(Debug, Default)]
pub(super) struct DevicePath {
    points: Vec<(f32, f32)>,
    subpaths: Vec<Subpath>,
    has_curve: bool,
}

#[derive(Debug, Clone, Copy)]
struct Subpath {
    /// Its first point in [`DevicePath::points`].
    first: usize,
    is_closed: bool,
}

impl DevicePath {
    pub(super) fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub(super) fn points(&self) -> &[(f32, f32)] {
        &self.points
    }

    pub(super) fn clear(&mut self) {
        self.points.clear();
        self.subpaths.clear();
        self.has_curve = false;
    }

    /// `m`: begin a subpath at `point`.
    pub(super) fn begin(&mut self, point: (f32, f32)) {
        self.subpaths.push(Subpath {
            first: self.points.len(),
            is_closed: false,
        });
        self.points.push(point);
    }

    /// Go on to `point`: the end of a line, or a control or end point of a
    /// curve. After `h` the next segment begins at the start of the subpath it
    /// closed (§8.5.2.1).
    pub(super) fn go_to(&mut self, point: (f32, f32)) {
        match self.subpaths.last() {
            None => self.begin(point),
            Some(last) => {
                if last.is_closed {
                    self.begin(self.points[last.first]);
                }
                self.points.push(point);
            },
        }
    }

    /// Go on along a curve, given by the points after its first. The curve lies
    /// within the hull of its control points, so their box is never smaller
    /// than the curve's.
    pub(super) fn curve_to<const N: usize>(&mut self, points: [(f32, f32); N]) {
        for point in points {
            self.go_to(point);
        }
        self.has_curve = true;
    }

    /// `h`, and what `s`, `b` and `re` do at their end.
    pub(super) fn close(&mut self) {
        if let Some(last) = self.subpaths.last_mut() {
            last.is_closed = true;
        }
    }

    /// Whether the path is one rectangle whose sides run along the axes, closed
    /// or not, and nothing else.
    pub(super) fn is_upright_box(&self) -> bool {
        const TOLERANCE: f32 = 0.01;
        if self.subpaths.len() != 1 || self.has_curve {
            return false;
        }
        let near = |a: f32, b: f32| (a - b).abs() <= TOLERANCE;
        let corners = match self.points.as_slice() {
            [a, between @ .., z] if between.len() == 3 && near(a.0, z.0) && near(a.1, z.1) => {
                &self.points[..4]
            },
            points => points,
        };
        let &[a, b, c, d] = corners else {
            return false;
        };
        let across_first = near(a.1, b.1) && near(b.0, c.0) && near(c.1, d.1) && near(d.0, a.0);
        let up_first = near(a.0, b.0) && near(b.1, c.1) && near(c.0, d.0) && near(d.1, a.1);
        across_first || up_first
    }

    /// How far the tip of the sharpest mitered join lies from its corner, in
    /// halves of the line width: `1 / sin(angle / 2)` for the angle between the
    /// two segments in user space (§8.4.3.5). A join over `limit` is beveled
    /// and reaches no farther than the sides, which is 1. An angle that the
    /// rounding of the numbers decides counts as `limit`.
    fn sharpest_join(&self, ctm: &Matrix, limit: f32) -> f32 {
        let ends = self.subpaths.iter().skip(1).map(|next| next.first);
        self.subpaths
            .iter()
            .zip(ends.chain([self.points.len()]))
            .map(|(subpath, end)| {
                sharpest_join_of(&self.points[subpath.first..end], subpath.is_closed, ctm, limit)
            })
            .fold(1.0, f32::max)
    }
}

/// [`DevicePath::sharpest_join`] of one subpath.
fn sharpest_join_of(points: &[(f32, f32)], is_closed: bool, ctm: &Matrix, limit: f32) -> f32 {
    let mut sharpest = 1.0f32;
    let mut first: Option<Direction> = None;
    let mut last: Option<Direction> = None;
    let closing = is_closed.then(|| points[0]);
    let mut from = points[0];
    for to in points[1..].iter().copied().chain(closing) {
        if to == from {
            // A point given twice, unless the rounding is coarse enough to
            // have made one of two.
            if rounding(from, to, ctm) > NEGLIGIBLE {
                return limit;
            }
            continue;
        }
        let Some(along) = Direction::of(from, to, ctm) else {
            return limit;
        };
        if let Some(before) = last {
            sharpest = sharpest.max(join_reach(before, along, limit));
        }
        first.get_or_insert(along);
        last = Some(along);
        from = to;
    }
    match (is_closed, first, last) {
        (true, Some(first), Some(last)) => sharpest.max(join_reach(last, first, limit)),
        _ => sharpest,
    }
}

/// A length that no difference of rounding shows at, in points.
const NEGLIGIBLE: f64 = 0.01;

/// How far the ends of a segment may lie from where exact numbers put them:
/// each is a sum of products no larger than the terms here, each one rounded.
fn rounding(from: (f32, f32), to: (f32, f32), ctm: &Matrix) -> f64 {
    let summed: f64 = [from.0, from.1, to.0, to.1, ctm.e, ctm.f]
        .iter()
        .map(|v| f64::from(v.abs()))
        .sum();
    4.0 * f64::from(f32::EPSILON) * summed
}

/// The direction of a segment in user space.
#[derive(Debug, Clone, Copy)]
struct Direction {
    x: f64,
    y: f64,
    /// How far, in radians, the rounding of its ends may have turned it.
    error: f64,
}

impl Direction {
    /// `None` where the matrix leaves no direction.
    fn of(from: (f32, f32), to: (f32, f32), ctm: &Matrix) -> Option<Self> {
        let (smallest, largest) = scales(ctm);
        if smallest.is_nan() || smallest <= 0.0 {
            return None;
        }
        let (smallest, largest) = (f64::from(smallest), f64::from(largest));
        let [a, b, c, d] = [ctm.a, ctm.b, ctm.c, ctm.d].map(f64::from);
        let (x, y) = (f64::from(to.0) - f64::from(from.0), f64::from(to.1) - f64::from(from.1));
        // Inverted up to the determinant, `smallest * largest`, which scales
        // every direction alike.
        let (x, y) = (d * x - c * y, a * y - b * x);
        // The rounding is largest in user space along the axis the matrix
        // stretches least.
        let error = rounding(from, to, ctm) * largest * largest / (smallest * x.hypot(y));
        Some(Self { x, y, error })
    }
}

/// How far the join of a segment along `u` with the next one along `v` reaches
/// at most, in halves of the line width.
fn join_reach(u: Direction, v: Direction, limit: f32) -> f32 {
    let turn = (u.x * v.x + u.y * v.y) / (u.x.hypot(u.y) * v.x.hypot(v.y));
    // The angle between the segments is what the turn leaves of a half circle.
    let angle = std::f64::consts::PI - turn.clamp(-1.0, 1.0).acos();
    let error = u.error + v.error;
    let reach = |angle: f64| 1.0 / (angle.clamp(0.0, std::f64::consts::PI) / 2.0).sin();
    let limit = f64::from(limit);
    // Not a number, where a segment is too long for one, is at the limit too.
    let reach = if (angle + error).is_nan() {
        limit
    } else if reach(angle + error) > limit * 1.01 {
        1.0
    } else {
        reach(angle - error).min(limit)
    };
    reach as f32
}

/// The parameters of a stroke (§8.4.1, Table 52) that decide where it paints.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pen {
    pub(super) width: f32,
    pub(super) is_mitered: bool,
    pub(super) miter_limit: f32,
    pub(super) is_dashed: bool,
    /// Whether it paints with a pattern whose cell is content of its own.
    pub(super) carries_content: bool,
}

impl Default for Pen {
    fn default() -> Self {
        Self {
            width: 1.0,
            is_mitered: true,
            miter_limit: 10.0,
            is_dashed: false,
            carries_content: false,
        }
    }
}

impl Pen {
    pub(super) fn change(&mut self, change: PenChange) {
        self.width = change.width.unwrap_or(self.width);
        self.is_mitered = change.is_mitered.unwrap_or(self.is_mitered);
        self.miter_limit = change.miter_limit.unwrap_or(self.miter_limit);
        self.is_dashed = change.is_dashed.unwrap_or(self.is_dashed);
    }

    /// Whether join style `style` is painted with a miter: every one but the
    /// round (1) and the bevel join (2), as one that does not exist may be read
    /// as the initial value (Table 55).
    pub(super) fn joins_with_a_miter(style: f32) -> bool {
        style != 1.0 && style != 2.0
    }

    /// Whether a dash array (§8.4.3.6) leaves gaps in a line. Its numbers are
    /// dashes and gaps by turns; where they are odd in number each one is both,
    /// as the array is gone through again. One that is not a number is a gap.
    pub(super) fn leaves_gaps(dashes: impl Iterator<Item = f32>) -> bool {
        let (mut count, mut has_dash, mut has_gap) = (0usize, false, false);
        for length in dashes {
            if !length.is_finite() {
                return true;
            }
            if count % 2 == 0 {
                has_dash |= length != 0.0;
            } else {
                has_gap |= length != 0.0;
            }
            count += 1;
        }
        has_gap || (count % 2 == 1 && has_dash)
    }

    /// Half the line width in device space, at its widest.
    fn half_width(&self, ctm: &Matrix) -> f32 {
        self.width.abs() / 2.0 * scales(ctm).1
    }

    /// The farthest a stroke of `path` paints outside the path's box, in
    /// device space: half the line width along the sides of a box, more at
    /// the corner of a projecting cap and at the tip of a mitered join
    /// (§8.4.3.3, §8.4.3.5).
    pub(super) fn reach(&self, ctm: &Matrix, path: &DevicePath) -> f32 {
        let is_box =
            path.is_upright_box() && path.sharpest_join(ctm, f32::INFINITY) <= SQUARE_CORNER * 1.01;
        let at_the_corners = if is_box {
            1.0
        } else if self.is_mitered {
            path.sharpest_join(ctm, self.miter_limit.max(1.0))
                .max(SQUARE_CORNER)
        } else {
            SQUARE_CORNER
        };
        self.half_width(ctm) * at_the_corners
    }

    /// How far stroked text paints outside its glyphs' outlines, in device
    /// space, where the outlines turn at right angles or wider. The tip of a
    /// sharper corner is not counted, as the outlines are not looked at: with
    /// the miter limit for every glyph, the lines around a region would go too,
    /// and a tip alone tells nothing but what the glyph outside shows.
    pub(super) fn reach_around_text(&self, ctm: &Matrix) -> f32 {
        self.half_width(ctm) * SQUARE_CORNER
    }
}

/// The least and the most `m` lengthens a vector: its singular values.
fn scales(m: &Matrix) -> (f32, f32) {
    let along = (m.a + m.d).hypot(m.b - m.c);
    let across = (m.a - m.d).hypot(m.b + m.c);
    ((along - across).abs() / 2.0, (along + across) / 2.0)
}

#[cfg(test)]
#[path = "_tests/painted_path__tests.rs"]
mod tests;
