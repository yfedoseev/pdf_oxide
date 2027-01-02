//! Where the text goes that follows removed text on its line.
//!
//! Left where it stood, it would say how wide the removed text was: to within a
//! unit of the font, which is often enough to tell one word from the others it may
//! have been. So it is moved back to the edge of the region that took the text, and
//! the rest of the line with it, up to a gap wider than an em, as before the next
//! column. Text further on stays further on: the distance to the region is kept in
//! whole ems, and nothing moves by as much as one.
//!
//! What a place can still tell: on which side of a region a glyph stood; of a line
//! that is centred, justified or set to the right, where the line began or ended;
//! of text more than an em further on, which stays, how wide the removed text was if
//! the file gives the distance between them; and what stands at the text without
//! being text, as an underline, a highlight or a link does, or a clip of its own,
//! which are not moved.

use super::region::RegionSet;
use crate::content::graphics_state::Matrix;
use crate::geometry::Rect;

/// What keeps moved text clear of the region it is moved to, in points.
const CLEARANCE: f32 = 0.01;

/// A glyph as it stands on the page, in the source.
pub(super) struct Standing {
    /// The text matrix at the glyph's origin, to page space.
    pub at: Matrix,
    /// The font size along the line, in text space; negative where text runs
    /// against the matrix's first axis.
    pub size: f32,
    /// The place the glyph takes up on the page.
    pub bbox: Rect,
    /// Whether it is a word space with no ink of its own, which has nothing to tell.
    pub is_blank: bool,
}

impl Standing {
    /// The direction of the line on the page, and the em along it; none where the
    /// text has no extent, or one that is no number.
    fn line(&self) -> Option<((f32, f32), f32)> {
        let scale = self.at.writing_axis_scale();
        let em = self.size.abs() * scale;
        let sign = self.size.signum() / scale;
        (em.is_finite() && em > 0.0 && sign.is_finite())
            .then_some(((self.at.a * sign, self.at.b * sign), em))
    }
}

/// A line of text, from where text was removed from it.
#[derive(Default)]
pub(super) struct LineShift {
    /// The text matrix, to page space, after the last glyph of the line.
    end: Option<Matrix>,
    /// How far the line is moved back, in page space.
    shift: f32,
    /// Where the text begins that was removed since the last glyph kept, as the
    /// line is moved.
    gap: Option<(f32, f32)>,
}

impl LineShift {
    /// How far back the glyph `glyph` goes on the page; 0 for a removed one.
    ///
    /// `is_placed_anew` says that the source gives the glyph a place of its own
    /// rather than the end of the text before. It belongs to the line all the same
    /// when it stands where the next word would: the place is then the width of
    /// what came before, worked out by the program that wrote the file.
    pub(super) fn place(
        &mut self,
        glyph: &Standing,
        is_removed: bool,
        is_placed_anew: bool,
        regions: &RegionSet,
        min_padding: f32,
    ) -> f32 {
        let Some((direction, em)) = glyph.line() else {
            *self = Self::default();
            return 0.0;
        };
        let ends = match is_placed_anew {
            true => !self.goes_on_at(&glyph.at, direction, em),
            false => self.is_far_before(&glyph.at, direction, em),
        };
        if ends {
            *self = Self::default();
        }
        let moved_back = |by: f32| (glyph.at.e - by * direction.0, glyph.at.f - by * direction.1);
        if is_removed {
            // A space alone is removed from the line below a region, which its box
            // reaches: the words beside it are to stay apart.
            if !glyph.is_blank {
                self.gap.get_or_insert(moved_back(self.shift));
            }
            return 0.0;
        }
        if self.gap.is_none() && self.shift == 0.0 {
            return 0.0;
        }
        let touches = |by: f32| {
            let (x, y) = (glyph.bbox.x - by * direction.0, glyph.bbox.y - by * direction.1);
            let moved = Rect::new(x, y, glyph.bbox.width, glyph.bbox.height);
            regions.any_intersects(&moved, min_padding)
        };
        if self.gap.is_some() || touches(self.shift) {
            // To the region, or, where none is on the way, to the text before it.
            let room = way_back(&glyph.bbox, direction, regions, min_padding)
                .or_else(|| {
                    let (x, y) = self.gap?;
                    Some((glyph.at.e - x) * direction.0 + (glyph.at.f - y) * direction.1)
                })
                .filter(|room| room.is_finite() && *room > 0.0)
                .unwrap_or(0.0);
            self.shift = (room % em - CLEARANCE).max(0.0);
            if touches(self.shift) {
                self.shift = 0.0;
            }
            self.gap = None;
        }
        self.shift
    }

    /// Notes that the line goes on at `end`, the text matrix after a glyph.
    pub(super) fn went_to(&mut self, end: Matrix) {
        self.end = Some(end);
    }

    /// Whether the text shown next, at `at`, stands further from the end of this line
    /// than a wide space, as an offset in an array sets the next column of a table.
    fn is_far_before(&self, at: &Matrix, (x, y): (f32, f32), em: f32) -> bool {
        self.end
            .as_ref()
            .is_some_and(|end| (at.e - end.e) * x + (at.f - end.f) * y > em)
    }

    /// Whether text placed at `at` goes on with this line: in its direction, no
    /// further from its end than a wide space, and at its height or at that of a
    /// superscript.
    fn goes_on_at(&self, at: &Matrix, (x, y): (f32, f32), em: f32) -> bool {
        let Some(end) = &self.end else {
            return false;
        };
        let scale = end.writing_axis_scale();
        let turned = (end.a * y - end.b * x).abs() > 0.01 * scale;
        let (dx, dy) = (at.e - end.e, at.f - end.f);
        let along = dx * x + dy * y;
        let across = dy * x - dx * y;
        !turned && (-0.5 * em..=em).contains(&along) && across.abs() <= 0.5 * em
    }
}

/// How far `bbox` can move against `direction` until it touches the first region;
/// none when it meets none.
fn way_back(
    bbox: &Rect,
    direction: (f32, f32),
    regions: &RegionSet,
    min_padding: f32,
) -> Option<f32> {
    regions
        .looked_at()?
        .iter()
        .filter_map(|region| {
            let region = region.padded_rect(min_padding);
            let x = meeting(bbox.left(), bbox.right(), region.left(), region.right(), direction.0);
            let y = meeting(bbox.top(), bbox.bottom(), region.top(), region.bottom(), direction.1);
            let (begins, ends) = (x.0.max(y.0), x.1.min(y.1));
            (begins < ends && begins >= 0.0).then_some(begins)
        })
        .reduce(f32::min)
}

/// From which distance to which the interval `low..high`, moved against `speed`,
/// overlaps `from..to`.
fn meeting(low: f32, high: f32, from: f32, to: f32, speed: f32) -> (f32, f32) {
    if speed.abs() < 1e-6 {
        return if low < to && high > from {
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (f32::INFINITY, f32::NEG_INFINITY)
        };
    }
    let (a, b) = ((low - to) / speed, (high - from) / speed);
    (a.min(b), a.max(b))
}

#[cfg(test)]
#[path = "_tests/line_shift__tests.rs"]
mod tests;
