//! Finding boxes that cover each other almost wholly among very many.

use std::hash::{BuildHasher, Hasher};

use crate::geometry::Rect;

/// Where a box stands and how large it is, coarsely. Two boxes that share
/// [`Self::SHARE`] of what they cover together are in cells [`Self::near`] each
/// other, and the boxes of one cell that do not are few.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct OverlapCell {
    /// The bits of the angle the box is at: only the same angle compares.
    rotation: u32,
    /// The powers of two the width and the height are not less than.
    levels: [i32; 2],
    /// The square of the grid of that size the centre is in.
    place: [i64; 2],
}

impl OverlapCell {
    /// The part two boxes share that makes them one thing drawn twice.
    pub(super) const SHARE: f32 = 0.7;

    /// The cell of `bbox`; `None` when it covers nothing, so shares nothing.
    pub(super) fn of(bbox: &Rect, rotation: f32) -> Option<Self> {
        let [x, y] = axes(bbox)?;
        Some(Self {
            rotation: bits_of_angle(rotation),
            levels: [level(x.size), level(y.size)],
            place: [
                square(x.centre, level(x.size)),
                square(y.centre, level(y.size)),
            ],
        })
    }

    /// The cells of all the boxes that may share [`Self::SHARE`] with `bbox`.
    pub(super) fn near(bbox: &Rect, rotation: f32) -> impl Iterator<Item = Self> {
        let rotation = bits_of_angle(rotation);
        axes(bbox).into_iter().flat_map(move |[x, y]| {
            squares_near(x).flat_map(move |(level_x, place_x)| {
                squares_near(y).map(move |(level_y, place_y)| Self {
                    rotation,
                    levels: [level_x, level_y],
                    place: [place_x, place_y],
                })
            })
        })
    }
}

/// The extent of a box along one axis.
#[derive(Clone, Copy)]
struct Axis {
    centre: f64,
    size: f64,
}

fn axes(bbox: &Rect) -> Option<[Axis; 2]> {
    let axis = |from: f32, size: f32| {
        // One that ends where it starts, in the numbers it is given in, covers
        // nothing.
        let to = from + size;
        (to > from && from.is_finite() && to.is_finite()).then(|| Axis {
            centre: f64::from(from) + f64::from(size) / 2.0,
            size: f64::from(size),
        })
    };
    Some([axis(bbox.x, bbox.width)?, axis(bbox.y, bbox.height)?])
}

/// 0 and -0 are one angle.
fn bits_of_angle(rotation: f32) -> u32 {
    (rotation + 0.0).to_bits()
}

fn level(size: f64) -> i32 {
    size.log2().floor() as i32
}

fn square(centre: f64, level: i32) -> i64 {
    (centre / f64::from(level).exp2()).floor() as i64
}

/// The levels and squares along one axis where a box may stand that shares
/// [`OverlapCell::SHARE`] with one of this extent: it is at least that part as
/// long and at most that much longer, and its centre is not farther than
/// 0.2143 of this one's length, which is what the longest of them allows.
fn squares_near(axis: Axis) -> impl Iterator<Item = (i32, i64)> {
    /// Room for the rounding of the boxes' own numbers.
    const LEAST: f64 = 0.69;
    const REACH_OF_CELL: f64 = 0.25;
    let reach = REACH_OF_CELL * axis.size;
    (level(axis.size * LEAST)..=level(axis.size / LEAST)).flat_map(move |level| {
        (square(axis.centre - reach, level)..=square(axis.centre + reach, level))
            .map(move |place| (level, place))
    })
}

/// How much of what two boxes cover together both of them cover.
pub(super) fn overlap_share(a: &Rect, b: &Rect) -> f32 {
    let width = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let height = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
    if !(width > 0.0 && height > 0.0) {
        return 0.0;
    }
    let both = width * height;
    let together = a.width * a.height + b.width * b.height - both;
    if together > 0.0 {
        both / together
    } else {
        0.0
    }
}

/// A hash of `text` that is the same for all its spellings in upper and lower
/// case ASCII letters.
pub(super) fn hash_ignoring_ascii_case(hasher: &impl BuildHasher, text: &str) -> u64 {
    let mut hash = hasher.build_hasher();
    for part in text.as_bytes().chunks(32) {
        let mut lower = [0; 32];
        let lower = &mut lower[..part.len()];
        lower.copy_from_slice(part);
        lower.make_ascii_lowercase();
        hash.write(lower);
    }
    hash.finish()
}

#[cfg(test)]
#[path = "_tests/overlap__tests.rs"]
mod tests;
