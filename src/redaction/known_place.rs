//! How well the place of what content draws is known.
//!
//! Coordinates are single precision numbers here, and need not be in other readers (ISO
//! 32000-1:2008, Annex C): a move by 10¹⁰ and back loses the smaller moves between them, and
//! what is drawn then stands elsewhere than the redaction looks for it. A [`KnownMatrix`] goes
//! along with each matrix in double precision, and holds how far it may be from what the
//! content says.

use crate::content::graphics_state::Matrix;
use crate::geometry::Rect;

/// How far, in points, a mark may stand from where it is looked for.
const FARTHEST_ASTRAY_PT: f64 = 0.125;

/// The most that a number read into single precision is off, for its size.
const ROUNDED_BY: f64 = f32::EPSILON as f64 / 2.0;

/// The largest whole number up to which all are held exactly.
const EXACT: f32 = 16_777_216.0;

/// Whether the whole numbers among those read are the ones that were written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Wholes {
    Written,
    /// Some were rounded to one: 10000000.4 is read as 10000000.
    Rounded,
}

impl Wholes {
    /// Those that `content` gives. A number is looked for wherever there is a point between
    /// digits, in strings too: to find one too many only makes a place less certain.
    pub(crate) fn of(content: &[u8]) -> Self {
        let digits = |bytes: &mut dyn Iterator<Item = &u8>| {
            bytes.take_while(|byte| byte.is_ascii_digit()).count()
        };
        // Where the last number ended: none is read twice.
        let mut from = 0;
        for at in memchr::memchr_iter(b'.', content) {
            let after = digits(&mut content[at + 1..].iter());
            let fraction = &content[at + 1..at + 1 + after];
            if fraction.iter().all(|&digit| digit == b'0') {
                from = at + 1 + after;
                continue;
            }
            let before = digits(&mut content[from..at].iter().rev());
            from = at + 1 + after;
            let number = std::str::from_utf8(&content[at - before..from]);
            let read = number.ok().and_then(|number| number.parse::<f64>().ok());
            if read.is_none_or(|read| (read as f32).fract() == 0.0) {
                return Self::Rounded;
            }
        }
        Self::Written
    }
}

/// A number, and the most it may be off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Known {
    at: f64,
    off: f64,
}

impl Known {
    /// A number that the content gives.
    pub(super) fn given(value: f32, wholes: Wholes) -> Self {
        let is_exact = wholes == Wholes::Written && value.abs() < EXACT && value.fract() == 0.0;
        if is_exact {
            Self {
                at: f64::from(value),
                off: 0.0,
            }
        } else {
            Self::read(value)
        }
    }

    /// A number as it was read, or worked out from one that was.
    pub(super) fn read(value: f32) -> Self {
        /// The least that two numbers differ: one that is smaller is read as 0.
        const SMALLEST_STEP: f64 = f32::from_bits(1) as f64;
        let at = f64::from(value);
        let off = at.abs() * 2.0 * ROUNDED_BY + SMALLEST_STEP;
        Self { at, off }
    }

    /// The number `at`, which is off by `off` and by what double precision does not hold.
    fn worked_out(at: f64, off: f64) -> Self {
        const HELD: f64 = (1_u64 << f64::MANTISSA_DIGITS) as f64;
        let lost = if at.abs() < HELD {
            0.0
        } else {
            at.abs() * f64::EPSILON
        };
        Self {
            at,
            off: off + lost,
        }
    }

    pub(super) fn plus(self, other: Self) -> Self {
        Self::worked_out(self.at + other.at, self.off + other.off)
    }

    pub(super) fn times(self, other: Self) -> Self {
        let off = self.at.abs() * other.off + self.off * (other.at.abs() + other.off);
        Self::worked_out(self.at * other.at, off)
    }

    /// How far the number may be from `value`.
    fn from(self, value: f32) -> f64 {
        (self.at - f64::from(value)).abs() + self.off
    }
}

/// A [`Matrix`] as the content gives it.
#[derive(Clone, Copy, Debug)]
pub(super) struct KnownMatrix([Known; 6]);

impl KnownMatrix {
    pub(super) fn identity() -> Self {
        Self::given(&Matrix::identity(), Wholes::Written)
    }

    pub(super) fn given(matrix: &Matrix, wholes: Wholes) -> Self {
        let Matrix { a, b, c, d, e, f } = *matrix;
        Self([a, b, c, d, e, f].map(|value| Known::given(value, wholes)))
    }

    /// The move by `x` and `y`.
    pub(super) fn of_move(x: Known, y: Known) -> Self {
        let Self([a, b, c, d, ..]) = Self::identity();
        Self([a, b, c, d, x, y])
    }

    /// The matrix of text of the size `size`, `scale` as wide, above its line by `rise`
    /// (§9.4.4).
    pub(super) fn of_text(size: f32, scale: f32, rise: f32) -> Self {
        let none = Known::default();
        let size = Known::read(size);
        Self([
            size.times(Known::read(scale)),
            none,
            none,
            size,
            none,
            Known::read(rise),
        ])
    }

    /// As [`Matrix::multiply`].
    pub(super) fn multiply(&self, other: &Self) -> Self {
        let Self([a, b, c, d, e, f]) = *self;
        let Self([oa, ob, oc, od, oe, of]) = *other;
        Self([
            a.times(oa).plus(b.times(oc)),
            a.times(ob).plus(b.times(od)),
            c.times(oa).plus(d.times(oc)),
            c.times(ob).plus(d.times(od)),
            e.times(oa).plus(f.times(oc)).plus(oe),
            e.times(ob).plus(f.times(od)).plus(of),
        ])
    }

    /// How far a point up to `reach` from the origin of `found`, which was worked out in
    /// single precision, may be from its place. No number where neither is known.
    pub(super) fn strays_from(&self, found: &Matrix, reach: f32) -> f64 {
        let Self([a, b, c, d, e, f]) = *self;
        let reach = f64::from(reach.abs());
        let x = e.from(found.e) + (a.from(found.a) + c.from(found.c)) * reach;
        let y = f.from(found.f) + (b.from(found.b) + d.from(found.d)) * reach;
        // Nearer than this no point of the matrix is worked out.
        let rounded = f64::from(found.e.abs().max(found.f.abs())) * 4.0 * ROUNDED_BY;
        farther(x, y) + rounded
    }

    /// How far the point `x`, `y` may be from `found`, across and up.
    pub(super) fn point_strays_from(
        &self,
        (x, y): (Known, Known),
        found: (f32, f32),
    ) -> (f64, f64) {
        let Self([.., e, f]) = Self::of_move(x, y).multiply(self);
        (e.from(found.0), f.from(found.1))
    }
}

/// Whether a mark that may be off by `stray` is where it is looked for. Not where that is no
/// number.
pub(super) fn is_close(stray: f64) -> bool {
    stray <= FARTHEST_ASTRAY_PT
}

/// The larger of two distances, and without end where one is no number.
pub(super) fn farther(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        a.max(b)
    }
}

/// Where a mark may be that was found at `found` and may be off by `stray`. `None` where it may
/// be anywhere.
pub(super) fn surroundings(found: &Rect, stray: f64) -> Option<Rect> {
    /// Beyond it a box has no size that a number holds.
    const ANYWHERE: f64 = 1e30;
    if stray.is_nan() || stray > ANYWHERE {
        return None;
    }
    let stray = stray as f32;
    Some(Rect::new(
        found.x - stray,
        found.y - stray,
        found.width + 2.0 * stray,
        found.height + 2.0 * stray,
    ))
}

#[cfg(test)]
#[path = "_tests/known_place__tests.rs"]
mod tests;
