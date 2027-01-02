//! Geometric primitives for layout analysis.
//!
//! This module provides basic geometric types and operations used throughout
//! the layout analysis algorithms.

#![forbid(unsafe_code)]

/// The four numbers of a PDF rectangle, reordered to lower-left then
/// upper-right.
///
/// ISO 32000-1:2008 §7.9.5 (`docs/spec/pdf.md:6443`):
///
/// > Although rectangles are conventionally specified by their lower-left and
/// > upper-right corners, it is acceptable to specify any two diagonally
/// > opposite corners. Applications that process PDF should be prepared to
/// > normalize such rectangles in situations where specific corners are
/// > required.
///
/// So a file may write `/Rect [300 400 100 200]` for the same rectangle as
/// `/Rect [100 200 300 400]`, and neither ordering is privileged. Every
/// rectangle read from a file goes through here — the page boxes via
/// [`Rect::from_points`], and the readers that keep the four numbers rather
/// than a [`Rect`]: annotation and widget `/Rect`, and the PDF/X `/BleedBox`,
/// `/TrimBox` and `/ArtBox` containment checks. An earlier report found each of them
/// comparing or subtracting corners that could be in either order, and none of
/// them reported an error when they were: the page allocated a zero-size
/// pixmap, the validator raised a compliance error against a conforming file,
/// and the PDF/A converter skipped the annotation it had been invoked to fix.
///
/// Generic over the element type because the readers do not agree on one — the
/// public `Annotation::rect` and `FormField::bounds` are `[f64; 4]`, the
/// renderer works in `f32`. Written with comparisons rather than `min`/`max` so
/// it needs only `PartialOrd`, and so a `NaN` coordinate is passed through
/// rather than silently reordered: a malformed number is the caller's to
/// reject, and this function must not disguise it as a valid rectangle.
///
/// # Examples
///
/// ```
/// use pdf_oxide::geometry::normalized_corners;
///
/// assert_eq!(normalized_corners(300.0, 400.0, 100.0, 200.0), [100.0, 200.0, 300.0, 400.0]);
/// // Already conventional: unchanged.
/// assert_eq!(normalized_corners(100.0, 200.0, 300.0, 400.0), [100.0, 200.0, 300.0, 400.0]);
/// // Only one axis reversed.
/// assert_eq!(normalized_corners(100.0, 400.0, 300.0, 200.0), [100.0, 200.0, 300.0, 400.0]);
/// ```
pub fn normalized_corners<T: PartialOrd + Copy>(x0: T, y0: T, x1: T, y1: T) -> [T; 4] {
    let (lx, ux) = if x1 < x0 { (x1, x0) } else { (x0, x1) };
    let (ly, uy) = if y1 < y0 { (y1, y0) } else { (y0, y1) };
    [lx, ly, ux, uy]
}

/// A 2D point in document space.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, Default)]
pub struct Point {
    /// X coordinate
    pub x: f32,
    /// Y coordinate
    pub y: f32,
}

impl Point {
    /// Create a new point.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Point;
    ///
    /// let point = Point::new(10.0, 20.0);
    /// assert_eq!(point.x, 10.0);
    /// assert_eq!(point.y, 20.0);
    /// ```
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// A rectangle: the corner with the smallest x and y, and a width and height.
///
/// The type does not know which way y points. Rectangles taken from a page
/// (text spans, paths, table and cell bounding boxes) are in page space, with
/// the origin at the lower left and y increasing upwards; there `y` is the
/// **lower** edge and [`y_max`](Rect::y_max) the upper one. [`top`](Rect::top)
/// and [`bottom`](Rect::bottom) are named for a space whose y axis points down
/// and return the smaller and the larger y respectively.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, Default)]
pub struct Rect {
    /// X coordinate of the left edge
    pub x: f32,
    /// Y coordinate of the edge with the smaller y: the lower edge in page
    /// space (y up), the top edge in a space with y down
    pub y: f32,
    /// Width of rectangle
    pub width: f32,
    /// Height of rectangle
    pub height: f32,
}

impl Rect {
    /// Create a new rectangle from position and dimensions.
    /// Normalizes dimensions so width and height are always non-negative.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let rect = Rect::new(0.0, 50.0, 100.0, -50.0);
    /// assert_eq!(rect.y, 0.0);
    /// assert_eq!(rect.height, 50.0);
    /// ```
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        let (nx, nw) = if width < 0.0 {
            (x + width, -width)
        } else {
            (x, width)
        };
        let (ny, nh) = if height < 0.0 {
            (y + height, -height)
        } else {
            (y, height)
        };
        Self {
            x: nx,
            y: ny,
            width: nw,
            height: nh,
        }
    }

    /// Ensure width and height are non-negative.
    pub fn normalize(self) -> Self {
        Self::new(self.x, self.y, self.width, self.height)
    }

    /// Create a rectangle from two corner points, in either order.
    ///
    /// The two points are **diagonally opposite corners**, not an origin and
    /// a far corner, so neither ordering is privileged. ISO 32000-1:2008
    /// §7.9.5 (`docs/spec/pdf.md:6443`) is explicit about this for the
    /// rectangles PDF files carry:
    ///
    /// > Although rectangles are conventionally specified by their lower-left
    /// > and upper-right corners, it is acceptable to specify any two
    /// > diagonally opposite corners. Applications that process PDF should be
    /// > prepared to normalize such rectangles in situations where specific
    /// > corners are required.
    ///
    /// This constructor previously built the struct literally, so a
    /// `/MediaBox [612 792 0 0]` produced a negative width and height while
    /// [`Rect::new`] — the same type's other constructor, fed a width and a
    /// height — normalised correctly. The two disagreed, and the callers that
    /// need specific corners (page pixmap allocation among them) got the
    /// unnormalised one.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let rect = Rect::from_points(10.0, 20.0, 110.0, 70.0);
    /// assert_eq!(rect.x, 10.0);
    /// assert_eq!(rect.y, 20.0);
    /// assert_eq!(rect.width, 100.0);
    /// assert_eq!(rect.height, 50.0);
    ///
    /// // The other diagonal describes the same rectangle.
    /// assert_eq!(Rect::from_points(110.0, 70.0, 10.0, 20.0), rect);
    /// ```
    pub fn from_points(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        let [lx, ly, ux, uy] = normalized_corners(x0, y0, x1, y1);
        Self::new(lx, ly, ux - lx, uy - ly)
    }

    /// Get the left edge x-coordinate.
    pub fn left(&self) -> f32 {
        self.x
    }

    /// Get the right edge x-coordinate.
    pub fn right(&self) -> f32 {
        self.x + self.width
    }

    /// The smaller y coordinate of the rectangle: the `y` field.
    ///
    /// Which edge of a page this is depends on the space the rectangle is in.
    /// Page space (text, paths, table and cell bounding boxes, `/MediaBox`)
    /// has its origin at the lower left and y increasing **upwards** (ISO
    /// 32000-1:2008 §8.3.2.3): `y_min` is the lower edge there. Prefer this and
    /// [`y_max`](Self::y_max) to [`top`](Self::top) and
    /// [`bottom`](Self::bottom), whose names follow a space with y increasing
    /// downwards.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// // A rectangle from y = 690 to y = 755 in page space: the upper edge is 755.
    /// let rect = Rect::from_points(53.0, 755.0, 539.0, 690.0);
    /// assert_eq!(rect.y_min(), 690.0);
    /// assert_eq!(rect.y_max(), 755.0);
    /// ```
    pub fn y_min(&self) -> f32 {
        self.y
    }

    /// The larger y coordinate of the rectangle: `y + height`. In page space,
    /// where y increases upwards, this is the **upper** edge; see
    /// [`y_min`](Self::y_min).
    pub fn y_max(&self) -> f32 {
        self.y + self.height
    }

    /// The edge at the smaller y coordinate (`y`), named for a space whose y
    /// axis points **down** (an image, a screen), where the smaller y is the
    /// top. In page space, where y increases upwards, this is the *lower*
    /// edge: use [`y_max`](Self::y_max) for the upper one.
    pub fn top(&self) -> f32 {
        self.y
    }

    /// The edge at the larger y coordinate (`y + height`), named for a space
    /// whose y axis points **down**, where the larger y is the bottom. In page
    /// space, where y increases upwards, this is the *upper* edge: use
    /// [`y_min`](Self::y_min) for the lower one.
    pub fn bottom(&self) -> f32 {
        self.y + self.height
    }

    /// Get the center point of the rectangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let rect = Rect::new(0.0, 0.0, 100.0, 50.0);
    /// let center = rect.center();
    /// assert_eq!(center.x, 50.0);
    /// assert_eq!(center.y, 25.0);
    /// ```
    pub fn center(&self) -> Point {
        Point {
            x: self.x + self.width / 2.0,
            y: self.y + self.height / 2.0,
        }
    }

    /// The same area from its lesser to its greater edges. The box of a run set with a
    /// negative size or scale goes back from its start: its width or height is negative.
    pub(crate) fn in_order(&self) -> Self {
        Self::new(self.x, self.y, self.width, self.height)
    }

    /// Check if this rectangle intersects with another.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let r1 = Rect::new(0.0, 0.0, 100.0, 100.0);
    /// let r2 = Rect::new(50.0, 50.0, 100.0, 100.0);
    /// let r3 = Rect::new(200.0, 200.0, 100.0, 100.0);
    ///
    /// assert!(r1.intersects(&r2));
    /// assert!(!r1.intersects(&r3));
    /// ```
    pub fn intersects(&self, other: &Rect) -> bool {
        self.left() < other.right()
            && self.right() > other.left()
            && self.top() < other.bottom()
            && self.bottom() > other.top()
    }

    /// Compute the intersection of this rectangle with another.
    ///
    /// Returns the overlapping region as a new rectangle, or None if they don't overlap.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let r1 = Rect::new(0.0, 0.0, 100.0, 100.0);
    /// let r2 = Rect::new(50.0, 50.0, 100.0, 100.0);
    /// let r3 = Rect::new(200.0, 200.0, 100.0, 100.0);
    ///
    /// let inter = r1.intersection(&r2).unwrap();
    /// assert_eq!(inter.x, 50.0);
    /// assert_eq!(inter.y, 50.0);
    /// assert_eq!(inter.width, 50.0);
    /// assert_eq!(inter.height, 50.0);
    ///
    /// assert!(r1.intersection(&r3).is_none());
    /// ```
    pub fn intersection(&self, other: &Rect) -> Option<Rect> {
        if !self.intersects(other) {
            return None;
        }

        let x = self.left().max(other.left());
        let y = self.top().max(other.top());
        let right = self.right().min(other.right());
        let bottom = self.bottom().min(other.bottom());

        Some(Rect::new(x, y, right - x, bottom - y))
    }

    /// Check if this rectangle contains a point.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::{Rect, Point};
    ///
    /// let rect = Rect::new(0.0, 0.0, 100.0, 100.0);
    /// let p1 = Point::new(50.0, 50.0);
    /// let p2 = Point::new(150.0, 150.0);
    ///
    /// assert!(rect.contains_point(&p1));
    /// assert!(!rect.contains_point(&p2));
    /// ```
    pub fn contains_point(&self, p: &Point) -> bool {
        p.x >= self.left() && p.x <= self.right() && p.y >= self.top() && p.y <= self.bottom()
    }

    /// Check if this rectangle fully contains another rectangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let r1 = Rect::new(0.0, 0.0, 100.0, 100.0);
    /// let r2 = Rect::new(10.0, 10.0, 50.0, 50.0);
    /// let r3 = Rect::new(50.0, 50.0, 100.0, 100.0);
    ///
    /// assert!(r1.contains_rect(&r2));
    /// assert!(!r1.contains_rect(&r3));
    /// ```
    pub fn contains_rect(&self, other: &Rect) -> bool {
        other.left() >= self.left()
            && other.right() <= self.right()
            && other.top() >= self.top()
            && other.bottom() <= self.bottom()
    }

    /// Compute the union of this rectangle with another.
    ///
    /// Returns the smallest rectangle that contains both rectangles.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let r1 = Rect::new(0.0, 0.0, 50.0, 50.0);
    /// let r2 = Rect::new(25.0, 25.0, 50.0, 50.0);
    /// let union = r1.union(&r2);
    ///
    /// assert_eq!(union.x, 0.0);
    /// assert_eq!(union.y, 0.0);
    /// assert_eq!(union.right(), 75.0);
    /// assert_eq!(union.bottom(), 75.0);
    /// ```
    pub fn union(&self, other: &Rect) -> Rect {
        let x0 = self.left().min(other.left());
        let y0 = self.top().min(other.top());
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        Rect::from_points(x0, y0, x1, y1)
    }

    /// Compute the area of the rectangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let rect = Rect::new(0.0, 0.0, 100.0, 50.0);
    /// assert_eq!(rect.area(), 5000.0);
    /// ```
    pub fn area(&self) -> f32 {
        self.width * self.height
    }
}

/// An index over a fixed list of rectangles for the question "does at least one
/// of them intersect this rectangle?", answered without visiting all of them.
///
/// [`RectTree::intersects`] gives the same result as
/// `rects.iter().any(|r| r.intersects(other))`. The only rectangles it does not
/// test are groups whose outermost edges already exclude an intersection.
///
/// The list is split in two at the median of one edge, and the edge changes
/// from level to level: left, top, right, bottom (a k-d tree over the four
/// edges). A query looks at O(log n) groups when the boxes are spread over a
/// page and at O(n^3/4) for any arrangement a document can choose, so checking
/// m rectangles against n no longer costs m * n.
pub(crate) struct RectTree {
    /// The rectangles, permuted so that each node covers a contiguous range.
    rects: Vec<Rect>,
    /// For each node, `[min left, min top, max right, max bottom]` over its
    /// range. Node 0 covers the whole list; node `i` has the children
    /// `2 * i + 1` and `2 * i + 2`.
    bounds: Vec<[f32; 4]>,
}

impl RectTree {
    /// A range of at most this many rectangles is scanned and not split again.
    const LEAF: usize = 8;

    /// Build the tree over `rects`.
    pub(crate) fn new(rects: Vec<Rect>) -> Self {
        let len = rects.len();
        let mut tree = Self {
            rects,
            bounds: Vec::new(),
        };
        if len > 0 {
            tree.build(0, 0, len, 0);
        }
        tree
    }

    fn edges(rect: &Rect) -> [f32; 4] {
        [rect.left(), rect.top(), rect.right(), rect.bottom()]
    }

    fn build(&mut self, node: usize, lo: usize, hi: usize, depth: usize) {
        // A NaN edge is ignored by `f32::min`/`max`. That is safe: a rectangle
        // with a NaN edge never intersects anything, so the bounds need not
        // account for it.
        let (mut left, mut top) = (f32::INFINITY, f32::INFINITY);
        let (mut right, mut bottom) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for rect in &self.rects[lo..hi] {
            left = left.min(rect.left());
            top = top.min(rect.top());
            right = right.max(rect.right());
            bottom = bottom.max(rect.bottom());
        }
        if self.bounds.len() <= node {
            self.bounds.resize(node + 1, [0.0; 4]);
        }
        self.bounds[node] = [left, top, right, bottom];

        if hi - lo > Self::LEAF {
            let mid = lo + (hi - lo) / 2;
            self.rects[lo..hi].select_nth_unstable_by(mid - lo, |p, q| {
                // Compare on the edge of this level first. Ties go on to the
                // following edges, so that rectangles sharing an edge (a column
                // of lines) are still separated in a useful way.
                let (p, q) = (Self::edges(p), Self::edges(q));
                let by = |k: usize| p[(depth + k) % 4].total_cmp(&q[(depth + k) % 4]);
                by(0)
                    .then_with(|| by(1))
                    .then_with(|| by(2))
                    .then_with(|| by(3))
            });
            self.build(2 * node + 1, lo, mid, depth + 1);
            self.build(2 * node + 2, mid, hi, depth + 1);
        }
    }

    /// Whether `other` intersects at least one rectangle of the set, in the
    /// sense of [`Rect::intersects`].
    pub(crate) fn intersects(&self, other: &Rect) -> bool {
        !self.rects.is_empty() && self.hit(0, 0, self.rects.len(), other)
    }

    fn hit(&self, node: usize, lo: usize, hi: usize, other: &Rect) -> bool {
        // These are the four tests of `Rect::intersects`, applied to the
        // outermost edges of the range. When one fails for those, it fails for
        // each rectangle in the range, and the range can be skipped.
        let [left, top, right, bottom] = self.bounds[node];
        let possible = left < other.right()
            && right > other.left()
            && top < other.bottom()
            && bottom > other.top();
        if !possible {
            return false;
        }
        if hi - lo <= Self::LEAF {
            return self.rects[lo..hi].iter().any(|r| r.intersects(other));
        }
        let mid = lo + (hi - lo) / 2;
        self.hit(2 * node + 1, lo, mid, other) || self.hit(2 * node + 2, mid, hi, other)
    }
}

/// Compute the Euclidean distance between two points.
///
/// # Examples
///
/// ```
/// use pdf_oxide::geometry::{Point, euclidean_distance};
///
/// let p1 = Point::new(0.0, 0.0);
/// let p2 = Point::new(3.0, 4.0);
///
/// assert_eq!(euclidean_distance(&p1, &p2), 5.0);
/// ```
pub fn euclidean_distance(p1: &Point, p2: &Point) -> f32 {
    ((p2.x - p1.x).powi(2) + (p2.y - p1.y).powi(2)).sqrt()
}

#[cfg(test)]
#[path = "_tests/mod__tests.rs"]
mod tests;
