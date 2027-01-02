//! What the paints of a page use of page-sized buffers: a paint reads and clears the
//! rows it can mark, however large the page is.

use std::cell::{Cell, RefCell};
use std::ops::{Index, Range};

use tiny_skia::{Mask, Path, Pixmap, Transform};

use crate::content::graphics_state::GraphicsState;

/// Device rows from the first to the last, as a paint's geometry gives them: they may
/// lie outside the page, and are the wrong way round for a paint that marks nothing.
pub(crate) type DeviceRows = (f32, f32);

/// Pixels of a page, `[x0, y0, x1, y1)`.
pub(crate) type PixelBox = [usize; 4];

/// The rows of a paint that can mark the whole page.
pub(crate) const ALL_ROWS: DeviceRows = (f32::NEG_INFINITY, f32::INFINITY);

/// The rows of a paint that marks nothing.
pub(crate) const NO_ROWS: DeviceRows = (f32::INFINITY, f32::NEG_INFINITY);

/// The rows from the first to the last of both.
pub(crate) fn both_rows(one: DeviceRows, other: DeviceRows) -> DeviceRows {
    (one.0.min(other.0), one.1.max(other.1))
}

/// The rows a fill of `path` can mark: never too few.
pub(crate) fn rows_of_fill(path: &Path, transform: Transform) -> DeviceRows {
    // One pixel for anti-aliasing, and one to spare.
    rows_within(path, transform, 2.0)
}

/// The rows a stroke of `path` can mark: never too few. The outline reaches half a line
/// width past the path, and at a mitered join up to the miter limit times that; stroke
/// adjustment (§10.6.5) and the thinnest line take a pixel or two more.
pub(crate) fn rows_of_stroke(path: &Path, transform: Transform, gs: &GraphicsState) -> DeviceRows {
    let reach = gs.line_width.abs() * super::device_stretch(transform) * gs.miter_limit.max(1.0);
    rows_within(path, transform, 3.0 + reach)
}

fn rows_within(path: &Path, transform: Transform, margin: f32) -> DeviceRows {
    super::device_box(path.bounds(), transform, margin)
        .map_or(ALL_ROWS, |(_, top, _, bottom)| (top, bottom))
}

/// The rows of a page `height` pixels high that are among `rows`.
pub(crate) fn rows_on_page(rows: DeviceRows, height: u32) -> Range<usize> {
    #[cfg(test)]
    let rows = if READ_ALL_ROWS.get() { ALL_ROWS } else { rows };
    // A cast to an integer keeps within its range, and makes NaN 0.
    let height = height as usize;
    let first = (rows.0.floor() as usize).min(height);
    first..(rows.1.ceil() as usize).clamp(first, height)
}

/// The page as it was before a paint, in the rows the paint can mark. It is indexed by
/// the page's bytes.
pub(crate) struct Backdrop {
    rows: Range<usize>,
    row_bytes: usize,
    bytes: Vec<u8>,
}

impl Backdrop {
    /// A copy of those of `rows` that are on the page, counted.
    pub(crate) fn of(page: &Pixmap, rows: DeviceRows) -> Self {
        let rows = rows_on_page(rows, page.height());
        let row_bytes = page.width() as usize * 4;
        let bytes = page.data()[rows.start * row_bytes..rows.end * row_bytes].to_vec();
        crate::work::add(crate::work::Work::PaintSnapshotBytes, bytes.len());
        Self {
            rows,
            row_bytes,
            bytes,
        }
    }

    /// The bytes of each row that is held.
    pub(crate) fn byte_rows(&self) -> impl Iterator<Item = Range<usize>> + use<> {
        let row_bytes = self.row_bytes;
        self.rows
            .clone()
            .map(move |row| row * row_bytes..(row + 1) * row_bytes)
    }

    /// The pixels that are held.
    pub(crate) fn pixels(&self) -> Range<usize> {
        let width = self.row_bytes / 4;
        self.rows.start * width..self.rows.end * width
    }

    /// Take the paint back.
    pub(crate) fn restore(&self, page: &mut Pixmap) {
        let held = self.rows.start * self.row_bytes..self.rows.end * self.row_bytes;
        page.data_mut()[held].copy_from_slice(&self.bytes);
    }

    /// The box `[x0, y0, x1, y1]` of the pixels of `page` that are not what they were,
    /// or `None` where there are none.
    pub(crate) fn touched_bounds(&self, page: &Pixmap) -> Option<[usize; 4]> {
        let now = page.data();
        let changed = |bytes: &Range<usize>| now[bytes.clone()] != self[bytes.clone()];
        let differs = |x: usize, row: &Range<usize>| {
            let at = row.start + x * 4;
            changed(&(at..at + 4))
        };
        let width = self.row_bytes / 4;
        let mut bounds: Option<[usize; 4]> = None;
        for (y, row) in self.rows.clone().zip(self.byte_rows()) {
            if !changed(&row) {
                continue;
            }
            let left = (0..width).find(|&x| differs(x, &row)).unwrap_or(0);
            let right = (left..width)
                .rev()
                .find(|&x| differs(x, &row))
                .unwrap_or(left)
                + 1;
            let [x0, y0, x1, _] = bounds.unwrap_or([left, y, right, y]);
            bounds = Some([x0.min(left), y0, x1.max(right), y + 1]);
        }
        bounds
    }
}

impl Index<usize> for Backdrop {
    type Output = u8;

    fn index(&self, at: usize) -> &u8 {
        let held = at.checked_sub(self.rows.start * self.row_bytes);
        let byte = held.and_then(|at| self.bytes.get(at));
        debug_assert!(byte.is_some(), "a paint marks pixels outside the rows it is looked for in");
        // A page is opaque where nothing else is known of it.
        byte.unwrap_or(&255)
    }
}

impl Index<Range<usize>> for Backdrop {
    type Output = [u8];

    fn index(&self, at: Range<usize>) -> &[u8] {
        let first = self.rows.start * self.row_bytes;
        &self.bytes[at.start - first..at.end - first]
    }
}

/// The buffers kept between paints, every byte of them zero.
#[derive(Default)]
struct Kept {
    pixmap: Option<Pixmap>,
    /// Masks of one size. One is made only when none is left here, so they are never more
    /// than were in use at once.
    masks: Vec<Mask>,
}

impl Kept {
    /// Frees the masks of another size than this.
    fn keep_masks_of(&mut self, width: u32, height: u32) {
        let last = self.masks.last();
        if last.is_some_and(|mask| (mask.width(), mask.height()) != (width, height)) {
            self.masks.clear();
        }
    }
}

thread_local! {
    static KEPT: RefCell<Kept> = RefCell::default();
    /// Whether a page render on this thread keeps the buffers between paints.
    static IS_KEEPING: Cell<bool> = const { Cell::new(false) };
    /// For tests: every paint is taken to mark the whole page.
    #[cfg(test)]
    pub(crate) static READ_ALL_ROWS: Cell<bool> = const { Cell::new(false) };
}

/// While alive, buffers given back stay on this thread for the next paint; they are
/// freed when the outermost scope ends, so that none outlives its page.
pub(crate) struct PageBuffersScope {
    is_outermost: bool,
}

impl PageBuffersScope {
    pub(crate) fn begin() -> Self {
        Self {
            is_outermost: !IS_KEEPING.replace(true),
        }
    }
}

impl Drop for PageBuffersScope {
    fn drop(&mut self) {
        if self.is_outermost {
            IS_KEEPING.set(false);
            KEPT.take();
        }
    }
}

/// A transparent pixmap of the page's size; `None` when there is no memory for it.
pub(crate) fn clear_pixmap(width: u32, height: u32) -> Option<Pixmap> {
    let kept = KEPT.with_borrow_mut(|kept| kept.pixmap.take());
    let kept = kept.filter(|kept| (kept.width(), kept.height()) == (width, height));
    #[cfg(test)]
    assert!(kept
        .iter()
        .all(|kept| kept.data().iter().all(|&byte| byte == 0)));
    kept.or_else(|| Pixmap::new(width, height))
}

/// Keep `pixmap`, of which only `rows` were painted on, for the next paint.
pub(crate) fn give_back_pixmap(mut pixmap: Pixmap, rows: DeviceRows) {
    if IS_KEEPING.get() {
        let row_bytes = pixmap.width() as usize * 4;
        let rows = rows_on_page(rows, pixmap.height());
        pixmap.data_mut()[rows.start * row_bytes..rows.end * row_bytes].fill(0);
        KEPT.with_borrow_mut(|kept| kept.pixmap = Some(pixmap));
    }
}

/// A mask of the page's size that shows nothing; `None` when there is no memory for it.
pub(crate) fn clear_mask(width: u32, height: u32) -> Option<Mask> {
    let kept = KEPT.with_borrow_mut(|kept| {
        kept.keep_masks_of(width, height);
        kept.masks.pop()
    });
    #[cfg(test)]
    assert!(kept
        .iter()
        .all(|kept| kept.data().iter().all(|&byte| byte == 0)));
    kept.or_else(|| Mask::new(width, height))
}

/// Keep `mask`, which shows nothing outside `rows`, for the next paint.
pub(crate) fn give_back_mask(mask: Mask, rows: DeviceRows) {
    let rows = rows_on_page(rows, mask.height());
    let within = [0, rows.start, mask.width() as usize, rows.end];
    give_back_mask_within(mask, within);
}

/// Keep `mask`, which shows nothing outside the pixels `within`, for the next paint.
pub(crate) fn give_back_mask_within(mut mask: Mask, within: PixelBox) {
    if IS_KEEPING.get() {
        let [x0, y0, x1, y1] = within;
        let width = mask.width() as usize;
        for row in y0..y1 {
            mask.data_mut()[row * width + x0..row * width + x1].fill(0);
        }
        KEPT.with_borrow_mut(|kept| {
            kept.keep_masks_of(mask.width(), mask.height());
            kept.masks.push(mask);
        });
    }
}

#[cfg(test)]
#[path = "_tests/page_buffers__tests.rs"]
mod tests;
