//! The clips of the open graphics states, as masks of the page's size.

use std::sync::Arc;

use tiny_skia::{FillRule, Mask, Path, Pixmap, Transform};

use super::page_buffers::{clear_mask, give_back_mask_within, give_back_pixmap, rows_on_page};
use super::page_buffers::{DeviceRows, PixelBox};
use super::page_renderer::{max_clip_mask_depth, report_skipped, shared_empty_mask};

struct Level {
    mask: Option<Arc<Mask>>,
    /// The pixels outside which the mask shows nothing, when they are known.
    within: Option<PixelBox>,
}

/// The clip of each open graphics state, the innermost last.
///
/// Saving a state shares its mask; narrowing the clip gives the state a new one, so that
/// `Q` finds the clip `q` saved (§8.4.4). A content stream may set a small clip thousands
/// of times: a mask no state has any more is cleared where it showed something and is the
/// next one, so a clip costs what it covers and not what the page does.
pub(super) struct ClipStack {
    levels: Vec<Level>,
}

impl ClipStack {
    pub(super) fn new(initial: Option<Arc<Mask>>) -> Self {
        let level = Level {
            mask: initial,
            within: None,
        };
        Self {
            levels: vec![level],
        }
    }

    /// How many states are saved.
    pub(super) fn saved(&self) -> usize {
        self.levels.len().saturating_sub(1)
    }

    /// `q`
    pub(super) fn save(&mut self) {
        let saved = self.levels.last().map(|level| Level {
            mask: level.mask.clone(),
            within: level.within,
        });
        self.levels.extend(saved);
    }

    /// `Q`; `false` where no state is saved.
    pub(super) fn restore(&mut self) -> bool {
        if self.saved() == 0 {
            return false;
        }
        if let Some(ended) = self.levels.pop() {
            ended.give_back();
        }
        true
    }

    /// The clip in force.
    pub(super) fn current(&self) -> Option<&Arc<Mask>> {
        self.levels.last().and_then(|level| level.mask.as_ref())
    }

    /// The clip in force, to paint under.
    pub(super) fn mask(&self) -> Option<&Mask> {
        self.current().map(Arc::as_ref)
    }

    /// Makes `mask`, which shows nothing outside the pixels `within`, the clip in force.
    pub(super) fn set(&mut self, mask: Arc<Mask>, within: PixelBox) {
        let level = Level {
            mask: Some(mask),
            within: Some(within),
        };
        if let Some(current) = self.levels.last_mut() {
            std::mem::replace(current, level).give_back();
        }
    }

    /// Whether the state in force, the `depth`-th, may have a mask of its own on a page of
    /// `size`. Each saved state keeps the mask it has; past the depth that is kept for, the
    /// clip is made empty instead: a limit errs towards painting less, and is reported.
    pub(super) fn may_narrow(&mut self, depth: usize, size: (u32, u32)) -> bool {
        let max_depth = max_clip_mask_depth(size.0, size.1);
        let is_shared = |mask: &Arc<Mask>| Arc::strong_count(mask) > 1;
        if depth <= max_depth || !self.current().is_none_or(is_shared) {
            return true;
        }
        let Some(empty) = shared_empty_mask(size.0, size.1) else {
            return false;
        };
        if !self.current().is_some_and(|mask| Arc::ptr_eq(mask, &empty)) {
            report_skipped(format!(
                "a clipping path nested {depth} graphics states deep, past the {max_depth} that \
                 are kept, is not applied; what it encloses is not painted"
            ));
            self.set(empty, [0; 4]);
        }
        false
    }

    /// Narrows the clip on a page of `size` to `path` under `transform` (§8.5.4).
    /// `product` is that of two levels of coverage.
    ///
    /// The path's coverage is nothing outside its bounds, so only the pixels there are
    /// looked at.
    pub(super) fn narrow(
        &mut self,
        path: &Path,
        fill_rule: FillRule,
        transform: Transform,
        size: (u32, u32),
        product: impl Fn(u8, u8) -> u8,
    ) {
        let Some(mut mask) = clear_mask(size.0, size.1) else {
            return;
        };
        let mut within = [0; 4];
        if let Some(path) = path.clone().transform(transform) {
            mask.fill_path(&path, fill_rule, true, Transform::identity());
            within = pixels_around(&path, size);
        }
        if let Some(current) = self.mask() {
            multiply(&mut mask, current, within, product);
        }
        self.set(Arc::new(mask), within);
    }

    /// Narrows the clip to the text in `glyphs`, painted in `rows` only, and gives the
    /// pixmap back. Text without an outline leaves the clip as it is (§9.3.6).
    pub(super) fn narrow_to_text(&mut self, glyphs: Pixmap, rows: DeviceRows, depth: usize) {
        let size = (glyphs.width(), glyphs.height());
        let width = size.0 as usize;
        let inked = rows_on_page(rows, size.1);
        let marked = inked.start * width..inked.end * width;
        let pixels = &glyphs.data().as_chunks::<4>().0[marked.clone()];
        if pixels.iter().any(|pixel| pixel[3] != 0) && self.may_narrow(depth, size) {
            if let Some(mut mask) = clear_mask(size.0, size.1) {
                for (level, pixel) in mask.data_mut()[marked].iter_mut().zip(pixels) {
                    *level = pixel[3];
                }
                let within = [0, inked.start, width, inked.end];
                if let Some(current) = self.mask() {
                    multiply(&mut mask, current, within, product_rounded_down);
                }
                self.set(Arc::new(mask), within);
            }
        }
        give_back_pixmap(glyphs, rows);
    }
}

impl Drop for ClipStack {
    fn drop(&mut self) {
        while let Some(level) = self.levels.pop() {
            level.give_back();
        }
    }
}

impl Level {
    /// Lets the next clip have the mask, if no other state has it.
    fn give_back(self) {
        let mask = self.mask.and_then(|mask| Arc::try_unwrap(mask).ok());
        if let Some((mask, within)) = mask.zip(self.within) {
            give_back_mask_within(mask, within);
        }
    }
}

/// The product of two levels of coverage, rounded down.
pub(super) fn product_rounded_down(one: u8, other: u8) -> u8 {
    (u32::from(one) * u32::from(other) / 255) as u8
}

/// The product of two levels of coverage as the rasterizer has it, rounded to the nearest.
pub(super) fn product_rounded(one: u8, other: u8) -> u8 {
    let product = u32::from(one) * u32::from(other) + 128;
    ((product + (product >> 8)) >> 8) as u8
}

/// Multiplies `mask` by `by`, a mask of the same size, in the pixels `within`.
fn multiply(mask: &mut Mask, by: &Mask, within: PixelBox, product: impl Fn(u8, u8) -> u8) {
    let [x0, y0, x1, y1] = within;
    let width = mask.width() as usize;
    for row in y0..y1 {
        let run = row * width + x0..row * width + x1;
        #[cfg(test)]
        PIXELS_MULTIPLIED.set(PIXELS_MULTIPLIED.get() + run.len());
        let levels = mask.data_mut()[run.clone()].iter_mut();
        for (level, &other) in levels.zip(&by.data()[run]) {
            *level = product(*level, other);
        }
    }
}

/// The pixels of a page of `size` that `path`, in device space, can leave coverage on:
/// those around it and one more at each side.
fn pixels_around(path: &Path, size: (u32, u32)) -> PixelBox {
    let bounds = path.bounds();
    let on_page = |edge: f32, side: u32| edge.clamp(0.0, side as f32) as usize;
    [
        on_page(bounds.left().floor() - 1.0, size.0),
        on_page(bounds.top().floor() - 1.0, size.1),
        on_page(bounds.right().ceil() + 1.0, size.0),
        on_page(bounds.bottom().ceil() + 1.0, size.1),
    ]
}

#[cfg(test)]
thread_local! {
    pub(super) static PIXELS_MULTIPLIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "_tests/clip_stack__tests.rs"]
mod tests;
