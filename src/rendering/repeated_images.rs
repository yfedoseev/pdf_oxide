//! Images a page draws more than once: what one is prepared as, kept for the next
//! draw, and how much reading them again may cost.
//!
//! A `Do` is a few bytes and the image it draws may have millions of samples (ISO
//! 32000-1:2008 §8.9.5), so the work of a page is not bounded by its size unless a
//! repeated image is.

use std::collections::HashSet;
use std::sync::Arc;

use tiny_skia::{Pixmap, Transform};

use super::scope::ColorSpaces;
use crate::document::PdfDocument;
use crate::object::{Object, ObjectRef};

/// The samples a page's images may have together, each counted for every time it is
/// read but the first.
const MAX_SAMPLES_READ_AGAIN: u64 = 1 << 30;

#[cfg(test)]
thread_local! {
    /// The limit for the pages this thread draws, for tests of what is past it.
    pub(crate) static SAMPLES_READ_AGAIN: std::cell::Cell<u64> =
        const { std::cell::Cell::new(MAX_SAMPLES_READ_AGAIN) };
}

/// The entries of a `/Mask` array an image is kept with: a range for each of its
/// colour components (§8.9.6.4).
const MAX_KEPT_MASK_ENTRIES: usize = 2 * crate::limits::MAX_COLOUR_COMPONENTS;

/// What a page has read of its images.
pub(crate) struct ImageReads {
    seen: HashSet<ObjectRef>,
    left: u64,
}

impl Default for ImageReads {
    fn default() -> Self {
        #[cfg(not(test))]
        let left = MAX_SAMPLES_READ_AGAIN;
        #[cfg(test)]
        let left = SAMPLES_READ_AGAIN.get();
        Self {
            seen: HashSet::new(),
            left,
        }
    }
}

impl ImageReads {
    pub(crate) fn has_seen(&self, image: Option<ObjectRef>) -> bool {
        image.is_some_and(|r| self.seen.contains(&r))
    }

    /// Whether the samples of `image` are still read. An inline image (§8.9.7) has no
    /// object to tell it by, and is counted each time.
    pub(crate) fn take(
        &mut self,
        image: &Object,
        object: Option<ObjectRef>,
        doc: &PdfDocument,
    ) -> bool {
        if object.is_some_and(|r| self.seen.insert(r)) {
            return true;
        }
        let masks = ["SMask", "Mask"].iter().filter_map(|key| {
            let mask = image.as_dict()?.get(*key)?.as_reference()?;
            doc.load_object_shared(mask).ok()
        });
        let read = masks.map(|mask| samples_of(&mask)).sum::<u64>() + samples_of(image);
        let rest = self.left.checked_sub(read).filter(|rest| *rest > 0);
        if rest.is_none() && self.left > 0 {
            super::page_renderer::report_skipped(
                "the page draws its images again more often than a page's budget allows; \
                 not all of them are drawn"
                    .to_string(),
            );
        }
        self.left = rest.unwrap_or(0);
        rest.is_some()
    }
}

/// How many samples `image` states, and one for finding out.
fn samples_of(image: &Object) -> u64 {
    let side = |key: &str| {
        let stated = image.as_dict().and_then(|d| d.get(key)?.as_integer());
        stated.map_or(0, |n| n.clamp(0, i64::from(u32::MAX)) as u64)
    };
    side("Width")
        .saturating_mul(side("Height"))
        .clamp(1, u64::MAX >> 2)
}

/// An image ready to be composited.
pub(crate) struct PreparedImage {
    pub(crate) pixels: Pixmap,
    /// Whether these are the device's own pixels, to be placed and not scaled.
    pub(crate) is_to_size: bool,
}

/// What the preparation of an image read: two that agree in it are the same.
pub(crate) struct PreparedFrom {
    image: ObjectRef,
    /// The image's size on the page, its place aside.
    shape: [u32; 4],
    page: (u32, u32),
    intent: crate::color::RenderingIntent,
    color_spaces: ColorSpaces,
    masks: [Option<Object>; 2],
}

impl PreparedFrom {
    /// `None` for an image that is prepared each time: an inline one, or one with a
    /// mask that is no reference and no short array.
    pub(crate) fn of(
        image: Option<ObjectRef>,
        transform: Transform,
        page: (u32, u32),
        intent: crate::color::RenderingIntent,
        color_spaces: &ColorSpaces,
        masks: [Option<&Object>; 2],
    ) -> Option<Self> {
        let is_short = |mask: &Object| match mask {
            Object::Reference(_) => true,
            Object::Array(ranges) => ranges.len() <= MAX_KEPT_MASK_ENTRIES,
            _ => false,
        };
        if !masks.iter().flatten().all(|mask| is_short(mask)) {
            return None;
        }
        Some(Self {
            image: image?,
            shape: [transform.sx, transform.kx, transform.ky, transform.sy].map(f32::to_bits),
            page,
            intent,
            color_spaces: color_spaces.clone(),
            masks: masks.map(|mask| mask.cloned()),
        })
    }

    fn is(&self, other: &Self) -> bool {
        (self.image, self.shape, self.page, self.intent)
            == (other.image, other.shape, other.page, other.intent)
            && self.masks == other.masks
            && self.color_spaces.is(&other.color_spaces)
    }
}

/// The images a page keeps as they were prepared.
#[derive(Default)]
pub(crate) struct PreparedImages {
    kept: Vec<(PreparedFrom, Arc<PreparedImage>)>,
}

/// How many images are kept, each looked at for a draw.
const MAX_PREPARED_IMAGES: usize = 64;

impl PreparedImages {
    pub(crate) fn find(&self, from: &PreparedFrom) -> Option<Arc<PreparedImage>> {
        let found = self.kept.iter().rev().find(|(kept, _)| kept.is(from));
        found.map(|(_, image)| Arc::clone(image))
    }

    /// Keeps `image`, in place of the oldest when there are many. Returns the bytes
    /// more that are held.
    pub(crate) fn keep(&mut self, from: PreparedFrom, image: &Arc<PreparedImage>) -> isize {
        let bytes = |image: &PreparedImage| image.pixels.data().len() as isize;
        let dropped = if self.kept.len() >= MAX_PREPARED_IMAGES {
            bytes(&self.kept.remove(0).1)
        } else {
            0
        };
        self.kept.push((from, Arc::clone(image)));
        bytes(image) - dropped
    }
}

#[cfg(test)]
#[path = "_tests/repeated_images__tests.rs"]
mod tests;
