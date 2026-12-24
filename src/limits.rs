//! Allocation limits for buffers whose size the file declares.
//!
//! A dictionary can declare any `/Width` and `/Height` (ISO 32000-1:2008
//! Table 89 sets no ceiling), and the product of a few integers read from the
//! file is not a size the process can be trusted to allocate: an allocation
//! the allocator cannot satisfy aborts the process rather than returning an
//! error. Annex C leaves implementation limits to the implementation; this is
//! the crate's one limit for a decoded sample buffer, asked before the buffer
//! is allocated, so every decode path refuses the same sizes.

use crate::error::{Error, Result};

/// Largest decoded sample buffer any one image may need: 256 MiB.
///
/// A 600 dpi A4 page in RGB is 104 MB of samples and a 1200 dpi A4 page in
/// grey 139 MB, so a legitimate image does not reach it; a hostile
/// `/Width` × `/Height` does.
pub(crate) const MAX_SAMPLE_BUFFER_BYTES: usize = 256 * 1024 * 1024;

/// The most samples a JPEG's own frame header may declare for a decode to samples:
/// 1 GiB. Higher than [`MAX_SAMPLE_BUFFER_BYTES`] because a real print-production
/// scan (an A3 page at 600 dpi in CMYK is 278 MB) is a frame a decoder handles; the
/// header is two 16-bit sizes, so a few hundred bytes can declare 17 GB.
pub(crate) const MAX_JPEG_FRAME_BYTES: usize = 1024 * 1024 * 1024;

/// The most scans a JPEG may have. Each is a pass over the whole frame, however few
/// bytes it takes; an encoder writes about ten, and the decoder of the other JPEG paths
/// stops at the same number.
pub(crate) const MAX_JPEG_SCANS: usize = 100;

/// Above [`MAX_SAMPLE_BUFFER_BYTES`] a JPEG frame is accepted only if its stream is at
/// least one byte per this many declared samples. A block costs a few bits at the very
/// least (about 128 samples a byte for a blank page); 512 leaves four times that.
pub(crate) const JPEG_MAX_SAMPLES_PER_BYTE: usize = 512;

/// The byte length of a `width` × `height` buffer of `bytes_per_sample`-byte
/// samples, or an error naming the declared size when the product overflows
/// or exceeds [`MAX_SAMPLE_BUFFER_BYTES`].
///
/// `what` names the buffer in the error ("CCITT grey samples").
pub(crate) fn sample_buffer_len(
    width: u32,
    height: u32,
    bytes_per_sample: usize,
    what: &str,
) -> Result<usize> {
    sample_buffer_len_within(width, height, bytes_per_sample, what, MAX_SAMPLE_BUFFER_BYTES)
}

/// [`sample_buffer_len`] against a limit the caller names (the decompression limit,
/// for a filtered image stream).
pub(crate) fn sample_buffer_len_within(
    width: u32,
    height: u32,
    bytes_per_sample: usize,
    what: &str,
    limit: usize,
) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .filter(|&n| n <= limit)
        .ok_or_else(|| {
            Error::Image(format!(
                "{what}: a {width}x{height} image of {bytes_per_sample}-byte samples \
                 is over the {limit}-byte decode limit"
            ))
        })
}

/// How much work the draws made inside *repeated* form XObjects may add up to
/// in one walk of a page.
///
/// A form drawn once costs what its content holds, and a page's own draws cost
/// what the page holds. A form drawn again costs its content again, and one
/// that draws the next form twice doubles the draws at every level (ISO
/// 32000-1:2008 §8.10.1 sets no limit): a few kilobytes came to millions. Only
/// what a repeated form draws is counted, so a page's own content, and every
/// form's first drawing, is always read whole.
pub(crate) const MAX_REPEATED_FORM_WORK: usize = 250_000;

/// The most content, in decoded bytes, that repeated forms may replay in one
/// walk of a page. Not everything a form does is a draw a walk counts, and
/// reading it costs time too.
pub(crate) const MAX_REPEATED_FORM_CONTENT: usize = 32 * 1024 * 1024;

/// The counts of [`MAX_REPEATED_FORM_WORK`] and [`MAX_REPEATED_FORM_CONTENT`]
/// over one walk.
#[derive(Debug, Default)]
pub(crate) struct FormBudget {
    seen: std::collections::HashSet<crate::object::ObjectRef>,
    /// For each form being walked, whether it is a repeat or inside one.
    open: Vec<bool>,
    spent: usize,
    replayed: usize,
    reported: bool,
}

impl FormBudget {
    fn in_repeat(&self) -> bool {
        self.open.last() == Some(&true)
    }

    /// Begin a form, to be ended by [`Self::leave`]; `false`, with nothing
    /// begun, when it is a repeat and the budget is spent.
    pub(crate) fn enter(&mut self, form: Option<crate::object::ObjectRef>) -> bool {
        let again = form.is_some_and(|f| !self.seen.insert(f));
        self.open.push(again || self.in_repeat());
        let within = self.charge(1);
        if !within {
            self.leave();
        }
        within
    }

    /// Count the content, `length` decoded bytes, of the form just begun;
    /// `false`, with the form ended, when it is a repeat and there is no
    /// budget left for it.
    pub(crate) fn read_content(&mut self, length: usize) -> bool {
        if self.in_repeat() {
            self.replayed = self.replayed.saturating_add(length);
            if self.is_spent() {
                self.report();
                self.leave();
                return false;
            }
        }
        true
    }

    fn is_spent(&self) -> bool {
        self.spent > MAX_REPEATED_FORM_WORK || self.replayed > MAX_REPEATED_FORM_CONTENT
    }

    fn report(&mut self) {
        if !std::mem::replace(&mut self.reported, true) {
            crate::extractors::warnings::report_content_skipped(format!(
                "form XObjects drawn again and again came to more than \
                 {MAX_REPEATED_FORM_WORK} draws or {MAX_REPEATED_FORM_CONTENT} bytes of content \
                 on one page; the rest are left out"
            ));
        }
    }

    /// How many forms are being walked, for [`Self::leave_to`].
    pub(crate) fn depth(&self) -> usize {
        self.open.len()
    }

    /// End every form begun since there were `depth`.
    pub(crate) fn leave_to(&mut self, depth: usize) {
        self.open.truncate(depth);
    }

    pub(crate) fn leave(&mut self) {
        self.open.pop();
    }

    /// Count `work` done by the content now being walked; `false`, reported
    /// once, when a repeated form has no budget left for it.
    pub(crate) fn charge(&mut self, work: usize) -> bool {
        if !self.in_repeat() {
            return true;
        }
        self.spent = self.spent.saturating_add(work);
        if self.is_spent() {
            self.report();
            return false;
        }
        true
    }
}

#[cfg(test)]
#[path = "_tests/limits__tests.rs"]
mod tests;
