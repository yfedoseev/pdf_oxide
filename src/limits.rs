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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ordinary_sizes_pass_and_their_length_is_the_product() {
        assert_eq!(sample_buffer_len(4960, 7016, 3, "t").unwrap(), 4960 * 7016 * 3);
        assert_eq!(sample_buffer_len(0, 7016, 3, "t").unwrap(), 0);
    }

    #[test]
    fn test_over_the_limit_is_an_error_naming_the_size() {
        let e = sample_buffer_len(300_000, 300_000, 1, "grey").unwrap_err();
        assert!(e.to_string().contains("300000x300000"), "{e}");
    }

    #[test]
    fn test_overflow_is_an_error_not_a_wrapped_length() {
        assert!(sample_buffer_len(u32::MAX, u32::MAX, usize::MAX, "t").is_err());
    }
}
