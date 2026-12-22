use super::jpeg_frame_within_ceiling;

/// A tiny CMYK JPEG whose frame header (SOF0) is rewritten to `w` x `h`.
fn cmyk_jpeg_declaring(w: u16, h: u16) -> Vec<u8> {
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 90)
        .encode(&[255u8, 0, 0, 0], 1, 1, jpeg_encoder::ColorType::Cmyk)
        .expect("encode cmyk jpeg");
    let sof = out
        .windows(2)
        .position(|p| p == [0xFF, 0xC0])
        .expect("baseline SOF0");
    // marker (2), length (2), precision (1), height (2), width (2)
    out[sof + 5..sof + 7].copy_from_slice(&h.to_be_bytes());
    out[sof + 7..sof + 9].copy_from_slice(&w.to_be_bytes());
    out
}

/// A real print-production scan is not refused: an A3 page at 600 dpi in CMYK is
/// 7016 x 9921 x 4 = 278 MB, over the 256 MiB a raw sample stream may declare but
/// a frame a decoder handles. Only a frame beyond any scan is refused.
#[test]
fn test_a_large_cmyk_scan_is_within_the_frame_ceiling_and_a_bomb_is_not() {
    // A scan that size is megabytes of compressed data, not a few hundred bytes.
    let mut scan = cmyk_jpeg_declaring(7016, 9921);
    scan.extend(std::iter::repeat_n(0u8, 2 * 1024 * 1024));
    assert!(jpeg_frame_within_ceiling(&scan));
    assert!(!jpeg_frame_within_ceiling(&cmyk_jpeg_declaring(65535, 65535)));
}

/// Past the raw-sample ceiling a frame must be backed by a compressed stream of
/// plausible size (a block takes at least a few bits, so even a blank page is
/// roughly 128:1): a few hundred bytes declaring 278 MB are a header, not a scan,
/// and the decoder would allocate its planes for them before reading further.
#[test]
fn test_a_frame_over_the_sample_ceiling_needs_a_stream_in_proportion() {
    assert!(!jpeg_frame_within_ceiling(&cmyk_jpeg_declaring(7016, 9921)));
    // Under the raw-sample ceiling the stream's size is not asked about.
    assert!(jpeg_frame_within_ceiling(&cmyk_jpeg_declaring(4000, 4000)));
}
