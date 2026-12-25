use super::{jpeg_is_within_limits, jpeg_scan_count};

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
    assert!(jpeg_is_within_limits(&scan));
    assert!(!jpeg_is_within_limits(&cmyk_jpeg_declaring(65535, 65535)));
}

/// Past the raw-sample ceiling a frame must be backed by a compressed stream of
/// plausible size (a block takes at least a few bits, so even a blank page is
/// roughly 128:1): a few hundred bytes declaring 278 MB are a header, not a scan,
/// and the decoder would allocate its planes for them before reading further.
#[test]
fn test_a_frame_over_the_sample_ceiling_needs_a_stream_in_proportion() {
    assert!(!jpeg_is_within_limits(&cmyk_jpeg_declaring(7016, 9921)));
    // Under the raw-sample ceiling the stream's size is not asked about.
    assert!(jpeg_is_within_limits(&cmyk_jpeg_declaring(4000, 4000)));
}

/// Each scan is a pass over the whole frame, and one that codes nothing takes ten bytes.
#[test]
fn test_a_jpeg_of_very_many_scans_is_over_the_limit() {
    let jpeg = cmyk_jpeg_declaring(64, 64);
    assert_eq!(jpeg_scan_count(&jpeg), 1);
    assert!(jpeg_is_within_limits(&jpeg));

    let end = jpeg.len() - 2; // EOI
    let with_scans = |more: usize| {
        let mut out = jpeg[..end].to_vec();
        for _ in 0..more {
            out.extend([0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 0, 0]);
        }
        out.extend(&jpeg[end..]);
        out
    };
    assert_eq!(jpeg_scan_count(&with_scans(99)), 100);
    assert!(jpeg_is_within_limits(&with_scans(99)));
    assert!(!jpeg_is_within_limits(&with_scans(100)));
}

/// What looks like a scan inside a segment (a thumbnail) or in stuffed data is none.
#[test]
fn test_only_the_scans_of_the_jpeg_itself_are_counted() {
    let jpeg = cmyk_jpeg_declaring(64, 64);
    let mut out = jpeg[..2].to_vec();
    out.extend([0xFF, 0xE1, 0, 12]);
    out.extend([0xFF, 0xDA].repeat(5));
    out.extend(&jpeg[2..]);
    assert_eq!(jpeg_scan_count(&out), 1);
}

/// What reads the samples asks for the limit first: a few hundred bytes that
/// declare 17 GB are refused, not allocated for.
#[test]
fn test_the_samples_of_a_jpeg_over_the_limit_are_not_decoded() {
    let bomb = cmyk_jpeg_declaring(65535, 65535);
    let over_the_limit = "Image error: JPEG: the frame declares more samples, or the file has \
                          more scans, than the decode limit";
    let refused = super::straight_cmyk_jpeg_samples(&bomb).unwrap_err();
    assert_eq!(refused.to_string(), over_the_limit);
    for components in [1, 3, 4] {
        let refused = super::dct_samples(&bomb, components).unwrap_err();
        assert_eq!(refused.to_string(), over_the_limit, "{components}");
    }
}

/// A large scan is decoded in its own components. Read as more than it has, it
/// is held to the limit of raw samples.
#[test]
fn test_a_large_scan_is_read_in_its_own_components() {
    let mut scan = cmyk_jpeg_declaring(7016, 9921);
    scan.extend(std::iter::repeat_n(0u8, 2 * 1024 * 1024));
    super::check_dct_frame(&scan, 4).unwrap();

    let mut gray = Vec::new();
    jpeg_encoder::Encoder::new(&mut gray, 90)
        .encode(&[0], 1, 1, jpeg_encoder::ColorType::Luma)
        .unwrap();
    let frame = gray.windows(2).position(|p| p == [0xFF, 0xC0]).unwrap();
    gray[frame + 5..frame + 7].copy_from_slice(&10_000u16.to_be_bytes());
    gray[frame + 7..frame + 9].copy_from_slice(&10_000u16.to_be_bytes());
    super::check_dct_frame(&gray, 1).unwrap();
    let refused = super::check_dct_frame(&gray, 3).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "Image error: JPEG samples: a 10000x10000 image of 3-byte samples is over the \
         268435456-byte decode limit"
    );
}

/// Such a JPEG keeps the colours its own markers say, and that `/ColorTransform`
/// was not applied is told.
#[test]
fn test_a_colour_transform_left_out_for_the_limit_is_reported() {
    use crate::extractors::warnings::drain_global_warnings;
    let mut bomb = cmyk_jpeg_declaring(65535, 65535);
    // Without the Adobe marker (APP14), which would decide instead.
    let marker = bomb.windows(2).position(|p| p == [0xFF, 0xEE]);
    if let Some(at) = marker {
        let length = usize::from(u16::from_be_bytes([bomb[at + 2], bomb[at + 3]]));
        bomb.drain(at..at + 2 + length);
    }
    let _ = drain_global_warnings();
    let kept = super::apply_dct_color_transform(bomb.clone(), Some(1), (65535, 65535));
    assert!(matches!(kept, super::DctSamples::Jpeg(jpeg) if jpeg == bomb));
    let warnings = drain_global_warnings();
    let messages: Vec<&str> = warnings.iter().map(|w| w.message.as_str()).collect();
    let told = "DCTDecode: /ColorTransform not applied: the JPEG is over the decode limit";
    assert_eq!(messages, [told]);
}
