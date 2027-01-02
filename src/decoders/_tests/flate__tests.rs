use super::*;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;

/// What flate2's readers recover of a damaged zlib stream: the zlib
/// prefix, or the raw deflate read past the two header bytes when that
/// is longer (the recovery the decoder tries for a damaged trailer).
fn reader_recovery(damaged: &[u8]) -> Vec<u8> {
    let mut zlib_prefix = Vec::new();
    let read = flate2::read::ZlibDecoder::new(damaged).read_to_end(&mut zlib_prefix);
    assert!(
        read.is_err() && !zlib_prefix.is_empty(),
        "premise: a damaged stream with a prefix"
    );
    let mut raw_prefix = Vec::new();
    let _ = flate2::read::DeflateDecoder::new(&damaged[2..]).read_to_end(&mut raw_prefix);
    if raw_prefix.len() > zlib_prefix.len() {
        raw_prefix
    } else {
        zlib_prefix
    }
}

/// `lines` content operators at scattered positions, compressed, with
/// `at` (a fraction of the compressed length) and the 40 bytes after it
/// damaged.
fn damaged_content_stream(lines: usize, at: f64) -> Vec<u8> {
    let mut seed = 0x9e37_79b9u32;
    let mut plain = Vec::new();
    for i in 0..lines {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        plain.extend_from_slice(
            format!("BT /F1 9 Tf {} {} Td (line {i}) Tj ET\n", seed % 600, (seed >> 10) % 800)
                .as_bytes(),
        );
    }
    let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
    e.write_all(&plain).unwrap();
    let mut damaged = e.finish().unwrap();
    let from = (damaged.len() as f64 * at) as usize;
    for b in &mut damaged[from..from + 40] {
        *b ^= 0x5a;
    }
    damaged
}

/// A damaged content stream decodes to no less than flate2's own readers
/// recover, small (one input block, as a page's content usually is) or
/// spanning several blocks: they drop what the read that meets the damage
/// had decoded before it.
#[test]
fn test_a_damaged_stream_keeps_the_prefix_the_reader_keeps() {
    for (lines, at) in [(120, 0.6), (400, 0.5), (40_000, 0.75)] {
        let damaged = damaged_content_stream(lines, at);
        let expected = reader_recovery(&damaged);
        let out = FlateDecoder::default()
            .decode(&damaged)
            .expect("a damaged prefix is recovered");
        assert!(out.starts_with(&expected), "{lines} lines");
    }
    assert!(damaged_content_stream(40_000, 0.75).len() > 2 * READER_BLOCK);
    assert!(damaged_content_stream(120, 0.6).len() < READER_BLOCK);
}

/// The kept inflate state reads a slice as a decoder built for it does: the
/// same bytes, the same error, the same bytes consumed, for whole, truncated
/// and raw streams, at a limit and without, one after another on the same
/// state; of a corrupt one it keeps no less.
#[test]
fn test_the_kept_inflate_state_reads_like_a_fresh_decoder() {
    let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
    let plain: Vec<u8> = (0..5000u32).flat_map(|i| (i % 251).to_le_bytes()).collect();
    e.write_all(&plain).unwrap();
    let whole = e.finish().unwrap();
    let mut corrupt = whole.clone();
    corrupt[40] ^= 0x5a;
    // A stream whose compressed form spans several of the reader's
    // 32 KB input blocks (bytes that barely compress), and a copy
    // damaged in its third block: what a decoder keeps of it depends on
    // the blocks it was offered.
    let mut seed = 0x2545_f491u32;
    let noisy: Vec<u8> = (0..200_000)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 24) as u8
        })
        .collect();
    let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
    e.write_all(&noisy).unwrap();
    let large = e.finish().unwrap();
    assert!(large.len() > 3 * READER_BLOCK, "premise: spans several blocks");
    let mut large_corrupt = large.clone();
    for b in &mut large_corrupt[2 * READER_BLOCK + 100..2 * READER_BLOCK + 140] {
        *b ^= 0xa5;
    }
    let mut garbage_after = whole.clone();
    garbage_after.extend_from_slice(b"trailing bytes");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("whole", whole.clone()),
        ("truncated", whole[..whole.len() / 2].to_vec()),
        ("no checksum", whole[..whole.len() - 4].to_vec()),
        ("corrupt", corrupt),
        ("garbage after", garbage_after),
        ("header only", whole[..2].to_vec()),
        ("empty", Vec::new()),
        ("large whole", large.clone()),
        ("large truncated", large[..large.len() * 2 / 3].to_vec()),
        ("large, corrupt past its first block", large_corrupt),
    ];
    let describe = |r: std::io::Result<usize>| match r {
        Ok(n) => format!("ok {n}"),
        Err(e) => format!("err {:?} {e}", e.kind()),
    };
    for limit in [u64::MAX, 1000, 0] {
        for (name, bytes) in &cases {
            for (zlib, skip) in [(true, 0), (false, 0), (false, 2.min(bytes.len()))] {
                let input = &bytes[skip..];
                // Both start from the same three bytes: `read_to_end` sizes
                // its reads by the vector it is given, and on an error what
                // it keeps is what the reads before the failing one returned.
                let mut fresh = vec![9u8; 3];
                let (fresh_read, fresh_in) = if zlib {
                    let mut d = flate2::read::ZlibDecoder::new(input).take(limit);
                    let r = d.read_to_end(&mut fresh);
                    (r, d.into_inner().total_in())
                } else {
                    let mut d = flate2::read::DeflateDecoder::new(input).take(limit);
                    let r = d.read_to_end(&mut fresh);
                    (r, d.into_inner().total_in())
                };
                let mut kept = vec![9u8; 3];
                let (kept_read, kept_in) = inflate_into(input, zlib, limit, &mut kept);
                let case = format!("{name}, zlib {zlib}, skip {skip}, limit {limit}");
                assert_eq!(&kept[..3], &[9, 9, 9], "{case}: appended, not overwritten");
                // Of a corrupt stream flate2's reader drops what the failing read had
                // decoded before the damage; that is kept here.
                let is_corrupt =
                    matches!(&fresh_read, Err(e) if e.kind() == std::io::ErrorKind::InvalidInput);
                if is_corrupt {
                    assert!(kept.starts_with(&fresh), "{case}: bytes");
                } else {
                    assert_eq!(kept[3..], fresh[3..], "{case}: bytes");
                }
                assert_eq!(describe(kept_read), describe(fresh_read), "{case}: result");
                assert_eq!(kept_in, fresh_in, "{case}: bytes consumed");
            }
        }
    }
}

// When a strategy's partial recovery emits garbage (valid-looking
// deflate bits that decode to pseudo-random bytes on a misaligned input),
// the decoder must not accept it. Strategy 5 already validates via PDF
// content-stream operators; strategies 1–4 now validate via
// `looks_like_real_stream`. This test pins that guard.
#[test]
fn looks_like_real_stream_rejects_repeating_garbage() {
    // Actual symptom from one file before the fix: 128 bytes
    // of `P\xffj!}\xef\xbd\xbd\xef\xbd\xbd...` high-bit-heavy repetition.
    let garbage = b"P\xffj!}\xef\xbd\xbd\xef\xbd\xbd\xef\xbd\xbd\xef\xbd\xbd\xef\xbd\xbd\xef\xbd\xbd\xef\xbd\xbd\xef\xbd\xbd".repeat(4);
    assert!(
        !looks_like_real_stream(&garbage),
        "misaligned-deflate garbage must be rejected as a partial recovery"
    );
}

#[test]
fn looks_like_real_stream_accepts_content_stream_operators() {
    let real = b"BT /F1 12 Tf 100 700 Td (hello) Tj ET";
    assert!(looks_like_real_stream(real));
}

#[test]
fn looks_like_real_stream_accepts_ascii_only_object_stream() {
    // Object-stream-like payload: ASCII, no content-stream operators.
    let object_stream = b"1 0 obj\n<< /Length 42 >>\nstream\nhello world\nendstream\nendobj\n";
    assert!(looks_like_real_stream(object_stream));
}

#[test]
fn looks_like_real_stream_rejects_empty() {
    assert!(!looks_like_real_stream(&[]));
}

fn recovery_reports() -> Vec<crate::extractors::warnings::Warning> {
    crate::extractors::warnings::drain_global_warnings()
        .into_iter()
        .filter(|w| w.message.contains("read through a recovery"))
        .collect()
}

/// A zlib stream whose header names another compression method than
/// deflate is still read, and the reading is reported.
#[test]
fn test_a_stream_with_a_wrong_compression_method_is_read_and_reported() {
    let original = b"BT /F1 12 Tf 72 700 Td (recovered text) Tj ET".repeat(4);
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&original).unwrap();
    let mut damaged = encoder.finish().unwrap();
    assert_eq!(damaged[0], 0x78);
    damaged[0] = 0x79; // compression method 9
    let _ = crate::extractors::warnings::drain_global_warnings();
    assert_eq!(FlateDecoder::default().decode(&damaged).unwrap(), original);
    let reports = recovery_reports();
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert_eq!(reports[0].spec_section, Some("7.4.4"));
}

/// Deflate data with no zlib wrapper is read and reported.
#[test]
fn test_a_raw_deflate_stream_is_read_and_reported() {
    // One stored, final deflate block (RFC 1951 §3.2.4): its first byte
    // names compression method 1, so it cannot pass as a zlib header.
    let data = b"BT (raw) Tj ET";
    let len = data.len() as u16;
    let mut raw = vec![0x01];
    raw.extend_from_slice(&len.to_le_bytes());
    raw.extend_from_slice(&(!len).to_le_bytes());
    raw.extend_from_slice(data);
    let _ = crate::extractors::warnings::drain_global_warnings();
    assert_eq!(FlateDecoder::default().decode(&raw).unwrap(), data);
    assert_eq!(recovery_reports().len(), 1);
}

/// **The control.** A whole zlib stream decodes with no report.
#[test]
fn test_a_whole_zlib_stream_is_not_reported() {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(b"BT (whole) Tj ET").unwrap();
    let whole = encoder.finish().unwrap();
    let _ = crate::extractors::warnings::drain_global_warnings();
    FlateDecoder::default().decode(&whole).unwrap();
    assert!(crate::extractors::warnings::drain_global_warnings().is_empty());
}

/// A stream no strategy can decode is reported as content lost, not only
/// logged.
#[test]
fn test_an_undecodable_stream_is_reported() {
    let _ = crate::extractors::warnings::drain_global_warnings();
    let junk: Vec<u8> = (0u32..200).map(|i| (i * 37 % 251) as u8 | 0x80).collect();
    assert!(FlateDecoder::default().decode(&junk).is_err());
    let warnings = crate::extractors::warnings::drain_global_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.category == crate::extractors::warnings::WarningCategory::ContentSkipped
                && w.message.contains("could not be decoded")),
        "{warnings:?}"
    );
}

/// A zero-length stream decodes to zero bytes rather than failing: an
/// empty Form XObject (what a zero-area transparency group is written as)
/// reaches the decoder this way, and an error there abandons the rest of
/// the parent content stream.
#[test]
fn test_empty_stream_decodes_to_no_bytes() {
    let decoded = FlateDecoder::default()
        .decode(&[])
        .expect("an empty stream must decode to zero bytes, not fail");
    assert!(
        decoded.is_empty(),
        "an empty stream must not invent bytes, got {}",
        decoded.len()
    );
}

/// A deflate stream that ends without its final block still yields the
/// bytes it did encode, as zlib-based readers return them. The payload is
/// binary, as an xref stream's is, so a content-stream heuristic cannot
/// be what accepts it.
#[test]
fn test_truncated_deflate_stream_yields_its_decoded_prefix() {
    let original: Vec<u8> = (0u16..600).map(|i| (i % 251) as u8).collect();
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&original).unwrap();
    let complete = encoder.finish().unwrap();
    // Cut the tail off: the final block and the checksum never arrive.
    let truncated = &complete[..complete.len() * 3 / 4];
    assert!(truncated.len() < complete.len());
    let decoded = FlateDecoder::default()
        .decode(truncated)
        .expect("a truncated deflate stream must still yield its decoded prefix");
    assert!(!decoded.is_empty(), "recovery returned nothing for a truncated stream");
    assert!(
        original.starts_with(&decoded),
        "recovered bytes must be a prefix of the original, not garbage"
    );
}

#[test]
fn test_flate_decode_simple() {
    let decoder = FlateDecoder::default();

    // Compress some data
    let original = b"Hello, FlateDecode!";
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(original).unwrap();
    let compressed = encoder.finish().unwrap();

    // Decompress
    let decoded = decoder.decode(&compressed).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_flate_decode_empty() {
    let decoder = FlateDecoder::default();

    // Compress empty data
    let original = b"";
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(original).unwrap();
    let compressed = encoder.finish().unwrap();

    let decoded = decoder.decode(&compressed).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_flate_decode_large_data() {
    let decoder = FlateDecoder::default();

    // Create large repeated data
    let original = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ".repeat(1000);
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&original).unwrap();
    let compressed = encoder.finish().unwrap();

    let decoded = decoder.decode(&compressed).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_flate_decode_invalid_data() {
    let decoder = FlateDecoder::default();

    // Invalid zlib data - should fail decompression
    // SPEC COMPLIANCE: We now correctly reject invalid compressed data
    // instead of returning it as raw data (which violated PDF spec)
    let invalid = b"This is not zlib compressed data";
    let result = decoder.decode(invalid);
    assert!(result.is_err());

    // Verify error message mentions spec compliance
    if let Err(e) = result {
        let error_msg = format!("{}", e);
        assert!(error_msg.contains("FlateDecode decompression failed"));
    }
}

#[test]
fn test_flate_decoder_name() {
    let decoder = FlateDecoder::default();
    assert_eq!(decoder.name(), "FlateDecode");
}

#[test]
fn test_flate_bomb_rejected() {
    // Verify that check_limit rejects output at or above the cap.
    let large = vec![0u8; DEFAULT_MAX_DECOMPRESSED_BYTES as usize];
    let result = check_limit(&large, DEFAULT_MAX_DECOMPRESSED_BYTES);
    assert!(result.is_err());
    let msg = format!("{}", result.unwrap_err());
    assert!(msg.contains("safety limit"));
}

#[test]
fn test_check_limit_below_threshold() {
    let small = vec![0u8; 1024];
    assert!(check_limit(&small, DEFAULT_MAX_DECOMPRESSED_BYTES).is_ok());
}

#[test]
fn test_custom_limit_accepts_data_within_limit() {
    // A decoder with a small cap should accept data below that cap.
    let original = b"x".repeat(512);
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&original).unwrap();
    let compressed = encoder.finish().unwrap();

    let decoder = FlateDecoder::with_limit(1024);
    let decoded = decoder.decode(&compressed).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_custom_limit_rejects_data_over_limit() {
    // A decoder with a tiny cap should reject data that exceeds it.
    let original = b"x".repeat(100);
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&original).unwrap();
    let compressed = encoder.finish().unwrap();

    let decoder = FlateDecoder::with_limit(10);
    let result = decoder.decode(&compressed);
    assert!(result.is_err(), "expected rejection when output exceeds custom limit");
}

#[test]
fn test_bomb_error_does_not_expose_internal_symbol_name() {
    // The user-facing error message must not reference internal symbol names.
    let large = vec![0u8; DEFAULT_MAX_DECOMPRESSED_BYTES as usize];
    let result = check_limit(&large, DEFAULT_MAX_DECOMPRESSED_BYTES);
    assert!(result.is_err());
    let msg = format!("{}", result.unwrap_err());
    assert!(
        !msg.contains("MAX_DECOMPRESSED_BYTES"),
        "error message must not reference internal symbol names: {msg}"
    );
}

#[test]
fn test_effective_limit_env_variable() {
    assert_eq!(effective_limit_from_str(None), DEFAULT_MAX_DECOMPRESSED_BYTES);
    assert_eq!(effective_limit_from_str(Some("64")), 64 * 1024 * 1024);
    assert_eq!(effective_limit_from_str(Some("not_a_number")), DEFAULT_MAX_DECOMPRESSED_BYTES);
}

/// The limit is never silently wrong: zero and a unit suffix fall back to
/// the default (with a warning), surrounding white space is read, and a
/// value out of range is clamped rather than overflowing.
#[test]
fn test_the_decompression_limit_rejects_zero_and_clamps_out_of_range_values() {
    let mib = 1024 * 1024;
    assert_eq!(effective_limit_from_str(Some("0")), DEFAULT_MAX_DECOMPRESSED_BYTES);
    assert_eq!(effective_limit_from_str(Some("64mb")), DEFAULT_MAX_DECOMPRESSED_BYTES);
    assert_eq!(effective_limit_from_str(Some(" 64 ")), 64 * mib);
    assert_eq!(effective_limit_from_str(Some("18000000000000000000")), 64 * 1024 * mib);
    assert_eq!(effective_limit_from_str(Some("99999999")), 64 * 1024 * mib);
    assert_eq!(effective_limit_from_str(Some("1")), mib);
}

/// A `/ToUnicode` CMap whose deflate payload is intact and whose Adler-32
/// trailer is not.
///
/// zlib verifies the checksum only after the last byte of payload, so the
/// data is fully recoverable; raw deflate over the same bytes with the two
/// header bytes skipped has no checksum to disagree with at all. What must
/// not happen is returning the truncated prefix zlib managed before it
/// noticed: on the real file that was 256 bytes of a 480-byte CMap, cut
/// mid-`beginbfchar`, so the CMap declared ten mappings and carried none
/// and its Type0 font fell back to raw CIDs — `+HOOR ZRUOG` for
/// `Hello world`.
fn cmap_with_a_bad_checksum() -> (Vec<u8>, Vec<u8>) {
    let payload = b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
/CIDSystemInfo <</Registry (Adobe) /Ordering (UCS) /Supplement 0>> def\n\
/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
10 beginbfchar\n<002B> <0048>\n<0048> <0065>\n<004F> <006C>\n<0052> <006F>\n\
<005A> <0077>\n<0055> <0072>\n<0047> <0064>\n<0037> <0054>\n<0056> <0073>\n\
<0057> <0074>\nendbfchar\nendcmap\n\
CMapName currentdict /CMap defineresource pop\nend\nend\n"
        .to_vec();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    std::io::Write::write_all(&mut enc, &payload).unwrap();
    let mut stream = enc.finish().unwrap();
    // Corrupt the Adler-32 in the trailer, leaving every payload byte
    // untouched.
    let last = stream.len() - 1;
    stream[last] ^= 0xFF;
    (stream, payload)
}

#[test]
fn test_a_damaged_trailer_does_not_truncate_the_payload() {
    let (stream, payload) = cmap_with_a_bad_checksum();
    // Premise: the fixture must actually fail the checksum, or this test
    // measures the ordinary success path.
    let mut plain = Vec::new();
    let failed =
        std::io::Read::read_to_end(&mut flate2::read::ZlibDecoder::new(&stream[..]), &mut plain)
            .is_err();
    assert!(failed, "premise: the fixture's checksum must be wrong");

    let out = FlateDecoder::default()
        .decode(&stream)
        .expect("a stream whose payload survives must decode");
    assert_eq!(
        out.len(),
        payload.len(),
        "the decoder returned {} of {} bytes. A damaged Adler-32 says nothing \
             about the payload, and a truncated CMap is worse than none: it \
             declares mappings it does not carry",
        out.len(),
        payload.len()
    );
    assert_eq!(out, payload, "the recovered bytes must be the payload itself");
}

#[test]
fn test_the_recovered_cmap_carries_its_last_mapping() {
    // The truncation cut mid-table, so the tail is the part that matters:
    // a CMap missing `endbfchar` maps nothing at all.
    let (stream, _) = cmap_with_a_bad_checksum();
    let out = FlateDecoder::default().decode(&stream).expect("decode");
    let text = String::from_utf8_lossy(&out);
    assert!(
        text.contains("<0057> <0074>") && text.contains("endbfchar"),
        "the recovered CMap stops before its last mapping and its \
             `endbfchar`; a Type0 font reading this falls back to raw CIDs.\n\
             Got {} bytes ending: {:?}",
        out.len(),
        text.chars().rev().take(40).collect::<String>()
    );
}

/// `data` as a zlib stream whose checksum is wrong.
fn with_a_bad_checksum(data: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data).unwrap();
    let mut stream = encoder.finish().unwrap();
    *stream.last_mut().unwrap() ^= 0xFF;
    stream
}

/// The checksum comes after all the data: a stream is not shorter for a wrong one,
/// whatever it holds. Text that was left out here would be there for another reader,
/// and a redaction would not see it.
#[test]
fn test_a_stream_with_a_wrong_checksum_is_read_to_its_end() {
    let text = |lines: usize| -> Vec<u8> {
        (0..lines)
            .flat_map(|i| {
                format!("BT 1 0 0 1 {} {i} Tm (line {i}) Tj ET\n", i * 7 % 600).into_bytes()
            })
            .collect()
    };
    let samples: Vec<u8> = (0..70_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    for data in [
        text(1),
        text(40),
        text(9_000),
        samples[..300].to_vec(),
        samples,
    ] {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let out = FlateDecoder::default()
            .decode(&with_a_bad_checksum(&data))
            .expect("the data is whole");
        assert!(out == data, "{} of {} bytes", out.len(), data.len());
        assert_eq!(recovery_reports().len(), 1);
    }
}

/// Data behind a zlib header begins after it. The bytes of that header may begin a
/// raw stream as well, which would hold other text than every reader of zlib finds.
#[test]
fn test_a_zlib_header_is_not_read_as_data() {
    let other = b"BT (other) Tj ET ".repeat(200);
    // 0x78 0x01 are a zlib header, and the beginning of a stored block (RFC 1951
    // §3.2.4) of 0x0701 bytes; 0x07 begins a block of a type there is none of.
    let mut stream = vec![0x78, 0x01, 0x07, 0xFE, 0xF8];
    stream.extend_from_slice(&other[..0x0701]);
    stream.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    let mut as_raw = Vec::new();
    assert!(inflate_into(&stream, false, 1 << 20, &mut as_raw).0.is_ok());
    assert!(as_raw == other[..0x0701]);
    assert!(FlateDecoder::default().decode(&stream).is_err());
}

/// The attempts at a damaged stream share what one stream may cost.
#[test]
fn test_the_attempts_at_a_damaged_stream_share_a_limit() {
    let zeros = |length: usize| {
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&vec![0; length]).unwrap();
        encoder.finish().unwrap()
    };
    let stream = zeros(600);
    let mut attempts = Attempts::new(&stream, 1_000);
    let mut output = Vec::new();
    let read = attempts.inflate(&stream, false, &mut output);
    assert_eq!((read.unwrap().unwrap(), output.len()), (600, 600));
    let refused = attempts.inflate(&stream, false, &mut output);
    assert_eq!(
        refused.unwrap_err().to_string(),
        check_limit(&[0; 1_000], 1_000).unwrap_err().to_string()
    );

    let noise: Vec<u8> = (0..200_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), Compression::none());
    encoder.write_all(&noise).unwrap();
    let stored = encoder.finish().unwrap();
    let mut attempts = Attempts::new(&stored, 1 << 20);
    assert!(attempts
        .inflate(&stored, false, &mut output)
        .unwrap()
        .is_ok());
    let read = attempts.inflate(&stored, false, &mut output).unwrap();
    assert_eq!(read.unwrap_err().to_string(), "no more attempts");
    assert_eq!(output, b"");
}
