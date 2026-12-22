use super::*;
use weezl::{encode::Encoder as LzwEncoder, BitOrder};

/// `n` CLEAR codes (256, nine bits each), then EOD.
fn clear_codes(n: usize) -> Vec<u8> {
    let mut bits: Vec<bool> = Vec::with_capacity(9 * (n + 1));
    for code in std::iter::repeat_n(256u16, n).chain([257]) {
        bits.extend((0..9).rev().map(|b| code >> b & 1 == 1));
    }
    bits.chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (7 - i)))
        })
        .collect()
}

/// A CLEAR code resets the table to its 258 initial codes. Rebuilding
/// those from scratch at every CLEAR made a stream of CLEARs cost 256
/// allocations per nine bits. A comparison, not a duration: the same
/// number of literal codes sets the scale on any machine.
#[test]
fn test_clear_codes_cost_no_more_than_literal_codes() {
    let n = 200_000;
    let clears = clear_codes(n);
    // The same number of nine-bit codes, each a literal byte, with a CLEAR
    // before the table fills.
    let mut bits: Vec<bool> = Vec::new();
    for i in 0..n {
        let code: u16 = if i % 200 == 0 { 256 } else { 65 };
        bits.extend((0..9).rev().map(|b| code >> b & 1 == 1));
    }
    bits.extend((0..9).rev().map(|b| 257u16 >> b & 1 == 1));
    let literals: Vec<u8> = bits
        .chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (7 - i)))
        })
        .collect();
    let time = |data: &[u8]| {
        (0..3)
            .map(|_| {
                let start = crate::test_clock::thread_cpu();
                let _ = decode_lzw_custom(data, u64::MAX, true);
                crate::test_clock::thread_cpu().saturating_sub(start)
            })
            .min()
            .expect("three runs")
    };
    let (clear, literal) = (time(&clears), time(&literals));
    assert!(
        clear.as_secs_f64() < 4.0 * literal.as_secs_f64().max(1e-4),
        "{n} CLEAR codes took {clear:?}, {n} literal codes {literal:?}"
    );
}

/// Text long enough for the table to pass 511 and 1023 entries, so the
/// code-size switch matters.
fn switch_crossing_text() -> Vec<u8> {
    (0..400u32)
        .flat_map(|i| format!("{} {} ", i * 7919 % 1000, i * 31).into_bytes())
        .collect()
}

/// A stream cut before its end-of-data code: its last byte, which holds
/// that code, dropped. The last code may lose its bits with it.
fn without_eod(encoded: &[u8]) -> &[u8] {
    &encoded[..encoded.len() - 1]
}

/// `/EarlyChange` chooses the switch: each stream decodes under the switch
/// it was encoded with, with or without its end-of-data code.
#[test]
fn test_early_change_selects_the_code_size_switch() {
    let data = switch_crossing_text();
    let early = LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8)
        .encode(&data)
        .unwrap();
    let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
    assert_ne!(early, late, "the text crosses a code-size switch");
    assert_eq!(decode_lzw(&early, true).unwrap(), data);
    assert_eq!(decode_lzw(&late, false).unwrap(), data);
    for (stream, switch) in [(&early, true), (&late, false)] {
        let decoded = decode_lzw(without_eod(stream), switch).unwrap();
        assert!(data.starts_with(&decoded) && decoded.len() + 8 > data.len());
    }
}

/// A stream that does not decode under its declared switch is read with
/// the other one rather than lost.
#[test]
fn test_a_stream_with_the_wrong_switch_declared_still_decodes() {
    let data = switch_crossing_text();
    let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
    assert_eq!(decode_lzw(&late, true).unwrap(), data);
}

/// A stream written with the switch it declares is decoded in one pass:
/// the other switch is tried only after the declared one fails. A
/// decoder that tried one reader and fell back to another decoded every
/// such stream twice.
#[test]
fn test_a_stream_with_its_declared_switch_is_decoded_in_one_pass() {
    let data: Vec<u8> = (0..20_000u32).map(|k| (k * 7 % 251) as u8).collect();
    let early = LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8)
        .encode(&data)
        .unwrap();
    let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
    for (stream, declared) in [(&early, true), (&late, false)] {
        crate::work::reset();
        let _ = crate::extractors::warnings::drain_global_warnings();
        assert_eq!(decode_lzw(stream, declared).unwrap(), data);
        // No reader was tried and given up on: nothing is reported.
        assert!(crate::extractors::warnings::drain_global_warnings().is_empty());
        assert_eq!(
            crate::work::count(crate::work::Work::LzwPasses),
            1,
            "passes over a stream that decodes with its declared switch"
        );
    }
}

/// The decoder against the external encoder: pseudo-random data of many
/// lengths and alphabets, both code-size switches, past the table's
/// 4,096 entries and its clearing, round-trips exactly.
#[test]
fn test_decoder_matches_the_reference_encoder() {
    let mut state = 0x2545_F491_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for len in [0usize, 1, 2, 3, 255, 4_096, 20_000, 120_000] {
        for alphabet in [2u32, 16, 256] {
            let data: Vec<u8> = (0..len)
                .map(|_| (next() % alphabet).to_le_bytes()[0])
                .collect();
            let early = LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8)
                .encode(&data)
                .unwrap();
            let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
            assert_eq!(decode_lzw(&early, true).unwrap(), data, "len {len} /{alphabet}");
            assert_eq!(decode_lzw(&late, false).unwrap(), data, "len {len} /{alphabet}");
        }
    }
}

#[test]
fn test_lzw_decode_simple() {
    let decoder = LzwDecoder;

    // Compress some data
    let original = b"ABCABCABCABC";
    let mut encoder = LzwEncoder::new(BitOrder::Msb, 8);
    let compressed = encoder.encode(original).unwrap();

    // Decompress
    let decoded = decoder.decode(&compressed).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_lzw_decode_empty() {
    let decoder = LzwDecoder;

    let original = b"";
    let mut encoder = LzwEncoder::new(BitOrder::Msb, 8);
    let compressed = encoder.encode(original).unwrap();

    let decoded = decoder.decode(&compressed).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_lzw_decode_repeated_pattern() {
    let decoder = LzwDecoder;

    // LZW is efficient with repeated patterns
    let original = b"The quick brown fox jumps over the lazy dog. ".repeat(10);
    let mut encoder = LzwEncoder::new(BitOrder::Msb, 8);
    let compressed = encoder.encode(&original).unwrap();

    let decoded = decoder.decode(&compressed).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn test_lzw_decode_invalid_data() {
    let decoder = LzwDecoder;

    // Invalid LZW data: its first nine bits are the code 168, its next
    // nine the code 417, which no table holds yet. The one byte decoded
    // before it is kept and the loss reported.
    let invalid = b"This is not LZW compressed data";
    let _ = crate::extractors::warnings::drain_global_warnings();
    assert_eq!(decoder.decode(invalid).unwrap(), [168]);
    assert_eq!(lost_reports().len(), 1);

    // A first code no table holds decodes to nothing: an error.
    let _ = crate::extractors::warnings::drain_global_warnings();
    assert!(decoder.decode(&codes(&[300, 65])).is_err());
}

/// Nine-bit codes, MSB first, padded with zero bits.
fn codes(codes: &[u16]) -> Vec<u8> {
    let bits: Vec<bool> = codes
        .iter()
        .flat_map(|&c| (0..9).rev().map(move |b| c >> b & 1 == 1))
        .collect();
    bits.chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (7 - i)))
        })
        .collect()
}

fn lost_reports() -> Vec<crate::extractors::warnings::Warning> {
    crate::extractors::warnings::drain_global_warnings()
        .into_iter()
        .filter(|w| {
            w.category == crate::extractors::warnings::WarningCategory::ContentSkipped
                && w.message.contains("recovered only in part")
        })
        .collect()
}

/// The text decoded before an invalid code is kept, and the loss is
/// reported.
#[test]
fn test_a_stream_broken_by_an_invalid_code_keeps_what_was_decoded() {
    // CLEAR, "BT (", then a code past the table, then more text.
    let mut stream = vec![256, u16::from(b'B'), u16::from(b'T'), 32, u16::from(b'(')];
    stream.extend([500, u16::from(b'x'), 257]);
    let _ = crate::extractors::warnings::drain_global_warnings();
    assert_eq!(decode_lzw(&codes(&stream), true).unwrap(), b"BT (");
    let reports = lost_reports();
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert_eq!(reports[0].spec_section, Some("7.4.4"));
}

/// A stream read only under the switch it did not declare is reported.
#[test]
fn test_a_stream_read_with_the_other_switch_is_reported() {
    let data = switch_crossing_text();
    let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
    let _ = crate::extractors::warnings::drain_global_warnings();
    assert_eq!(decode_lzw(&late, true).unwrap(), data);
    let warnings = crate::extractors::warnings::drain_global_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.category == crate::extractors::warnings::WarningCategory::SpecViolation
                && w.message.contains("/EarlyChange 0")),
        "{warnings:?}"
    );

    // **The control.** Read under its own switch, nothing is reported.
    assert_eq!(decode_lzw(&late, false).unwrap(), data);
    assert!(crate::extractors::warnings::drain_global_warnings().is_empty());
}

#[test]
fn test_lzw_decoder_name() {
    let decoder = LzwDecoder;
    assert_eq!(decoder.name(), "LZWDecode");
}
