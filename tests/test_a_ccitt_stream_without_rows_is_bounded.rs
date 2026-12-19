//! A CCITT stream without `/Rows` cannot decode to an unbounded buffer.
//!
//! `/Rows` is optional (ISO 32000-1:2008 Table 11), and the 128 MiB bound on a
//! CCITT decode (`MAX_CCITT_PACKED_BYTES`) was applied only when it was given:
//! the size was checked before decoding, from `/Columns` × `/Rows`. Without
//! it, rows were appended as they decoded, each growth checked on its own and
//! no total checked at all. A Group 4 row that repeats the row above it costs
//! one bit of input (a single vertical-mode `V0` code), so at 65,535 columns
//! every input byte became 64 KiB of output: 16 KiB of stream, about a
//! gigabyte of image. The fixture is 4 KiB, 268 MB decoded, twice the
//! bound.
//!
//! The total is now held to the same 128 MiB as rows are appended.

use pdf_oxide::decoders::CcittParams;
use pdf_oxide::extractors::ccitt_bilevel::decompress_ccitt;

fn g4(columns: u32) -> CcittParams {
    CcittParams {
        k: -1,
        columns,
        rows: None,
        ..CcittParams::default()
    }
}

#[test]
fn test_rows_decoded_past_the_limit_are_refused() {
    // Every bit a V0 code: 32,768 all-white rows of 8,192 bytes, 268 MB.
    let stream = vec![0xFFu8; 4 * 1024];
    let result = decompress_ccitt(&stream, &g4(65_535));
    match result {
        Ok(out) => assert!(
            out.len() <= 128 * 1024 * 1024,
            "decoded {} bytes from a 4 KiB stream with no /Rows",
            out.len()
        ),
        Err(e) => assert!(e.to_string().contains("CCITT"), "{e}"),
    }
}

/// **The control.** A small stream without `/Rows` still decodes whole.
#[test]
fn test_a_small_stream_without_rows_decodes() {
    let stream = vec![0xFFu8; 8];
    let out = decompress_ccitt(&stream, &g4(64)).expect("64 all-white rows decode");
    assert_eq!(out.len(), 64 * 8, "64 rows of 8 bytes");
}
