//! Predictor-encoded data whose last row is short is decoded, not refused.
//!
//! ISO 32000-1:2008 §7.4.4.4 lays PNG-predicted data out as rows of
//! `Columns × Colors × BitsPerComponent` bits, each behind a tag byte, and
//! TIFF-predicted data as rows without the tag. A producer that writes one
//! byte too few leaves a partial final row; the decoder rejected the whole
//! stream for it (`Data length 103 is not a multiple of row size 8`).
//! Fifteen pdfium encryption test files have exactly that cross-reference
//! stream — twelve rows of eight and a row of seven — and lost their
//! `/Encrypt` entry with it, rendering blank on 0.3.78 and this branch
//! while pdfium and pdf.js decode the full rows, then the short one with
//! the bytes it has.
//!
//! The full rows decode exactly as before; the partial row is decoded with
//! its predictor over the bytes present and contributes only those bytes.

use pdf_oxide::decoders::{decode_predictor, DecodeParams};

fn params(predictor: i64, columns: usize) -> DecodeParams {
    DecodeParams {
        predictor,
        columns,
        colors: 1,
        bits_per_component: 8,
    }
}

/// Three rows of four bytes, PNG `Up` (tag 2) throughout: each row adds to
/// the one above.
fn png_up_rows() -> Vec<u8> {
    let mut d = Vec::new();
    d.extend_from_slice(&[2, 1, 2, 3, 4]); // row 0: 1 2 3 4
    d.extend_from_slice(&[2, 1, 1, 1, 1]); // row 1: 2 3 4 5
    d.extend_from_slice(&[2, 1, 1, 1, 1]); // row 2: 3 4 5 6
    d
}

#[test]
fn test_premise_complete_rows_decode() {
    let out = decode_predictor(&png_up_rows(), &params(12, 4)).expect("decodes");
    assert_eq!(out, vec![1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6]);
}

#[test]
fn test_a_short_final_png_row_yields_its_bytes() {
    // The last row loses its final byte: tag + three bytes instead of four.
    let mut d = png_up_rows();
    d.pop();
    let out = decode_predictor(&d, &params(12, 4)).expect("a short last row is not fatal");
    assert_eq!(out, vec![1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5], "three of the last row's bytes");
}

#[test]
fn test_a_lone_tag_byte_adds_nothing() {
    let mut d = png_up_rows();
    d.truncate(10 + 1); // two full rows and a tag with no sample behind it
    let out = decode_predictor(&d, &params(12, 4)).expect("decodes");
    assert_eq!(out, vec![1, 2, 3, 4, 2, 3, 4, 5]);
}

#[test]
fn test_a_short_final_tiff_row_yields_its_bytes() {
    // TIFF predictor 2, rows of three: 5 6 7 | 1 2 3 | 9 …
    let d = [5, 1, 1, 1, 1, 1, 9, 1];
    let out = decode_predictor(&d, &params(2, 3)).expect("decodes");
    assert_eq!(out, vec![5, 6, 7, 1, 2, 3, 9, 10]);
}
