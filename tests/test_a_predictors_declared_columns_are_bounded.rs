//! A predictor's declared `/Columns` cannot size an unbounded row.
//!
//! `/DecodeParms /Columns` is an integer in the file (ISO 32000-1:2008 Table
//! 8). The predictor multiplied it by `/Colors` and `/BitsPerComponent` with no
//! overflow check, and padded a row shorter than that product out to it: a
//! stream of a few bytes under `/Columns 10^15` asked for a petabyte, and the
//! allocation aborted the process — at document open, when the stream was a
//! cross-reference stream. Near `usize::MAX` the product also overflowed.
//!
//! A row is now sized with checked arithmetic, and one wider than the crate's
//! sample budget is refused before anything is allocated.

use pdf_oxide::decoders::{decode_predictor, DecodeParams};

fn params(predictor: i64, columns: usize) -> DecodeParams {
    DecodeParams {
        predictor,
        columns,
        colors: 1,
        bits_per_component: 8,
    }
}

#[test]
fn test_a_png_row_wider_than_the_budget_is_refused() {
    // One row tag and three samples, under a declared width of 10^15.
    let data = [2u8, 1, 2, 3];
    assert!(decode_predictor(&data, &params(12, 1_000_000_000_000_000)).is_err());
}

#[test]
fn test_a_tiff_row_wider_than_the_budget_is_refused() {
    let data = [1u8, 2, 3];
    assert!(decode_predictor(&data, &params(2, 1_000_000_000_000_000)).is_err());
}

#[test]
fn test_a_row_size_that_overflows_is_refused() {
    let data = [2u8, 1, 2, 3];
    let mut p = params(12, usize::MAX / 2);
    p.colors = 4;
    assert!(decode_predictor(&data, &p).is_err());
}

/// **The control.** An ordinary row decodes as before: PNG Up on a
/// three-column image.
#[test]
fn test_an_ordinary_row_decodes() {
    let data = [0u8, 10, 20, 30, 2, 1, 1, 1];
    assert_eq!(decode_predictor(&data, &params(12, 3)).unwrap(), vec![10, 20, 30, 11, 21, 31]);
}
