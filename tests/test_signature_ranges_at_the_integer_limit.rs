//! A signature `/ByteRange` whose values reach the top of the integer range
//! is refused, not overflowed.
//!
//! §12.8.1: `/ByteRange` is an array of offset and length pairs, and the
//! second pair must end at the end of the file. That end was found by adding
//! the pair unchecked, which overflowed for values near the top of the range
//! and panics wherever overflow is checked.
#![cfg(feature = "signatures")]

use pdf_oxide::signatures::ByteRangeCalculator;

#[test]
fn test_a_byte_range_end_past_the_integer_limit_is_refused() {
    let err = ByteRangeCalculator::validate_byte_range(&[0, 10, i64::MAX, 10], 100);
    assert!(err.is_err());
}
