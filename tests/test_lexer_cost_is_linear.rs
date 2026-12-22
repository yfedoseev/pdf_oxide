//! Tokenizing costs time in proportion to the input.
//!
//! Skipping the whitespace between tokens ended by comparing the unconsumed
//! input with itself byte for byte, so every token cost time in proportion to
//! the rest of the input and a stream of n tokens cost O(n²).
//!
//! As in `test_page_cost_does_not_grow_with_page_count`, the test measures a
//! ratio, not a duration: sixteen times the input is sixteen times the
//! linear work and far more of the quadratic, so a threshold between them
//! separates them on any machine.

mod common;

use pdf_oxide::lexer::tokens;
use std::time::Duration;

/// One run of tokenizing `n` one-digit numbers.
fn cost(n: usize) -> Duration {
    let input = "1 ".repeat(n).into_bytes();
    let start = common::cost::thread_cpu();
    let (_, toks) = tokens(&input).expect("tokens");
    assert_eq!(toks.len(), n);
    common::cost::thread_cpu().saturating_sub(start)
}

#[test]
fn test_tokenizing_sixteen_times_the_input_costs_about_sixteen_times_the_time() {
    let n = 50_000;
    common::cost::assert_linear(16, || cost(n), || cost(16 * n));
}
