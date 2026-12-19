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
    // Small and large runs alternate, so a busy stretch of the machine slows
    // both arms, and each arm is the fastest of its runs. Sixteen times the
    // input is sixteen times linear work and far more quadratic work (the
    // old lexer measured over 90), so a threshold of 48 leaves room for a
    // busy machine on both sides.
    let n = 50_000;
    let (mut single, mut large) = (Duration::MAX, Duration::MAX);
    for _ in 0..3 {
        single = single.min(cost(n));
        large = large.min(cost(16 * n));
    }
    let ratio = large.as_secs_f64() / single.as_secs_f64().max(1e-6);
    assert!(
        ratio < 48.0 || large < Duration::from_millis(50),
        "{n} tokens took {single:?}, {} took {large:?}: ratio {ratio:.1}",
        16 * n
    );
}
