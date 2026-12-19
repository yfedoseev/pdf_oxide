//! The text prescan finds each `BT`'s `ET` in time proportional to the
//! stream.
//!
//! A content stream over 256 KB is prescanned for its text regions, and each
//! region runs from a `BT` to its `ET`. Each `ET` was searched for from its
//! `BT` to the end of the stream, so a stream of `BT`s with no `ET` scanned
//! the rest of the stream once per `BT`: quadratic. The `ET`s are now found in
//! one pass and each `BT` looks its one up.
//!
//! A ratio, not a duration (see `test_page_cost_does_not_grow_with_page_count`):
//! four times the stream is four times linear work and sixteen times
//! quadratic.

mod common;

use pdf_oxide::content::parse_and_execute_text_only;
use std::time::Duration;

/// One run of prescanning `bytes` of `BT`s.
fn cost(bytes: usize) -> Duration {
    let data = "BT ".repeat(bytes / 3).into_bytes();
    let start = common::cost::thread_cpu();
    let _ = parse_and_execute_text_only(&data, |_| Ok(()));
    common::cost::thread_cpu().saturating_sub(start)
}

#[test]
fn test_bt_without_et_costs_linear_time() {
    // Small and large runs alternate, so a busy stretch of the machine slows
    // both arms; each arm is the fastest of its runs.
    let (mut single, mut quadruple) = (Duration::MAX, Duration::MAX);
    for _ in 0..3 {
        single = single.min(cost(300_000));
        quadruple = quadruple.min(cost(1_200_000));
    }
    let ratio = quadruple.as_secs_f64() / single.as_secs_f64().max(1e-6);
    assert!(
        ratio < 8.0 || quadruple < Duration::from_millis(50),
        "300 KB took {single:?}, 1.2 MB took {quadruple:?}: ratio {ratio:.1}"
    );
}
