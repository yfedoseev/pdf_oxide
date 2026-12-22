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
//! eight times the stream is eight times linear work and 64 times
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
    // Both streams are long enough to be prescanned.
    common::cost::assert_linear(8, || cost(270_000), || cost(2_160_000));
}
