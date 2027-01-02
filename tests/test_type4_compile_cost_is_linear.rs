//! Compiling a Type 4 (PostScript calculator) function costs time in
//! proportion to its program.
//!
//! §7.10.5: a procedure `{ … }` is consumed by the `if` or `ifelse` after it.
//! The compiler attached each procedure by removing it from the middle of the
//! instruction list, which shifts everything after it, so a program of n
//! conditionals cost O(n²) to compile. It now builds the list in one pass.
//!
//! A ratio, not a duration (see `test_page_cost_does_not_grow_with_page_count`):
//! sixteen times the program is sixteen times linear work and 256 times
//! quadratic.

mod common;

use pdf_oxide::functions::Program;
use std::time::Duration;

fn cost(conditionals: usize, runs: usize) -> Duration {
    let program = format!("{{ {}}}", "{1} if ".repeat(conditionals)).into_bytes();
    (0..runs)
        .map(|_| {
            let start = common::cost::thread_cpu();
            Program::compile(&program).expect("compile");
            common::cost::thread_cpu().saturating_sub(start)
        })
        .min()
        .expect("at least one run")
}

#[test]
fn test_compiling_conditionals_costs_linear_time() {
    // The longer one stays below the most instructions a program may have.
    common::cost::assert_linear(16, || cost(1_800, 5), || cost(28_800, 3));
}
