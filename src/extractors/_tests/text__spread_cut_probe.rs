use std::cell::Cell;
thread_local! {
    static PASSES: Cell<usize> = const { Cell::new(0) };
}
pub(super) fn ran() {
    PASSES.with(|c| c.set(c.get() + 1));
}
pub(super) fn take() -> usize {
    PASSES.with(|c| c.replace(0))
}
thread_local! {
    static STEPS: Cell<u64> = const { Cell::new(0) };
}
thread_local! {
    static INDEXED: Cell<usize> = const { Cell::new(0) };
}
/// The pass filed the page's glyph centres.
pub(super) fn indexed() {
    INDEXED.with(|c| c.set(c.get() + 1));
}
pub(super) fn take_indexed() -> usize {
    INDEXED.with(|c| c.replace(0))
}
thread_local! {
    static FILED: Cell<u64> = const { Cell::new(0) };
}
/// Glyph centres the pass filed.
pub(super) fn filed(n: u64) {
    FILED.with(|c| c.set(c.get() + n));
}
pub(super) fn take_filed() -> u64 {
    FILED.with(|c| c.replace(0))
}
/// Steps of the pass: a row, a centre or a run looked at.
pub(super) fn steps(n: u64) {
    STEPS.with(|c| c.set(c.get() + n));
}
pub(super) fn take_steps() -> u64 {
    STEPS.with(|c| c.replace(0))
}
