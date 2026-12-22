use std::cell::Cell;
thread_local! {
    static ATTEMPTS: Cell<usize> = const { Cell::new(0) };
    static STRINGS: Cell<usize> = const { Cell::new(0) };
}
pub(crate) fn attempt() {
    ATTEMPTS.with(|c| c.set(c.get() + 1));
}
pub(crate) fn string_built() {
    STRINGS.with(|c| c.set(c.get() + 1));
}
/// (sub-parser attempts, number strings built) since the last call.
pub(crate) fn take() -> (usize, usize) {
    (ATTEMPTS.with(|c| c.replace(0)), STRINGS.with(|c| c.replace(0)))
}
