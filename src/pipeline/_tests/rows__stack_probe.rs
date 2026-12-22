use std::cell::Cell;
thread_local! {
    static SEEN: Cell<usize> = const { Cell::new(0) };
}
pub(super) fn add(n: usize) {
    SEEN.with(|c| c.set(c.get() + n));
}
pub(super) fn take() -> usize {
    SEEN.with(|c| c.replace(0))
}
