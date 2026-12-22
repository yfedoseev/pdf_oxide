use std::cell::Cell;
thread_local! {
    static KEPT_PIECES: Cell<usize> = const { Cell::new(0) };
}
pub(super) fn kept() {
    KEPT_PIECES.with(|c| c.set(c.get() + 1));
}
pub(super) fn take() -> usize {
    KEPT_PIECES.with(|c| c.replace(0))
}
