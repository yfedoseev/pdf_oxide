use std::cell::Cell;
thread_local! {
    static REPLAYS: Cell<usize> = const { Cell::new(0) };
}
pub(crate) fn add() {
    REPLAYS.with(|c| c.set(c.get() + 1));
}
pub(crate) fn take() -> usize {
    REPLAYS.with(|c| c.replace(0))
}
