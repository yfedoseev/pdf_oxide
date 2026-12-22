use std::cell::Cell;
thread_local! {
    static TESTED: Cell<usize> = const { Cell::new(0) };
}
pub(super) fn tested() {
    TESTED.with(|c| c.set(c.get() + 1));
}
/// How many times this thread asked whether a text has a heading's shape.
pub(crate) fn take() -> usize {
    TESTED.with(|c| c.replace(0))
}
