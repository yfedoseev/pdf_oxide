use std::cell::{Cell, RefCell};
thread_local! {
    static VISITED: Cell<usize> = const { Cell::new(0) };
    static SNAPPED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static PAUSED: Cell<bool> = const { Cell::new(false) };
}
/// Run `f` without counting its work.
pub(super) fn paused<R>(f: impl FnOnce() -> R) -> R {
    let was = PAUSED.with(|p| p.replace(true));
    let out = f();
    PAUSED.with(|p| p.set(was));
    out
}
fn counting() -> bool {
    !PAUSED.with(Cell::get)
}
pub(super) fn add(n: usize) {
    if counting() {
        VISITED.with(|c| c.set(c.get() + n));
    }
}
pub(super) fn take() -> usize {
    VISITED.with(|c| c.replace(0))
}
thread_local! {
    static RUN_WALKS: Cell<usize> = const { Cell::new(0) };
}
/// A run was compared with every run of the set being snapped.
pub(super) fn walked_runs() {
    if counting() {
        RUN_WALKS.with(|c| c.set(c.get() + 1));
    }
}
pub(crate) fn take_run_walks() -> usize {
    RUN_WALKS.with(|c| c.replace(0))
}
thread_local! {
    static MEMBER_WALKS: Cell<usize> = const { Cell::new(0) };
}
/// A run was compared with each member of a row in turn.
pub(super) fn walked_members() {
    if counting() {
        MEMBER_WALKS.with(|c| c.set(c.get() + 1));
    }
}
pub(crate) fn take_member_walks() -> usize {
    MEMBER_WALKS.with(|c| c.replace(0))
}
/// A set of `n` runs was snapped to rows.
pub(super) fn snapped(n: usize) {
    if counting() {
        SNAPPED.with(|s| s.borrow_mut().push(n));
    }
}
/// The sizes of the sets snapped since the last call, in order.
pub(crate) fn take_snapped() -> Vec<usize> {
    SNAPPED.with(|s| std::mem::take(&mut *s.borrow_mut()))
}
