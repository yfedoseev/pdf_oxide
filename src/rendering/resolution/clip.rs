//! Clip-resolution stage.
//!
//! The active clip stack is owned by the operator walker; the resolver simply
//! projects "the most recent composed mask, if any" into a [`ClipPlan`]. The
//! walker is responsible for *composing* the stack (intersecting nested
//! masks) — that's a stateful operation tied to the operator dispatch order,
//! not to the resolution of a single intent. The resolver's only job is to
//! take a borrow of the composed result and hand it to the backend wrapped in
//! `Arc` so the same mask can serve both sides of a fill-then-stroke pair.

use std::sync::Arc;

use super::resolved::ClipPlan;

pub(crate) struct ClipResolver;

impl ClipResolver {
    pub(crate) const fn new() -> Self {
        Self
    }

    /// Wrap a composed clip mask reference into a [`ClipPlan`].
    ///
    /// Passing `None` means "no clip in effect"; passing `Some(mask)` produces
    /// a `Mask` plan that wraps the input in `Arc`. The wrap is intentional —
    /// the operator walker may want to call `resolve_with_mask` twice for a
    /// `B`/`b` fill-then-stroke pair, and the `Arc::clone` between calls is
    /// cheaper than a full `Mask` clone.
    pub(crate) fn resolve_with_mask(&self, mask: Option<Arc<tiny_skia::Mask>>) -> ClipPlan {
        match mask {
            None => ClipPlan::None,
            Some(m) => ClipPlan::Mask(m),
        }
    }
}

#[cfg(test)]
#[path = "_tests/clip__tests.rs"]
mod tests;
