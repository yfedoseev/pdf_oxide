//! The backend trait — the layer below the pipeline.
//!
//! Every concrete backend (composite RGBA, separation per-plate, future
//! preflight measure-only) implements [`PaintBackend`]. The pipeline produces
//! [`ResolvedPaintCmd`]s; the backend translates them into draw calls against
//! its surface.
//!
//! `Surface` is an associated type because the surface representation is
//! deeply backend-specific (`&mut tiny_skia::Pixmap` for composite, `&mut
//! [tiny_skia::Pixmap]` for separation, `&mut PaintLedger` for preflight).
//! Generic over `Self::Surface` lets each backend pick the natural shape
//! without runtime indirection.

use crate::error::Result;

use super::resolved::ResolvedPaintCmd;

/// A pluggable paint backend.
///
/// The pipeline calls [`PaintBackend::begin_page`] once before any paint
/// operation, calls [`PaintBackend::paint`] once per intent the operator
/// dispatcher produces, and calls [`PaintBackend::end_page`] once at the end.
///
/// `Surface` is the backend-specific surface type. The pipeline owns nothing
/// about it; the operator walker hands the backend its surface as a mutable
/// borrow on each call. This keeps the pipeline free of backend-specific
/// allocation concerns.
pub(crate) trait PaintBackend {
    /// Backend-specific draw target. Composite uses `&mut tiny_skia::Pixmap`;
    /// separation uses `&mut [tiny_skia::Pixmap]`.
    type Surface<'s>
    where
        Self: 's;

    /// Called once at the start of a page. Backends use this to fill a
    /// background, allocate per-plate buffers, or compile shared state.
    ///
    /// Default implementation is a no-op so dummy backends (test surfaces,
    /// preflight collectors that don't paint) can skip it.
    fn begin_page(&mut self, _page_width_px: u32, _page_height_px: u32) -> Result<()> {
        Ok(())
    }

    /// Paint a single resolved command into the surface.
    fn paint(&mut self, cmd: &ResolvedPaintCmd, surface: Self::Surface<'_>) -> Result<()>;

    /// Called once at the end of a page. Backends use this to finalise
    /// per-page state (encoding, ink-coverage summaries).
    ///
    /// Default implementation is a no-op.
    fn end_page(&mut self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "_tests/backend__tests.rs"]
mod tests;
