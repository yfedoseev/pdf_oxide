//! Per-channel ink-routing stage.
//!
//! Subsumes the role of `separation_renderer.rs:714-822` (`tint_for_ink`):
//! given a fully-resolved colour and a target ink, decide whether the backend
//! paints into the plate (and at what tint) or skips it.
//!
//! Today this stage is dead code at the integration layer — the separation
//! renderer still uses its own `tint_for_ink`. The stage is here so that when
//! the separation backend migrates onto the pipeline (follow-up branch) the
//! per-plate decision can be taken by reading the [`ResolvedColor`]
//! produced by [`super::ColorResolver`] plus the [`OverprintPlan`] produced
//! by [`super::OverprintResolver`] without re-walking the source colour
//! space.

use crate::content::graphics_state::GraphicsState;

use super::resolved::{InkName, InkSelector, OverprintPlan, ResolvedColor};

pub(crate) struct InkRouter;

/// Per-plate decision returned by [`InkRouter::route`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum InkAction {
    /// Paint into the target plate with the given tint (0.0 = knock out the
    /// plate at the touched pixels; 1.0 = full ink coverage).
    Paint(f32),
    /// Leave the target plate completely untouched (overprint-skip).
    Skip,
}

impl InkRouter {
    pub(crate) const fn new() -> Self {
        Self
    }

    /// Decide what to do with `target_ink` for the given resolved colour.
    ///
    /// Implements the decision tree from ISO 32000-1:2008 §11.7.4 plus
    /// the `/All` and `/None` reserved-name handling from §8.6.6.3:
    ///
    /// - [`InkSelector::All`] (Separation `/All`): paint *every* plate at
    ///   the single tint value carried on [`OverprintPlan::all_tint`],
    ///   including spot plates the source doesn't name. The spec calls
    ///   out this is the one case where a single colorant operator
    ///   targets every output separation.
    /// - [`InkSelector::None`] (Separation `/None`): produce no visible
    ///   output; skip every plate.
    /// - [`InkSelector::Listed`] (every other case): if the colour's
    ///   participating channel set names `target_ink`, paint with the
    ///   channel value; if it doesn't and overprint is enabled, leave
    ///   the plate untouched; if it doesn't and overprint is disabled
    ///   (the spec default), paint 0.0 — "areas of unspecified
    ///   colorants are erased" (the per-plate knockout rule).
    /// - For OPM=1 sources, a zero-valued channel for `target_ink` means
    ///   "colorant not specified" — leave the plate untouched even when
    ///   the channel is in the participating set.
    /// - For DeviceN, a channel literally named `"None"` is dropped per
    ///   §8.6.6.4 and never matches.
    pub(crate) fn route(
        &self,
        _gs: &GraphicsState,
        target_ink: &InkName,
        color: &ResolvedColor,
        overprint: &OverprintPlan,
    ) -> InkAction {
        // /All and /None are reserved Separation colorant names per
        // §8.6.6.3 — the OverprintResolver marks them on the plan's
        // `selector` so the router can short-circuit before walking
        // the per-channel participating list.
        match overprint.selector {
            InkSelector::All => return InkAction::Paint(overprint.all_tint),
            InkSelector::None => return InkAction::Skip,
            InkSelector::Listed => {},
        }

        // Pull the participating channels from the appropriate variant.
        let participating = &overprint.participating;
        if participating.is_empty() {
            // RGB sources don't route to plates at all.
            return InkAction::Skip;
        }

        // Look for our target ink in the participating channels. Per
        // §8.6.6.4 a DeviceN channel named "None" is dropped — we don't
        // even consider it a match.
        if let Some(ch) = participating
            .iter()
            .find(|c| c.ink == *target_ink && c.ink.as_str() != "None")
        {
            // OPM=1 "Adobe nonzero overprint": a zero channel value on
            // DeviceCMYK means "colorant not specified" → skip.
            // §11.7.4.3 limits OPM=1 to DeviceCMYK sources; we identify
            // those by the colour variant. `IccCmyk` is a CMYK source
            // for OPM purposes — the embedded ICC profile only changes
            // the composite-RGB path; the per-plate model is identical.
            let is_cmyk =
                matches!(color, ResolvedColor::Cmyk { .. } | ResolvedColor::IccCmyk { .. });
            if overprint.enabled && overprint.mode == 1 && is_cmyk && ch.value == 0.0 {
                return InkAction::Skip;
            }
            return InkAction::Paint(ch.value);
        }

        // Target ink is outside the source's colorant set. Overprint=true
        // leaves the plate untouched; overprint=false knocks it out.
        if overprint.enabled {
            InkAction::Skip
        } else {
            InkAction::Paint(0.0)
        }
    }
}

#[cfg(test)]
#[path = "_tests/ink__tests.rs"]
mod tests;
