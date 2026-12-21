//! Overprint-resolution stage.
//!
//! Reads `/OP`, `/op`, and `/OPM` from the graphics state (already parsed and
//! stamped by [`super::super::ext_gstate`]) and projects them into an
//! [`OverprintPlan`] the backend can consume. ISO 32000-1:2008 §11.7.4
//! defines the model.
//!
//! The composite renderer applies overprint after each paint
//! (`PageRenderer::apply_overprint_after_paint` and
//! `apply_overprint_after_paint_with_coverage`), and the separation renderer
//! applies it per plate. The plan gathers the graphics-state values both
//! read, so a backend resolves them with one call instead of branching
//! inline.

use smallvec::SmallVec;

use crate::content::graphics_state::GraphicsState;

use super::intent::PaintSide;
use super::resolved::{InkName, InkSelector, OverprintPlan, ParticipatingChannel, ResolvedColor};

pub(crate) struct OverprintResolver;

impl OverprintResolver {
    pub(crate) const fn new() -> Self {
        Self
    }

    /// Compute the [`OverprintPlan`] for an intent.
    ///
    /// `side` selects whether we read `/OP` (stroke) or `/op` (fill); `color`
    /// supplies the resolved channels, which become the plan's participating
    /// set.
    pub(crate) fn resolve(
        &self,
        gs: &GraphicsState,
        side: PaintSide,
        color: &ResolvedColor,
    ) -> OverprintPlan {
        let enabled = match side {
            PaintSide::Fill => gs.fill_overprint,
            PaintSide::Stroke => gs.stroke_overprint,
        };
        let mode = gs.overprint_mode;

        let participating: SmallVec<[ParticipatingChannel; 8]> = match color {
            ResolvedColor::Rgba { .. } => {
                // RGB sources don't route to ink plates per §11.7.4.
                // Backends that act on plates skip RGB intents entirely;
                // backends that act on composite RGB ignore the plan.
                SmallVec::new()
            },
            ResolvedColor::Cmyk { c, m, y, k, .. } | ResolvedColor::IccCmyk { c, m, y, k, .. } => {
                // `IccCmyk` carries the same four-channel decomposition
                // as `Cmyk` for the per-plate path; the only difference
                // is the side-payload `(r, g, b)` the composite path
                // reads. The plate router doesn't care about RGB.
                let mut v = SmallVec::new();
                v.push(ParticipatingChannel {
                    ink: InkName::new("Cyan"),
                    value: *c,
                });
                v.push(ParticipatingChannel {
                    ink: InkName::new("Magenta"),
                    value: *m,
                });
                v.push(ParticipatingChannel {
                    ink: InkName::new("Yellow"),
                    value: *y,
                });
                v.push(ParticipatingChannel {
                    ink: InkName::new("Black"),
                    value: *k,
                });
                v
            },
            ResolvedColor::PerChannel { channels, .. } => channels
                .iter()
                .map(|(ink, v)| ParticipatingChannel {
                    ink: ink.clone(),
                    value: *v,
                })
                .collect(),
        };

        OverprintPlan {
            enabled,
            mode,
            participating,
            // Default routing selector. The pipeline composer overrides
            // this when the source colour space is `/Separation /All`
            // or `/Separation /None` (ISO 32000-1 §8.6.6.3); that's the
            // only place the reserved colorant names are recognised so
            // the OverprintResolver stays stateless and source-agnostic.
            selector: InkSelector::Listed,
            all_tint: 0.0,
            spot_source: None,
            alt_cmyk_fallback: None,
        }
    }
}

#[cfg(test)]
#[path = "_tests/overprint__tests.rs"]
mod tests;
