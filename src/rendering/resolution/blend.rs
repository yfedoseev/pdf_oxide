//! Blend-mode resolution stage.
//!
//! Classifies the PDF blend-mode name (already on [`GraphicsState::blend_mode`]
//! by the time the operator dispatcher runs) into either a tiny-skia native
//! blend mode (the fast path) or a "simulated" marker that asks the backend
//! to run the compositing op manually.
//!
//! Mirrors the existing `pdf_blend_mode_to_skia` helper in
//! [`super::super::pdf_blend_mode_to_skia`], but produces a richer enum so
//! backends never have to repeat the classification.

use crate::content::graphics_state::GraphicsState;

use super::resolved::BlendPlan;

pub(crate) struct BlendResolver;

impl BlendResolver {
    pub(crate) const fn new() -> Self {
        Self
    }

    /// Resolve the current blend mode into a backend-ready plan.
    pub(crate) fn resolve(&self, gs: &GraphicsState) -> BlendPlan {
        match gs.blend_mode.as_str() {
            "Normal" => BlendPlan::Native(tiny_skia::BlendMode::SourceOver),
            "Multiply" => BlendPlan::Native(tiny_skia::BlendMode::Multiply),
            "Screen" => BlendPlan::Native(tiny_skia::BlendMode::Screen),
            "Overlay" => BlendPlan::Native(tiny_skia::BlendMode::Overlay),
            "Darken" => BlendPlan::Native(tiny_skia::BlendMode::Darken),
            "Lighten" => BlendPlan::Native(tiny_skia::BlendMode::Lighten),
            "ColorDodge" => BlendPlan::Native(tiny_skia::BlendMode::ColorDodge),
            "ColorBurn" => BlendPlan::Native(tiny_skia::BlendMode::ColorBurn),
            "HardLight" => BlendPlan::Native(tiny_skia::BlendMode::HardLight),
            "SoftLight" => BlendPlan::Native(tiny_skia::BlendMode::SoftLight),
            "Difference" => BlendPlan::Native(tiny_skia::BlendMode::Difference),
            "Exclusion" => BlendPlan::Native(tiny_skia::BlendMode::Exclusion),
            // Table 136: `Compatible` is the same as Normal.
            "Compatible" => BlendPlan::Native(tiny_skia::BlendMode::SourceOver),
            // §11.3.5.3: the non-separable modes, which tiny-skia does not
            // implement. The renderer composites them itself
            // (`blend_nonsep`); the plan says so rather than claiming
            // SourceOver.
            "Hue" => BlendPlan::Simulated("Hue"),
            "Saturation" => BlendPlan::Simulated("Saturation"),
            "Color" => BlendPlan::Simulated("Color"),
            "Luminosity" => BlendPlan::Simulated("Luminosity"),
            _ => BlendPlan::Native(tiny_skia::BlendMode::SourceOver),
        }
    }
}

#[cfg(test)]
#[path = "_tests/blend__tests.rs"]
mod tests;
