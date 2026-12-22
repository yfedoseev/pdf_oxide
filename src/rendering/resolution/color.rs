//! Colour-resolution stage.
//!
//! The renderer's side of the one colour-space engine, [`crate::color::space`]:
//! a [`LogicalColor`] from the operator dispatcher is resolved there — device
//! families and their `/Default*` substitutes, CalGray, CalRGB, Lab, ICCBased
//! through its embedded profile, Indexed palettes, Separation and DeviceN tint
//! transforms — and the result is given the paint's alpha as a
//! [`ResolvedColor`]. Text and path colours are reported through the same
//! engine, so the colour reported for a span is the colour it is painted in.

use crate::color::space::{self, SpaceColor};
use crate::error::Result;
use crate::object::Object;

use super::context::ResolutionContext;
use super::intent::{DeviceColor, LogicalColor};
use super::resolved::ResolvedColor;

pub(crate) use crate::color::space::{cmyk_to_rgb_via_intent, eval_tint_transform};

/// Colour-resolution stage.
///
/// Stateless — the resolver is purely a function of `(LogicalColor,
/// ResolutionContext, gs.fill_alpha-or-stroke_alpha)`.
pub(crate) struct ColorResolver;

impl ColorResolver {
    pub(crate) const fn new() -> Self {
        Self
    }

    /// Resolve `color` into an RGBA value the composite backend can paint.
    ///
    /// `alpha` is the pre-computed straight alpha from the graphics state
    /// (i.e. `gs.fill_alpha` for fill intents, `gs.stroke_alpha` for stroke
    /// intents). Folding it in here keeps backends simple.
    pub(crate) fn resolve(
        &self,
        color: &LogicalColor,
        ctx: &ResolutionContext,
        alpha: f32,
    ) -> Result<ResolvedColor> {
        match color {
            LogicalColor::Device(dev) => {
                // ISO 32000-1:2008 §8.6.5.6: when the page declares a
                // /DefaultGray, /DefaultRGB, or /DefaultCMYK entry in its
                // /Resources /ColorSpace dict, bare device-family paint
                // (`g`/`rg`/`k` and their stroking siblings) is interpreted
                // in the override colour space instead. The override takes
                // precedence over the document /OutputIntents profile, which
                // is only the default when no override is declared.
                if let Some(resolved) = self.resolve_device_default_override(*dev, ctx, alpha) {
                    return Ok(resolved);
                }
                Ok(device_to_rgba(*dev, alpha))
            },
            LogicalColor::Spaced { space, components } => {
                self.resolve_spaced(space, components, ctx, alpha)
            },
        }
    }

    /// §8.6.5.6 dispatch for bare device-family paint: `Some` when the page
    /// declares a matching `/Default<Family>` colour space, resolved with the
    /// paint's components; `None` so the caller emits the device family.
    ///
    /// §8.6.5.6 requires the override entry to be a colour space: a Name or
    /// an Array. A malformed entry (string, integer, dictionary…) is
    /// structurally indistinguishable from the entry being absent, so the
    /// device family — CMYK through `/OutputIntents` when present — is used.
    fn resolve_device_default_override(
        &self,
        dev: DeviceColor,
        ctx: &ResolutionContext,
        alpha: f32,
    ) -> Option<ResolvedColor> {
        let (override_obj, components): (Option<&Object>, smallvec::SmallVec<[f32; 4]>) = match dev
        {
            DeviceColor::Gray(g) => (ctx.default_gray, smallvec::smallvec![g]),
            DeviceColor::Rgb(r, g, b) => (ctx.default_rgb, smallvec::smallvec![r, g, b]),
            DeviceColor::Cmyk(c, m, y, k) => (ctx.default_cmyk, smallvec::smallvec![c, m, y, k]),
        };
        let space = override_obj?;
        if space.as_name().is_none() && space.as_array().is_none() {
            return None;
        }
        Some(with_alpha(space::resolve_substitute(space, &components, ctx), alpha))
    }

    /// Resolve `components` in `space`, a colour space object.
    pub(crate) fn resolve_spaced(
        &self,
        space: &Object,
        components: &[f32],
        ctx: &ResolutionContext,
        alpha: f32,
    ) -> Result<ResolvedColor> {
        Ok(with_alpha(space::resolve_space(space, components, ctx), alpha))
    }
}

/// The engine's colour with the paint's alpha. A colour that paints nothing
/// (the `/None` colorant) is fully transparent: the composite splice carries
/// it through as a no-op, and the per-plate route skips every plate through
/// the overprint plan's `InkSelector::None`.
fn with_alpha(color: SpaceColor, a: f32) -> ResolvedColor {
    match color {
        SpaceColor::Rgb { r, g, b } => ResolvedColor::Rgba { r, g, b, a },
        SpaceColor::Cmyk { c, m, y, k } => ResolvedColor::Cmyk { c, m, y, k, a },
        SpaceColor::IccCmyk {
            r,
            g,
            b,
            c,
            m,
            y,
            k,
        } => ResolvedColor::IccCmyk {
            r,
            g,
            b,
            c,
            m,
            y,
            k,
            a,
        },
        SpaceColor::Discard => ResolvedColor::Rgba {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        },
    }
}

/// Convert a fully-evaluated device-family colour into a final
/// [`ResolvedColor`]. Cmyk passes through as `ResolvedColor::Cmyk` so
/// per-plate backends route by channel and the OPM=1 zero-component
/// rule (§11.7.4.3) can fire on DeviceCMYK direct sources. Composite
/// consumers project Cmyk → Rgba on demand (see page_renderer's
/// `run_pipeline_for_logical`).
fn device_to_rgba(dev: DeviceColor, alpha: f32) -> ResolvedColor {
    match dev {
        DeviceColor::Gray(g) => ResolvedColor::Rgba {
            r: g,
            g,
            b: g,
            a: alpha,
        },
        DeviceColor::Rgb(r, g, b) => ResolvedColor::Rgba { r, g, b, a: alpha },
        DeviceColor::Cmyk(c, m, y, k) => ResolvedColor::Cmyk {
            c: c.clamp(0.0, 1.0),
            m: m.clamp(0.0, 1.0),
            y: y.clamp(0.0, 1.0),
            k: k.clamp(0.0, 1.0),
            a: alpha,
        },
    }
}

#[cfg(test)]
#[path = "_tests/color__tests.rs"]
mod tests;
