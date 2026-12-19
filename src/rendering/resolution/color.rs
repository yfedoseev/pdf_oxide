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
mod tests {
    /// A Lab `/Range` whose ends are reversed or not finite is unusable: the
    /// pair takes its default, and clamping a component to it cannot panic.
    #[test]
    fn test_a_reversed_or_non_finite_lab_range_falls_back_to_the_default() {
        let lab = |range: &str| {
            let mut dict = std::collections::HashMap::new();
            dict.insert(
                "Range".to_string(),
                Object::Array(
                    range
                        .split_whitespace()
                        .map(|t| Object::Real(t.parse::<f64>().unwrap()))
                        .collect(),
                ),
            );
            Object::Dictionary(dict)
        };
        assert_eq!(lab_ab_range(&lab("-50 60 -70 80")), (-50.0, 60.0, -70.0, 80.0));
        assert_eq!(lab_ab_range(&lab("10 -10 -70 80")), (-100.0, 100.0, -70.0, 80.0));
        assert_eq!(lab_ab_range(&lab("-50 60 NaN 80")), (-50.0, 60.0, -100.0, 100.0));
        assert_eq!(lab_ab_range(&lab("-inf 60 -70 inf")), (-100.0, 100.0, -100.0, 100.0));
        let arr = [Object::Name("Lab".into()), lab("10 -10 5 -5")];
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let space = Object::Array(arr.to_vec());
        let _ = ColorResolver::new().resolve_spaced(
            &space,
            &[50.0, 0.0, 0.0],
            &ctx(&doc, &spaces),
            1.0,
        );
    }

    use super::*;
    use crate::color::space::{device_default, iccbased_ranges};
    use crate::rendering::resolution::test_support::fixture_doc;

    fn cmyk_to_rgb(c: f32, m: f32, y: f32, k: f32) -> (f32, f32, f32) {
        crate::color::cmyk_to_rgb(c, m, y, k)
    }

    fn three_as_rgb(components: &[f32], alpha: f32) -> ResolvedColor {
        with_alpha(space::three_as_rgb(components), alpha)
    }

    fn four_as_cmyk_native(components: &[f32], alpha: f32) -> ResolvedColor {
        with_alpha(space::four_as_cmyk_native(components), alpha)
    }

    fn lab_ab_range(dict_obj: &Object) -> (f32, f32, f32, f32) {
        let [amin, amax, bmin, bmax] = crate::color::lab_range(dict_obj.as_dict());
        (amin, amax, bmin, bmax)
    }
    use std::collections::HashMap;

    /// `function` at `inputs` through the shared evaluator a fill uses.
    fn shared_eval(function: &Object, inputs: &[f32]) -> Option<Vec<f32>> {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        eval_tint_transform(function, inputs, &ctx(&doc, &spaces))
    }

    fn ctx<'a>(
        doc: &'a crate::document::PdfDocument,
        spaces: &'a HashMap<String, Object>,
    ) -> ResolutionContext<'a> {
        ResolutionContext::new(doc, spaces)
    }

    /// Assert resolved colour matches expected RGBA. Accepts either
    /// `ResolvedColor::Rgba` directly or `ResolvedColor::Cmyk`
    /// projected via the same process-ink `cmyk_to_rgb` the composite
    /// render path uses (the resolver now emits Cmyk for Separation /
    /// DeviceN sources with a CMYK alternate so per-plate backends see
    /// the channel decomposition; composite consumers project on
    /// demand). Projecting through the engine's own converter keeps the
    /// expected RGB in this helper consistent with what the renderer
    /// actually paints for the same CMYK plates.
    fn assert_rgba(c: ResolvedColor, r: f32, g: f32, b: f32, a: f32) {
        let (rr, gg, bb, aa) = match c {
            ResolvedColor::Rgba { r, g, b, a } => (r, g, b, a),
            ResolvedColor::Cmyk { c, m, y, k, a } => {
                let (rr, gg, bb) = cmyk_to_rgb(c, m, y, k);
                (rr, gg, bb, a)
            },
            other => panic!("expected Rgba or Cmyk; got {other:?}"),
        };
        assert!((rr - r).abs() < 1e-3, "r: got {rr}, want {r}");
        assert!((gg - g).abs() < 1e-3, "g: got {gg}, want {g}");
        assert!((bb - b).abs() < 1e-3, "b: got {bb}, want {b}");
        assert!((aa - a).abs() < 1e-3, "a: got {aa}, want {a}");
    }

    #[test]
    fn resolves_device_gray_logical_color() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Device(DeviceColor::Gray(0.42));
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 0.9).unwrap();
        assert_rgba(c, 0.42, 0.42, 0.42, 0.9);
    }

    #[test]
    fn resolves_device_rgb_logical_color() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Device(DeviceColor::Rgb(1.0, 0.5, 0.25));
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        assert_rgba(c, 1.0, 0.5, 0.25, 1.0);
    }

    #[test]
    fn resolves_device_cmyk_via_process_inks() {
        // DeviceCMYK composites through the process-ink converter
        // (`crate::color::cmyk_to_rgb`, tetralinear over the 16 measured
        // ink corners), NOT the §10.3.5 additive clamp. 100% cyan lands
        // on the measured corner `#00ADEF` = (0.0, 0.6784, 0.9373), not
        // (0, 1, 1). The resolver emits `Cmyk` (for per-plate routing);
        // the composite projection is `cmyk_to_rgb_via_intent`, whose
        // no-OutputIntent fallback is the process-ink path.
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Device(DeviceColor::Cmyk(1.0, 0.0, 0.0, 0.0));
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        let (cc, m, y, k, a) = match c {
            ResolvedColor::Cmyk { c, m, y, k, a } => (c, m, y, k, a),
            other => panic!("expected Cmyk; got {other:?}"),
        };
        let (r, g, b) = super::cmyk_to_rgb_via_intent(cc, m, y, k, &ctx(&doc, &spaces));
        assert!((r - 0.0).abs() < 1e-3, "r: got {r}, want 0.0");
        assert!((g - 0.6784).abs() < 1e-3, "g: got {g}, want 0.6784");
        assert!((b - 0.9373).abs() < 1e-3, "b: got {b}, want 0.9373");
        assert!((a - 1.0).abs() < 1e-3, "a: got {a}, want 1.0");
    }

    #[test]
    fn resolves_spaced_device_alias_as_rgb() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let space = Object::Name("DeviceRGB".to_string());
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![0.2, 0.4, 0.6],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        assert_rgba(c, 0.2, 0.4, 0.6, 1.0);
    }

    /// §8.6.5.2: CalGray A = 0.5 is luminance 0.5^Gamma. With a D65 white
    /// point that is 0.218 at Gamma 2.2 (sRGB ≈ 0.504) and 0.5 at Gamma 1
    /// (sRGB ≈ 0.735); read as DeviceGray both would be 0.5.
    #[test]
    fn calgray_applies_its_gamma() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let space = |gamma: f64| {
            let mut d = HashMap::new();
            d.insert(
                "WhitePoint".to_string(),
                Object::Array(vec![Object::Real(0.9505), Object::Real(1.0), Object::Real(1.089)]),
            );
            d.insert("Gamma".to_string(), Object::Real(gamma));
            Object::Array(vec![Object::Name("CalGray".into()), Object::Dictionary(d)])
        };
        for (gamma, want) in [(2.2, 0.504), (1.0, 0.735)] {
            let space = space(gamma);
            let lc = LogicalColor::Spaced {
                space: &space,
                components: smallvec::smallvec![0.5],
            };
            let (r, g, b) = match resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap() {
                ResolvedColor::Rgba { r, g, b, .. } => (r, g, b),
                other => panic!("expected Rgba, got {other:?}"),
            };
            for v in [r, g, b] {
                assert!((v - want).abs() < 0.01, "Gamma {gamma}: got {v}, want {want}");
            }
        }
    }

    /// §8.6.5.1: CalCMYK resolves as DeviceCMYK, not as a grey level.
    #[test]
    fn calcmyk_resolves_as_device_cmyk() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let resolve = |space: &Object| {
            let lc = LogicalColor::Spaced {
                space,
                components: smallvec::smallvec![0.0, 1.0, 0.0, 0.0],
            };
            format!("{:?}", resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap())
        };
        let cal = Object::Array(vec![
            Object::Name("CalCMYK".into()),
            Object::Dictionary(HashMap::new()),
        ]);
        let device = Object::Array(vec![Object::Name("DeviceCMYK".into())]);
        assert_eq!(resolve(&cal), resolve(&device));
    }

    #[test]
    fn separation_with_type2_cmyk_alternate_uses_function() {
        // /Separation /SpotInk /DeviceCMYK
        //   << /FunctionType 2 /N 1 /C0 [0 0 0 0] /C1 [0 1 0 0] /Domain [0 1] /Range [0 1 0 1 0 1 0 1] >>
        // tint=1 must produce CMYK(0,1,0,0), the process-ink magenta
        // corner #EC008C = (0.9255, 0, 0.5490).
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(2));
        func_dict.insert("N".into(), Object::Integer(1));
        func_dict.insert(
            "C0".into(),
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(0.0),
            ]),
        );
        func_dict.insert(
            "C1".into(),
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(1.0),
                Object::Real(0.0),
                Object::Real(0.0),
            ]),
        );
        let func_obj = Object::Dictionary(func_dict);

        let arr = vec![
            Object::Name("Separation".into()),
            Object::Name("SpotInk".into()),
            Object::Name("DeviceCMYK".into()),
            func_obj,
        ];
        let space = Object::Array(arr);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![1.0],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        // CMYK(0,1,0,0) -> process-ink magenta corner (0.9255, 0, 0.5490)
        assert_rgba(c, 0.9255, 0.0, 0.5490, 1.0);
    }

    /// A Separation colour's type 4 tint transform is compiled once per page,
    /// not once per paint. The shading path prepares its function
    /// once per object; `resolve_color` decoded and recompiled the program on
    /// every paint, one compile per `scn` on a page of spot-colour text.
    /// With the renderer's per-page cache in the context, sixteen paints of
    /// the same space compile the program once.
    #[test]
    fn separation_type4_tint_transform_compiles_once_per_page() {
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(4));
        func_dict
            .insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        let func_obj = Object::Stream {
            dict: func_dict,
            data: b"{ 0.0 exch 0.0 0.0 }".to_vec().into(),
        };
        let space = Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("MagentaSpot".into()),
            Object::Name("DeviceCMYK".into()),
            func_obj,
        ]);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let cache = crate::rendering::resolution::TintProgramCache::new();
        let context = ctx(&doc, &spaces).with_tint_program_cache(Some(&cache));
        let resolver = ColorResolver::new();
        let before = crate::functions::compile_count();
        for k in 0..16 {
            let lc = LogicalColor::Spaced {
                space: &space,
                components: smallvec::smallvec![k as f32 / 16.0],
            };
            resolver.resolve(&lc, &context, 1.0).unwrap();
        }
        assert_eq!(
            crate::functions::compile_count() - before,
            1,
            "sixteen paints of one Separation compile its tint transform once"
        );
    }

    #[test]
    fn separation_with_type4_calculator_evaluates_program() {
        // /Separation /MagentaSpot /DeviceCMYK
        //   stream containing: { 0.0 exch dup 0.0 exch 0.0 }  ; tint → CMYK(0, tint, 0, 0)
        // tint=1.0 should yield CMYK(0,1,0,0) → RGB(1,0,1).
        //
        // This is the canonical test for this case: the existing inline
        // path at page_renderer.rs:690 returns `1.0 - tint` = 0.0 (solid black)
        // because it only recognises FunctionType==2. Through the resolver,
        // the Type-4 program runs to completion and the colour comes out
        // correct.
        //
        // PostScript stack convention: inputs are pushed in order, output is
        // read top-down from the final stack. With one input (tint) the
        // program needs to leave four values on the stack representing
        // C, M, Y, K. We use: `0.0 exch 0.0 0.0` — tint is on top after
        // exch, but we want the order C M Y K = 0 tint 0 0. The simplest
        // form: pop the tint into M position by emitting `0.0 3 1 roll
        // 0.0 0.0` doesn't actually work cleanly; instead use:
        //   `{ 0.0 exch 0.0 0.0 }` — wait this pushes 0, then swaps with
        //   tint giving stack [tint, 0], then pushes 0 0 giving
        //   [tint, 0, 0, 0]. That's C=tint not M=tint.
        //
        // To get [C, M, Y, K] = [0, tint, 0, 0] in PLRM stack order
        // (output order top-down so K is top), we need stack contents
        // bottom-to-top: [0, tint, 0, 0]. With tint on the stack from the
        // caller, we want: push 0 below tint (using exch), then push 0 0.
        // That's `0 exch 0 0` — yields stack bottom-to-top [0, tint, 0, 0],
        // i.e. C=0, M=tint, Y=0, K=0. (`evaluate_type4` returns the stack
        // from bottom to top as a Vec, so out[0]=C, out[1]=M, out[2]=Y,
        // out[3]=K.)
        let program = b"{ 0.0 exch 0.0 0.0 }";

        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(4));
        func_dict
            .insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        func_dict.insert(
            "Range".into(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
            ]),
        );

        let func_obj = Object::Stream {
            dict: func_dict,
            data: program.to_vec().into(),
        };

        let arr = vec![
            Object::Name("Separation".into()),
            Object::Name("MagentaSpot".into()),
            Object::Name("DeviceCMYK".into()),
            func_obj,
        ];
        let space = Object::Array(arr);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![1.0],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        assert_rgba(c, 0.9255, 0.0, 0.5490, 1.0);
    }

    #[test]
    fn separation_full_tint_with_type4_no_longer_renders_solid_black() {
        // Regression guard for the structural class of bug demonstrated by
        // A Separation with a Type-4 tint transform and a fully
        // opaque tint must not fall back to the `1.0 - tint = 0` grayscale
        // path. The previous test confirmed the resolved RGB is non-black;
        // this test asserts directly that none of the channels are zero
        // luminance, regardless of the specific colour produced.
        //
        // Program: `{ 0.0 exch 0.0 0.0 }` again — yields CMYK(0, tint, 0, 0),
        // RGB(1-0, 1-tint, 1-0) = (1, 1-tint, 1). At tint=1, that's (1, 0, 1).
        let program = b"{ 0.0 exch 0.0 0.0 }";
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(4));
        let func_obj = Object::Stream {
            dict: func_dict,
            data: program.to_vec().into(),
        };
        let arr = vec![
            Object::Name("Separation".into()),
            Object::Name("MagentaSpot".into()),
            Object::Name("DeviceCMYK".into()),
            func_obj,
        ];
        let space = Object::Array(arr);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![1.0],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        // Separation with a DeviceCMYK alternate now emits Cmyk so the
        // per-plate router can route channels by name. Project the
        // result to RGBA for the regression-guard comparison.
        let (r, g, b) = match c {
            ResolvedColor::Rgba { r, g, b, .. } => (r, g, b),
            ResolvedColor::Cmyk { c, m, y, k, .. } => {
                let rr = (1.0 - (c + k).min(1.0)).clamp(0.0, 1.0);
                let gg = (1.0 - (m + k).min(1.0)).clamp(0.0, 1.0);
                let bb = (1.0 - (y + k).min(1.0)).clamp(0.0, 1.0);
                (rr, gg, bb)
            },
            other => panic!("expected Rgba or Cmyk; got {other:?}"),
        };
        // The old inline path would have produced gray = 1.0 - 1.0 = 0.0
        // for all channels. The pipeline must never produce that for a
        // Type-4 spot.
        assert!(
            !(r < 0.01 && g < 0.01 && b < 0.01),
            "full-tint Type-4 spot must not render solid black; got ({r}, {g}, {b})"
        );
    }

    #[test]
    fn type0_sampled_function_single_dimension_matches_prior_linear_interpolation() {
        // Pins the pre-existing single-input behaviour exactly: 3 samples
        // over Domain [0 1], input 0.25 sits 50% of the way between sample
        // 0 (0/255) and sample 1 (128/255).
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(0));
        func_dict
            .insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        func_dict
            .insert("Range".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        func_dict.insert("Size".into(), Object::Array(vec![Object::Integer(3)]));
        func_dict.insert("BitsPerSample".into(), Object::Integer(8));
        let func_obj = Object::Stream {
            dict: func_dict,
            data: vec![0u8, 128, 255].into(),
        };
        let out = shared_eval(&func_obj, &[0.25]).expect("in supported envelope");
        assert_eq!(out.len(), 1);
        let expected = 0.5 * (128.0 / 255.0);
        assert!((out[0] - expected).abs() < 1e-4, "got {}, want {}", out[0], expected);
    }

    #[test]
    fn type0_sampled_function_two_dimensional_input_uses_all_components() {
        // A genuinely 2-D sampled function (Size [2 2]): the sample only
        // takes a non-zero value at the (1,1) grid corner. Feeding inputs
        // [0.25, 0.75] must land at 0.25*0.75 = 0.1875 — the bilinear
        // weight of that corner — which is impossible to produce from
        // `components[0]` alone (a single-input reading would ignore the
        // second component entirely and could never reach a component-1
        // dependent value).
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(0));
        func_dict.insert(
            "Domain".into(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
            ]),
        );
        func_dict
            .insert("Range".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        func_dict
            .insert("Size".into(), Object::Array(vec![Object::Integer(2), Object::Integer(2)]));
        func_dict.insert("BitsPerSample".into(), Object::Integer(8));
        // Sample order per SS 7.10.2 (dim 0 fastest): (0,0) (1,0) (0,1) (1,1).
        let func_obj = Object::Stream {
            dict: func_dict,
            data: vec![0u8, 0, 0, 255].into(),
        };
        let out = shared_eval(&func_obj, &[0.25, 0.75]).expect("in supported envelope");
        assert_eq!(out.len(), 1);
        assert!((out[0] - 0.1875).abs() < 1e-4, "got {}, want 0.1875", out[0]);

        // Sanity: the OLD single-input fallback formula (1 - components[0])
        // would have produced 0.75 here — a different value — confirming
        // this assertion actually exercises the second input dimension
        // rather than coincidentally matching the discarded-component path.
        assert!((out[0] - 0.75).abs() > 1e-3);
    }

    #[test]
    fn devicen_two_channel_type0_tint_transform_resolves_via_all_components() {
        // End-to-end: a DeviceN colour space with 2 named channels and a
        // Type 0 (sampled) tint transform, resolved through the full
        // Separation/DeviceN pipeline exactly as a `scn` operator would
        // drive it. Mirrors the structure of real-world multi-channel
        // DeviceN spot-colour PDFs (a sampled tint transform over an N>1
        // colorant set).
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(0));
        func_dict.insert(
            "Domain".into(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
            ]),
        );
        func_dict.insert(
            "Range".into(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
            ]),
        );
        func_dict
            .insert("Size".into(), Object::Array(vec![Object::Integer(2), Object::Integer(2)]));
        func_dict.insert("BitsPerSample".into(), Object::Integer(8));
        // 3 output channels (R, G, B on the DeviceRGB alternate), 4 grid
        // corners. Only the (1,1) corner (both inputs at their max) is
        // pure red; every other corner is black.
        #[rustfmt::skip]
        let samples: Vec<u8> = vec![
            0, 0, 0,       // (0,0)
            0, 0, 0,       // (1,0)
            0, 0, 0,       // (0,1)
            255, 0, 0,     // (1,1)
        ];
        let func_obj = Object::Stream {
            dict: func_dict,
            data: samples.into(),
        };
        let arr = vec![
            Object::Name("DeviceN".into()),
            Object::Array(vec![Object::Name("Alpha".into()), Object::Name("Beta".into())]),
            Object::Name("DeviceRGB".into()),
            func_obj,
        ];
        let space = Object::Array(arr);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![1.0, 1.0],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        assert_rgba(c, 1.0, 0.0, 0.0, 1.0);
    }

    #[test]
    fn separation_none_resolves_to_fully_transparent_for_composite() {
        // §8.6.6.3 reserved name `/None`: composite output is fully
        // transparent so the splice carries no marks through, mirroring
        // the per-plate `Skip` decision the InkRouter makes off the
        // OverprintPlan's `selector: InkSelector::None`.
        let arr = vec![
            Object::Name("Separation".into()),
            Object::Name("None".into()),
            Object::Name("DeviceGray".into()),
            Object::Dictionary({
                let mut d = HashMap::new();
                d.insert("FunctionType".into(), Object::Integer(2));
                d
            }),
        ];
        let space = Object::Array(arr);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![0.5],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 0.9).unwrap();
        match c {
            ResolvedColor::Rgba { a, .. } => {
                assert!((a - 0.0).abs() < 1e-6, "/None composite alpha must be 0");
            },
            other => panic!("expected Rgba; got {other:?}"),
        }
    }

    #[test]
    fn separation_with_unknown_function_type_falls_back_to_gray() {
        // FunctionType 99 is not a real PDF spec value; the resolver must
        // degrade safely rather than panic. Matches the existing inline
        // behaviour of "first component as gray".
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(99));
        let func_obj = Object::Dictionary(func_dict);
        let arr = vec![
            Object::Name("Separation".into()),
            Object::Name("Whatever".into()),
            Object::Name("DeviceCMYK".into()),
            func_obj,
        ];
        let space = Object::Array(arr);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![0.5],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        // First component as gray: g = 0.5
        assert_rgba(c, 0.5, 0.5, 0.5, 1.0);
    }

    #[test]
    fn iccbased_with_n4_routes_through_cmyk_fallback() {
        // ICCBased streams declare /N. With N=4 we treat components as
        // DeviceCMYK in the no-CMM fallback path (same as the existing
        // inline behaviour at `page_renderer.rs:584-617`).
        let mut stream_dict: HashMap<String, Object> = HashMap::new();
        stream_dict.insert("N".into(), Object::Integer(4));
        let icc_stream = Object::Stream {
            dict: stream_dict,
            data: Vec::new().into(),
        };
        let arr = vec![Object::Name("ICCBased".into()), icc_stream];
        let space = Object::Array(arr);
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![1.0, 0.0, 0.0, 0.0],
        };
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap();
        // ICCBased N=4 falls back to DeviceCMYK; CMYK(1,0,0,0) composites
        // through the process-ink converter to the cyan corner #00ADEF.
        assert_rgba(c, 0.0, 0.6784, 0.9373, 1.0);
    }

    #[test]
    fn alpha_passthrough_into_rgba() {
        // Every resolution path must fold the input alpha into the output
        // RGBA. Test the Device path here; the rest is covered by the
        // type-specific tests above.
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let lc = LogicalColor::Device(DeviceColor::Gray(0.5));
        let c = resolver.resolve(&lc, &ctx(&doc, &spaces), 0.3).unwrap();
        match c {
            ResolvedColor::Rgba { a, .. } => assert!((a - 0.3).abs() < 1e-6),
            _ => panic!("expected Rgba"),
        }
    }

    /// A Default* ICCBased space whose profile cannot be used falls back to
    /// its device-family /Alternate as that family, not through Default*
    /// again: CMYK 0 0 0 0 stays white rather than looping.
    #[test]
    fn test_unusable_default_icc_falls_back_to_its_alternate_once() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let profile = Object::Stream {
            dict: HashMap::from([
                ("N".to_string(), Object::Integer(4)),
                ("Alternate".to_string(), Object::Name("DeviceCMYK".into())),
            ]),
            data: bytes::Bytes::from_static(b"not a profile"),
        };
        let default_cmyk = Object::Array(vec![Object::Name("ICCBased".into()), profile]);
        let ctx =
            ResolutionContext::new(&doc, &spaces).with_defaults(None, None, Some(&default_cmyk));
        let space = Object::Name("DeviceCMYK".into());
        let colour = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![0.0, 0.0, 0.0, 0.0],
        };
        let resolved = ColorResolver::new().resolve(&colour, &ctx, 1.0).unwrap();
        let rgb = match resolved {
            ResolvedColor::Rgba { r, g, b, .. } => (r, g, b),
            ResolvedColor::Cmyk { c, m, y, k, .. } => crate::color::cmyk_to_rgb(c, m, y, k),
            other => panic!("{other:?}"),
        };
        assert!(rgb.0 > 0.95 && rgb.1 > 0.95 && rgb.2 > 0.95, "{rgb:?}");
    }

    /// §8.6.5.6: a device family named as a base or alternate takes the
    /// Default* space when it is a colour-space array; an entry that is
    /// itself a device name, or none, substitutes nothing.
    #[test]
    fn test_device_default_substitutes_only_an_array() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let cal = Object::Array(vec![Object::Name("CalGray".into())]);
        let name = Object::Name("DeviceGray".into());
        let ctx = ResolutionContext::new(&doc, &spaces).with_defaults(Some(&cal), None, None);
        assert_eq!(device_default("DeviceGray", &ctx), Some(&cal));
        assert_eq!(device_default("DeviceRGB", &ctx), None);
        let ctx = ResolutionContext::new(&doc, &spaces).with_defaults(Some(&name), None, None);
        assert_eq!(device_default("DeviceGray", &ctx), None);
    }

    /// §8.6.5.6: a Default* space naming its own device family is that
    /// family; it is not substituted into itself.
    #[test]
    fn test_default_space_naming_its_own_family_paints_that_family() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let rgb = Object::Array(vec![Object::Name("DeviceRGB".into())]);
        let ctx = ResolutionContext::new(&doc, &spaces).with_defaults(None, Some(&rgb), None);
        let lc = LogicalColor::Device(DeviceColor::Rgb(1.0, 0.0, 0.0));
        assert_rgba(resolver.resolve(&lc, &ctx, 1.0).unwrap(), 1.0, 0.0, 0.0, 1.0);
        let named = Object::Name("DeviceRGB".into());
        let c = resolver
            .resolve_spaced(&named, &[0.0, 1.0, 0.0], &ctx, 1.0)
            .unwrap();
        assert_rgba(c, 0.0, 1.0, 0.0, 1.0);
    }

    /// §8.6.5.5, Table 66: /Range is one pair per component, 0..1 each by
    /// default and when malformed.
    #[test]
    fn test_iccbased_ranges_read_range_or_default() {
        let dict =
            |range: Vec<Object>| HashMap::from([("Range".to_string(), Object::Array(range))]);
        let lab = dict(
            [0, 100, -128, 127, -128, 127]
                .into_iter()
                .map(Object::Integer)
                .collect(),
        );
        assert_eq!(iccbased_ranges(&lab, 3), vec![(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)]);
        let short = dict(vec![Object::Integer(0), Object::Integer(1)]);
        assert_eq!(iccbased_ranges(&short, 3), vec![(0.0, 1.0); 3]);
        assert_eq!(iccbased_ranges(&HashMap::new(), 1), vec![(0.0, 1.0)]);
    }

    /// §8.6.6.3: an index past a short palette reads its missing bytes as
    /// zeros, and hival is capped at 255.
    #[test]
    fn test_indexed_entry_past_a_short_palette_reads_zeros() {
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let ctx = ResolutionContext::new(&doc, &spaces);
        let space = |hival: i64| {
            Object::Array(vec![
                Object::Name("Indexed".into()),
                Object::Name("DeviceRGB".into()),
                Object::Integer(hival),
                Object::String(vec![0xFF, 0x00, 0x00]),
            ])
        };
        let rgb = |space: &Object, index: f32| {
            let color = LogicalColor::Spaced {
                space,
                components: smallvec::smallvec![index],
            };
            match ColorResolver::new().resolve(&color, &ctx, 1.0).unwrap() {
                ResolvedColor::Rgba { r, g, b, .. } => (r, g, b),
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(rgb(&space(1), 0.0), (1.0, 0.0, 0.0));
        assert_eq!(rgb(&space(1), 1.0), (0.0, 0.0, 0.0));
        // A hival past 255 is 255: index 300 snaps to 255, past the palette.
        assert_eq!(rgb(&space(1000), 300.0), (0.0, 0.0, 0.0));
    }

    #[test]
    fn cmyk_to_rgb_via_intent_with_no_output_intent_uses_process_inks() {
        // The fallback arm is the process-ink `cmyk_to_rgb`. Pin one
        // representative quadruple so a regression that re-routed the
        // no-OutputIntent path through some other conversion (e.g. back
        // to the §10.3.5 additive clamp) would surface here. CMYK(0.25,
        // 0, 0, 0) interpolates 0.75·paper + 0.25·cyan corner =
        // (0.75, 0.9196, 0.9843).
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let ctx = ResolutionContext::new(&doc, &spaces);
        let (r, g, b) = super::cmyk_to_rgb_via_intent(0.25, 0.0, 0.0, 0.0, &ctx);
        assert!((r - 0.75).abs() < 1e-4, "r: got {r}, want 0.75");
        assert!((g - 0.9196).abs() < 1e-4, "g: got {g}, want 0.9196");
        assert!((b - 0.9843).abs() < 1e-4, "b: got {b}, want 0.9843");
    }

    #[cfg(any(feature = "icc-qcms", feature = "icc-lcms2"))]
    #[test]
    fn cmyk_to_rgb_via_intent_falls_back_when_profile_has_no_cmm() {
        // The header-only stub profile parses (IccProfile::parse accepts
        // the 128-byte header) but qcms refuses to build a Transform
        // from it because there's no tag table. The wrapper devolves to
        // its no-CMM fallback internally — the helper must agree with
        // the no-OutputIntent path on the same input. This is the
        // shape a real but malformed /OutputIntents profile would take.
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let mut header_only = vec![0u8; 128];
        header_only[8..12].copy_from_slice(&0x04000000u32.to_be_bytes());
        header_only[12..16].copy_from_slice(b"prtr");
        header_only[16..20].copy_from_slice(b"CMYK");
        header_only[20..24].copy_from_slice(b"Lab ");
        header_only[36..40].copy_from_slice(b"acsp");
        let profile = std::sync::Arc::new(
            crate::color::IccProfile::parse(header_only, 4).expect("stub parses"),
        );
        let ctx = ResolutionContext::new(&doc, &spaces).with_output_intent(Some(&profile));
        let (r, g, b) = super::cmyk_to_rgb_via_intent(0.25, 0.0, 0.0, 0.0, &ctx);
        // The no-CMM fallback of `convert_cmyk_pixel` routes through
        // `crate::extractors::images::cmyk_pixel_to_rgb`, which is now
        // the process-ink `crate::color::cmyk_to_rgb` — the same
        // conversion the no-OutputIntent arm takes. So both arms agree
        // on the process-ink value for CMYK(0.25,0,0,0) ≈
        // (0.75, 0.9196, 0.9843); the 8-bit CMM round-trip widens the
        // tolerance slightly.
        assert!((r - 0.75).abs() < 0.01, "got r={r}");
        assert!((g - 0.9196).abs() < 0.01, "got g={g}");
        assert!((b - 0.9843).abs() < 0.01, "got b={b}");
    }

    // ── operand arity is the helpers' own precondition ──────────────
    //
    // A colour space's declared family and the operand count a content
    // stream supplies are independent, so every projection helper must
    // be total over the slice it is handed.

    #[test]
    fn three_as_rgb_degrades_when_operands_are_short() {
        // One operand against an RGB projection: gray, not a panic.
        assert_rgba(three_as_rgb(&[0.5], 1.0), 0.5, 0.5, 0.5, 1.0);
        assert_rgba(three_as_rgb(&[], 1.0), 0.0, 0.0, 0.0, 1.0);
        assert_rgba(three_as_rgb(&[0.25, 0.5], 1.0), 0.25, 0.25, 0.25, 1.0);
    }

    #[test]
    fn four_as_cmyk_native_degrades_when_operands_are_short() {
        // The `0.5 g` painted under a /DefaultGray [/DeviceCMYK]
        // override arrives here with a single operand.
        assert_rgba(four_as_cmyk_native(&[0.5], 1.0), 0.5, 0.5, 0.5, 1.0);
        assert_rgba(four_as_cmyk_native(&[], 1.0), 0.0, 0.0, 0.0, 1.0);
        assert_rgba(four_as_cmyk_native(&[0.1, 0.2, 0.3], 1.0), 0.1, 0.1, 0.1, 1.0);
    }

    #[test]
    fn projection_helpers_still_use_the_operands_they_have() {
        // Degrading on short input must not weaken the full-arity path.
        assert_rgba(three_as_rgb(&[1.0, 0.0, 0.0], 1.0), 1.0, 0.0, 0.0, 1.0);
        // Extra operands are ignored, not an error.
        assert_rgba(three_as_rgb(&[1.0, 0.0, 0.0, 0.9], 1.0), 1.0, 0.0, 0.0, 1.0);
        // Full-arity CMYK still emits the native quadruple, which
        // `assert_rgba` projects through the process-ink converter.
        let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 1.0);
        assert_rgba(four_as_cmyk_native(&[0.0, 0.0, 0.0, 1.0], 1.0), r, g, b, 1.0);
    }

    /// A document whose objects are numbered from 1 in the order given; the
    /// first must be the catalog.
    fn doc_with_objects(objects: &[&str]) -> crate::document::PdfDocument {
        let mut buf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(buf.len());
            buf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = buf.len();
        let n = objects.len() + 1;
        buf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        buf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        crate::document::PdfDocument::from_bytes(buf).expect("test PDF parses")
    }

    #[test]
    fn test_a_separation_fill_reads_a_stitching_tint_transform_with_indirect_arrays() {
        // Below 0.5 white to red, from 0.5 constant blue; /Functions and
        // /Bounds are indirect objects 3 and 4.
        let doc = doc_with_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "[ << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >> \
               << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >> ]",
            "[0.5]",
        ]);
        let mut func: HashMap<String, Object> = HashMap::new();
        func.insert("FunctionType".into(), Object::Integer(3));
        func.insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        func.insert("Functions".into(), Object::Reference(crate::object::ObjectRef::new(3, 0)));
        func.insert("Bounds".into(), Object::Reference(crate::object::ObjectRef::new(4, 0)));
        func.insert(
            "Encode".into(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
            ]),
        );
        let space = Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("Spot".into()),
            Object::Name("DeviceRGB".into()),
            Object::Dictionary(func),
        ]);
        let spaces = HashMap::new();
        let resolver = ColorResolver::new();
        let resolve = |tint: f32| {
            let lc = LogicalColor::Spaced {
                space: &space,
                components: smallvec::smallvec![tint],
            };
            resolver.resolve(&lc, &ctx(&doc, &spaces), 1.0).unwrap()
        };
        // Tint 1 falls in the second piece: blue, not the 1 - tint grey (black).
        assert_rgba(resolve(1.0), 0.0, 0.0, 1.0, 1.0);
        // Tint 0.25 is halfway along the first piece: white to red.
        assert_rgba(resolve(0.25), 1.0, 0.5, 0.5, 1.0);
    }

    /// §7.3.10: a number inside a function's array may itself be indirect;
    /// `/Bounds [3 0 R]` with object 3 being 0.5 splits the domain at 0.5.
    #[test]
    fn test_a_stitching_tint_transform_reads_an_indirect_bound() {
        let doc = doc_with_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "0.5",
        ]);
        let piece = |c0: [f64; 3], c1: [f64; 3]| {
            Object::Dictionary(HashMap::from([
                ("FunctionType".to_string(), Object::Integer(2)),
                (
                    "Domain".to_string(),
                    Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
                ),
                ("C0".to_string(), Object::Array(c0.iter().map(|&v| Object::Real(v)).collect())),
                ("C1".to_string(), Object::Array(c1.iter().map(|&v| Object::Real(v)).collect())),
                ("N".to_string(), Object::Integer(1)),
            ]))
        };
        let func = HashMap::from([
            ("FunctionType".to_string(), Object::Integer(3)),
            (
                "Domain".to_string(),
                Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
            ),
            (
                "Functions".to_string(),
                Object::Array(vec![
                    piece([1.0, 1.0, 1.0], [1.0, 0.0, 0.0]),
                    piece([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
                ]),
            ),
            (
                "Bounds".to_string(),
                Object::Array(vec![Object::Reference(crate::object::ObjectRef::new(3, 0))]),
            ),
            (
                "Encode".to_string(),
                Object::Array(vec![
                    Object::Integer(0),
                    Object::Integer(1),
                    Object::Integer(0),
                    Object::Integer(1),
                ]),
            ),
        ]);
        let space = Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("Spot".into()),
            Object::Name("DeviceRGB".into()),
            Object::Dictionary(func),
        ]);
        let spaces = HashMap::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![0.25],
        };
        // Below the bound: halfway along white to red. Read as 0, the bound
        // put tint 0.25 in the blue piece.
        let c = ColorResolver::new()
            .resolve(&lc, &ctx(&doc, &spaces), 1.0)
            .unwrap();
        assert_rgba(c, 1.0, 0.5, 0.5, 1.0);
    }

    #[test]
    fn test_a_stitching_tint_transform_clips_its_outputs_to_its_range() {
        // The piece yields 2.0; the stitching function's /Range [0 0.5] clips
        // it to 0.5 (without the clip the grey projection reads 1.0).
        let doc = fixture_doc();
        let mut piece: HashMap<String, Object> = HashMap::new();
        piece.insert("FunctionType".into(), Object::Integer(2));
        piece.insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        piece.insert("C0".into(), Object::Array(vec![Object::Real(2.0)]));
        piece.insert("C1".into(), Object::Array(vec![Object::Real(2.0)]));
        piece.insert("N".into(), Object::Integer(1));
        let mut func: HashMap<String, Object> = HashMap::new();
        func.insert("FunctionType".into(), Object::Integer(3));
        func.insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        func.insert("Range".into(), Object::Array(vec![Object::Integer(0), Object::Real(0.5)]));
        func.insert("Functions".into(), Object::Array(vec![Object::Dictionary(piece)]));
        func.insert("Bounds".into(), Object::Array(vec![]));
        func.insert("Encode".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        let space = Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("Spot".into()),
            Object::Name("DeviceGray".into()),
            Object::Dictionary(func),
        ]);
        let spaces = HashMap::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: smallvec::smallvec![0.5],
        };
        let c = ColorResolver::new()
            .resolve(&lc, &ctx(&doc, &spaces), 1.0)
            .unwrap();
        assert_rgba(c, 0.5, 0.5, 0.5, 1.0);
    }

    fn reals(v: &[f64]) -> Object {
        Object::Array(v.iter().map(|&x| Object::Real(x)).collect())
    }

    fn function_dict(entries: &[(&str, Object)]) -> HashMap<String, Object> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    fn sampled_function(entries: &[(&str, Object)], data: &[u8]) -> Object {
        Object::Stream {
            dict: function_dict(entries),
            data: data.to_vec().into(),
        }
    }

    /// The RGB a fill in `[/Separation /Spot <alternate> <function>]` (or the
    /// DeviceN of `inks` colorants, when more than one) resolves to.
    fn tint_fill(function: &Object, alternate: &str, tints: &[f32]) -> (f32, f32, f32) {
        let space = if tints.len() == 1 {
            Object::Array(vec![
                Object::Name("Separation".into()),
                Object::Name("Spot".into()),
                Object::Name(alternate.into()),
                function.clone(),
            ])
        } else {
            Object::Array(vec![
                Object::Name("DeviceN".into()),
                Object::Array(
                    (0..tints.len())
                        .map(|i| Object::Name(format!("Ink{i}")))
                        .collect(),
                ),
                Object::Name(alternate.into()),
                function.clone(),
            ])
        };
        let doc = fixture_doc();
        let spaces = HashMap::new();
        let lc = LogicalColor::Spaced {
            space: &space,
            components: tints.iter().copied().collect(),
        };
        match ColorResolver::new()
            .resolve(&lc, &ctx(&doc, &spaces), 1.0)
            .unwrap()
        {
            ResolvedColor::Rgba { r, g, b, .. } => (r, g, b),
            other => panic!("expected Rgba, got {other:?}"),
        }
    }

    /// The tint transforms the characterisation below runs, each over
    /// DeviceRGB, with the number of tints it takes.
    fn tint_transforms() -> Vec<(&'static str, usize, Object)> {
        let type2 = |c0: &[f64], c1: &[f64], n: f64| {
            Object::Dictionary(function_dict(&[
                ("FunctionType", Object::Integer(2)),
                ("Domain", reals(&[0.0, 1.0])),
                ("C0", reals(c0)),
                ("C1", reals(c1)),
                ("N", Object::Real(n)),
            ]))
        };
        let stitching = Object::Dictionary(function_dict(&[
            ("FunctionType", Object::Integer(3)),
            ("Domain", reals(&[0.0, 1.0])),
            (
                "Functions",
                Object::Array(vec![
                    type2(&[1.0, 1.0, 1.0], &[1.0, 0.0, 0.0], 1.0),
                    type2(&[0.0, 0.0, 1.0], &[0.0, 1.0, 0.0], 2.0),
                ]),
            ),
            ("Bounds", reals(&[0.4])),
            ("Encode", reals(&[0.0, 1.0, 0.0, 1.0])),
        ]));
        let calculator = Object::Stream {
            dict: function_dict(&[
                ("FunctionType", Object::Integer(4)),
                ("Domain", reals(&[0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
            ]),
            data: b"{ dup dup mul exch dup 0.5 mul exch 1 exch sub }"
                .to_vec()
                .into(),
        };
        let sampled_8 = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", reals(&[0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(3)])),
                ("BitsPerSample", Object::Integer(8)),
            ],
            &[255, 255, 255, 200, 40, 90, 0, 0, 10],
        );
        let sampled_16 = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", reals(&[0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2)])),
                ("BitsPerSample", Object::Integer(16)),
                ("Decode", reals(&[0.0, 1.0, 0.2, 0.8, 1.0, 0.0])),
            ],
            &[
                0x10, 0x00, 0x80, 0x00, 0xFF, 0xFF, 0xF0, 0x00, 0x20, 0x00, 0x00, 0x00,
            ],
        );
        let sampled_cubic = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", reals(&[0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(5)])),
                ("BitsPerSample", Object::Integer(8)),
                ("Order", Object::Integer(3)),
            ],
            &[
                0, 0, 0, 30, 60, 90, 200, 120, 60, 220, 180, 30, 255, 255, 255,
            ],
        );
        let sampled_2d = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", reals(&[0.0, 1.0, 0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2), Object::Integer(3)])),
                ("BitsPerSample", Object::Integer(4)),
            ],
            &[0x0F, 0x37, 0xA1, 0x55, 0xC3, 0x9E, 0x08, 0xF2, 0x64],
        );
        vec![
            ("exponential", 1, type2(&[0.0, 0.2, 1.0], &[1.0, 0.6, 0.0], 2.0)),
            ("stitching", 1, stitching),
            ("calculator", 1, calculator),
            ("sampled, 8 bits", 1, sampled_8),
            ("sampled, 16 bits with /Decode", 1, sampled_16),
            ("sampled, cubic", 1, sampled_cubic),
            ("sampled, two inputs at 4 bits", 2, sampled_2d),
        ]
    }

    /// A fill's tint transform gives the colour the shared function evaluator
    /// gives for the same function — the one shadings, images and text
    /// colours use — for every function type, so a Separation or DeviceN
    /// colour is one colour whichever path paints it.
    #[test]
    fn test_a_fill_tint_transform_agrees_with_the_shared_function_evaluator() {
        let doc = fixture_doc();
        for (what, inputs, function) in tint_transforms() {
            for t in [0.0f32, 0.15, 0.4, 0.5, 0.77, 1.0] {
                let tints: Vec<f32> = (0..inputs).map(|i| (t + 0.3 * i as f32).min(1.0)).collect();
                let prepared = crate::functions::pdf_function::prepare_function(&function, &doc);
                let want = crate::functions::pdf_function::eval_pdf_function(
                    &function, &doc, &tints, &prepared,
                )
                .unwrap_or_else(|| panic!("{what}: the shared evaluator evaluates it"));
                let got = tint_fill(&function, "DeviceRGB", &tints);
                for (k, (g, w)) in [got.0, got.1, got.2].iter().zip(&want).enumerate() {
                    assert!(
                        (g - w.clamp(0.0, 1.0)).abs() < 1e-4,
                        "{what} at {tints:?}, output {k}: fill {g}, shared {w}"
                    );
                }
            }
        }
    }

    /// The `1 − tint` grey a fill falls back to when its tint transform cannot
    /// be evaluated.
    fn fallback_grey(tint: f32) -> (f32, f32, f32) {
        (1.0 - tint, 1.0 - tint, 1.0 - tint)
    }

    fn close(a: (f32, f32, f32), b: (f32, f32, f32)) -> bool {
        (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4 && (a.2 - b.2).abs() < 1e-4
    }

    /// Table 39 makes /BitsPerSample required: a sampled tint transform
    /// without it is not read at an assumed 8 bits, and the fill takes the
    /// reported fallback.
    #[test]
    fn test_a_sampled_tint_transform_without_a_sample_depth_is_not_read_at_eight_bits() {
        let f = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", reals(&[0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2)])),
            ],
            &[255, 255],
        );
        let got = tint_fill(&f, "DeviceGray", &[0.25]);
        assert!(close(got, fallback_grey(0.25)), "got {got:?}");
    }

    /// Table 38 makes /Domain required for every function: a sampled tint
    /// transform without one is not given an assumed `[0 1]`.
    #[test]
    fn test_a_sampled_tint_transform_without_a_domain_is_not_given_one() {
        let f = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Range", reals(&[0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2)])),
                ("BitsPerSample", Object::Integer(8)),
            ],
            &[255, 255],
        );
        let got = tint_fill(&f, "DeviceGray", &[0.25]);
        assert!(close(got, fallback_grey(0.25)), "got {got:?}");
    }

    /// A tint transform of more inputs than the space has tints reads the
    /// missing inputs as 0, as every other function in the renderer does,
    /// rather than refusing the colour.
    #[test]
    fn test_a_tint_transform_of_more_inputs_than_tints_reads_the_rest_as_zero() {
        // Size [2 2]: (0,0)=0.2 (1,0)=0.6 (0,1)=1 (1,1)=1.
        let f = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", reals(&[0.0, 1.0, 0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2), Object::Integer(2)])),
                ("BitsPerSample", Object::Integer(8)),
            ],
            &[51, 153, 255, 255],
        );
        let got = tint_fill(&f, "DeviceGray", &[1.0]);
        assert!(close(got, (0.6, 0.6, 0.6)), "got {got:?}");
    }

    /// An /Encode with more entries than the inputs need is read for the
    /// inputs it has; the extra numbers do not void the function.
    #[test]
    fn test_a_sampled_tint_transform_with_a_long_encode_is_evaluated() {
        let f = sampled_function(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", reals(&[0.0, 1.0])),
                ("Range", reals(&[0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2)])),
                ("BitsPerSample", Object::Integer(8)),
                ("Encode", reals(&[0.0, 1.0, 9.0, 9.0])),
            ],
            &[0, 255],
        );
        let got = tint_fill(&f, "DeviceGray", &[0.25]);
        assert!(close(got, (0.25, 0.25, 0.25)), "got {got:?}");
    }

    /// Table 40: with a non-integer exponent x must be non-negative. An input
    /// below zero inside the /Domain is taken as 0, giving C0, not NaN.
    #[test]
    fn test_an_exponential_tint_transform_with_a_fractional_exponent_gives_c0_below_zero() {
        let f = Object::Dictionary(function_dict(&[
            ("FunctionType", Object::Integer(2)),
            ("Domain", reals(&[-1.0, 1.0])),
            ("C0", reals(&[0.3])),
            ("C1", reals(&[1.0])),
            ("N", Object::Real(0.5)),
        ]));
        let got = tint_fill(&f, "DeviceGray", &[-0.25]);
        assert!(close(got, (0.3, 0.3, 0.3)), "got {got:?}");
    }

    /// §7.10.5: a calculator function is a stream. A dictionary that claims
    /// to be one has no program, and the fill takes the reported fallback
    /// rather than passing the tints through as colour.
    #[test]
    fn test_a_calculator_tint_transform_that_is_not_a_stream_is_not_passed_through() {
        let f = Object::Dictionary(function_dict(&[
            ("FunctionType", Object::Integer(4)),
            ("Domain", reals(&[0.0, 1.0])),
            ("Range", reals(&[0.0, 1.0])),
        ]));
        let got = tint_fill(&f, "DeviceGray", &[0.25]);
        assert!(close(got, fallback_grey(0.25)), "got {got:?}");
    }

    /// §7.10.1: an array of single-output functions is a function of as
    /// many outputs; as a tint transform it gives one alternate component
    /// each.
    #[test]
    fn test_a_tint_transform_given_as_an_array_of_functions_is_evaluated() {
        let channel = |c1: f64| {
            Object::Dictionary(function_dict(&[
                ("FunctionType", Object::Integer(2)),
                ("Domain", reals(&[0.0, 1.0])),
                ("C0", reals(&[0.0])),
                ("C1", reals(&[c1])),
                ("N", Object::Integer(1)),
            ]))
        };
        let f = Object::Array(vec![channel(1.0), channel(0.5), channel(0.0)]);
        let got = tint_fill(&f, "DeviceRGB", &[0.5]);
        assert!(close(got, (0.5, 0.25, 0.0)), "got {got:?}");
    }

    /// The colour spaces the cross-engine characterisation runs, each with
    /// the components it is painted with. Objects 3 and 4 of
    /// [`spaces_doc`] are a sampled tint transform and an unparsable profile.
    fn spaces_under_test() -> Vec<(&'static str, Object, Vec<f32>)> {
        let name = |n: &str| Object::Name(n.to_string());
        let dict = |entries: &[(&str, Object)]| Object::Dictionary(function_dict(entries));
        let r = |n: u32| Object::Reference(crate::object::ObjectRef::new(n, 0));
        let d50 = reals(&[0.9642, 1.0, 0.8249]);
        let lab = Object::Array(vec![
            name("Lab"),
            dict(&[
                ("WhitePoint", d50.clone()),
                ("Range", reals(&[-50.0, 60.0, -70.0, 80.0])),
            ]),
        ]);
        let type2 = dict(&[
            ("FunctionType", Object::Integer(2)),
            ("Domain", reals(&[0.0, 1.0])),
            ("C0", reals(&[1.0, 1.0, 1.0])),
            ("C1", reals(&[0.1, 0.5, 0.9])),
            ("N", Object::Real(1.5)),
        ]);
        vec![
            (
                "CalGray",
                Object::Array(vec![
                    name("CalGray"),
                    dict(&[("WhitePoint", d50.clone()), ("Gamma", Object::Real(1.8))]),
                ]),
                vec![0.4],
            ),
            (
                "CalRGB",
                Object::Array(vec![
                    name("CalRGB"),
                    dict(&[
                        ("WhitePoint", d50.clone()),
                        ("Gamma", reals(&[1.8, 2.2, 1.0])),
                        ("Matrix", reals(&[0.45, 0.22, 0.02, 0.36, 0.71, 0.12, 0.14, 0.06, 0.78])),
                    ]),
                ]),
                vec![0.2, 0.6, 0.9],
            ),
            ("Lab", lab.clone(), vec![62.0, 20.0, -35.0]),
            (
                "Indexed over DeviceRGB",
                Object::Array(vec![
                    name("Indexed"),
                    name("DeviceRGB"),
                    Object::Integer(2),
                    Object::String(vec![255, 0, 0, 10, 200, 30, 0, 0, 255]),
                ]),
                vec![1.0],
            ),
            (
                "Indexed over Lab",
                Object::Array(vec![
                    name("Indexed"),
                    lab,
                    Object::Integer(1),
                    Object::String(vec![10, 20, 30, 200, 100, 220]),
                ]),
                vec![1.0],
            ),
            (
                "Separation over DeviceRGB",
                Object::Array(vec![name("Separation"), name("Spot"), name("DeviceRGB"), type2]),
                vec![0.6],
            ),
            (
                "DeviceN over DeviceCMYK, sampled",
                Object::Array(vec![
                    name("DeviceN"),
                    Object::Array(vec![name("A"), name("B")]),
                    name("DeviceCMYK"),
                    r(3),
                ]),
                vec![0.3, 0.8],
            ),
            (
                "ICCBased with an unusable profile, over its alternate",
                Object::Array(vec![name("ICCBased"), r(4)]),
                vec![0.1, 0.7, 0.3],
            ),
        ]
    }

    fn spaces_doc() -> crate::document::PdfDocument {
        doc_with_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "<< /FunctionType 0 /Domain [0 1 0 1] /Range [0 1 0 1 0 1 0 1] /Size [2 2] \
               /BitsPerSample 8 /Length 16 >>\nstream\n\
               \x00\x00\x00\x00\x00\x7f\x00\x00\x00\x00\x7f\x00\x40\x40\x40\x40\nendstream",
            "<< /N 3 /Alternate /DeviceRGB /Length 4 >>\nstream\nnone\nendstream",
        ])
    }

    /// The colour a text span reports and the colour a fill paints are one
    /// colour for each family: the reported colour comes from the same
    /// resolution as the painted one.
    #[test]
    fn test_reported_and_painted_colours_agree_for_every_space_family() {
        let doc = spaces_doc();
        let spaces = HashMap::new();
        for (what, space, components) in spaces_under_test() {
            let lc = LogicalColor::Spaced {
                space: &space,
                components: components.iter().copied().collect(),
            };
            let painted = match ColorResolver::new()
                .resolve(&lc, &ctx(&doc, &spaces), 1.0)
                .unwrap()
            {
                ResolvedColor::Rgba { r, g, b, .. } | ResolvedColor::IccCmyk { r, g, b, .. } => {
                    (r, g, b)
                },
                ResolvedColor::Cmyk { c, m, y, k, .. } => cmyk_to_rgb(c, m, y, k),
                other => panic!("{what}: {other:?}"),
            };
            let reported = crate::extractors::text_color::ColorSpacePlan::build(Some(&doc), &space)
                .and_then(|plan| plan.convert(Some(&doc), &components))
                .unwrap_or_else(|| panic!("{what}: a reported colour"))
                .rgb;
            for (k, (p, q)) in [painted.0, painted.1, painted.2]
                .iter()
                .zip([reported.0, reported.1, reported.2])
                .enumerate()
            {
                assert!(
                    (p - q).abs() < 2.0 / 255.0,
                    "{what}, channel {k}: painted {p}, reported {q}"
                );
            }
        }
    }

    /// §7.3.10: a Lab space's dictionary may be an indirect object, with the
    /// same meaning as the direct one; a fill in it is the same colour.
    #[test]
    fn test_a_lab_fill_reads_an_indirect_dictionary() {
        let doc = doc_with_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "<< /WhitePoint [0.9642 1 0.8249] >>",
        ]);
        let spaces = HashMap::new();
        let direct = Object::Array(vec![
            Object::Name("Lab".into()),
            Object::Dictionary(function_dict(&[("WhitePoint", reals(&[0.9642, 1.0, 0.8249]))])),
        ]);
        let indirect = Object::Array(vec![
            Object::Name("Lab".into()),
            Object::Reference(crate::object::ObjectRef::new(3, 0)),
        ]);
        let paint = |space: &Object| {
            let lc = LogicalColor::Spaced {
                space,
                components: smallvec::smallvec![40.0, 30.0, -20.0],
            };
            ColorResolver::new()
                .resolve(&lc, &ctx(&doc, &spaces), 1.0)
                .unwrap()
        };
        let ResolvedColor::Rgba { r, g, b, .. } = paint(&direct) else {
            panic!("an RGB colour");
        };
        assert_rgba(paint(&indirect), r, g, b, 1.0);
    }
}
