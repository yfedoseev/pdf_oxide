use super::*;
use crate::content::graphics_state::{GraphicsState, Matrix};
use crate::object::Object;
use smallvec::smallvec;
use std::collections::HashMap;

use super::super::intent::{DeviceColor, LogicalColor, PaintKind};
use super::super::resolved::{BlendPlan, ClipPlan, ResolvedColor};
use super::super::test_support::fixture_doc;

fn rectangle_path() -> tiny_skia::Path {
    let mut pb = tiny_skia::PathBuilder::new();
    pb.move_to(0.0, 0.0);
    pb.line_to(10.0, 0.0);
    pb.line_to(10.0, 10.0);
    pb.line_to(0.0, 10.0);
    pb.close();
    pb.finish().expect("non-empty path")
}

#[test]
fn pipeline_resolves_device_gray_path_fill() {
    let doc = fixture_doc();
    let spaces = HashMap::new();
    let ctx = ResolutionContext::new(&doc, &spaces);
    let pipeline = ResolutionPipeline::new();

    let path = rectangle_path();
    let mut gs = GraphicsState::new();
    gs.fill_alpha = 0.8;
    let intent = PaintIntent {
        kind: PaintKind::Path {
            path: &path,
            fill_rule: tiny_skia::FillRule::Winding,
        },
        side: PaintSide::Fill,
        gs: &gs,
        color: LogicalColor::Device(DeviceColor::Gray(0.25)),
        ctm: Matrix::identity(),
    };

    let cmd = pipeline.resolve(&intent, &ctx, None).unwrap();

    // Colour: Gray(0.25) folded with fill_alpha=0.8 → Rgba(0.25, 0.25, 0.25, 0.8).
    match cmd.color {
        ResolvedColor::Rgba { r, g, b, a } => {
            assert!((r - 0.25).abs() < 1e-6);
            assert!((g - 0.25).abs() < 1e-6);
            assert!((b - 0.25).abs() < 1e-6);
            assert!((a - 0.8).abs() < 1e-6);
        },
        _ => panic!("expected Rgba"),
    }

    // Default GS: overprint disabled, mode 0.
    assert!(!cmd.overprint.enabled);
    assert_eq!(cmd.overprint.mode, 0);

    // Default GS blend = Normal → SourceOver native.
    match cmd.blend {
        BlendPlan::Native(tiny_skia::BlendMode::SourceOver) => {},
        other => panic!("expected SourceOver, got {other:?}"),
    }

    // No clip mask passed.
    match cmd.clip {
        ClipPlan::None => {},
        _ => panic!("expected ClipPlan::None"),
    }
}

#[test]
fn pipeline_passes_through_clip_mask_arc() {
    let doc = fixture_doc();
    let spaces = HashMap::new();
    let ctx = ResolutionContext::new(&doc, &spaces);
    let pipeline = ResolutionPipeline::new();
    let path = rectangle_path();
    let gs = GraphicsState::new();
    let intent = PaintIntent {
        kind: PaintKind::Path {
            path: &path,
            fill_rule: tiny_skia::FillRule::Winding,
        },
        side: PaintSide::Fill,
        gs: &gs,
        color: LogicalColor::Device(DeviceColor::Gray(0.0)),
        ctm: Matrix::identity(),
    };

    let mask = Arc::new(tiny_skia::Mask::new(4, 4).unwrap());
    let cmd = pipeline.resolve(&intent, &ctx, Some(mask.clone())).unwrap();
    match cmd.clip {
        ClipPlan::Mask(m) => assert!(Arc::ptr_eq(&m, &mask)),
        _ => panic!("expected ClipPlan::Mask"),
    }
}

#[test]
fn pipeline_picks_stroke_alpha_for_stroke_side() {
    let doc = fixture_doc();
    let spaces = HashMap::new();
    let ctx = ResolutionContext::new(&doc, &spaces);
    let pipeline = ResolutionPipeline::new();
    let path = rectangle_path();
    let mut gs = GraphicsState::new();
    gs.fill_alpha = 0.4;
    gs.stroke_alpha = 0.6;
    let intent = PaintIntent {
        kind: PaintKind::Path {
            path: &path,
            fill_rule: tiny_skia::FillRule::Winding,
        },
        side: PaintSide::Stroke,
        gs: &gs,
        color: LogicalColor::Device(DeviceColor::Rgb(1.0, 0.0, 0.0)),
        ctm: Matrix::identity(),
    };
    let cmd = pipeline.resolve(&intent, &ctx, None).unwrap();
    match cmd.color {
        ResolvedColor::Rgba { a, .. } => assert!((a - 0.6).abs() < 1e-6),
        _ => panic!("expected Rgba"),
    }
}

#[test]
fn pipeline_resolves_spaced_separation_with_type4_end_to_end() {
    // Full pipeline path for the regression case: an `scn` against a
    // Separation/DeviceCMYK/Type-4 space must resolve to a non-black
    // RGBA — not the `1.0 - tint = 0` solid black the existing inline
    // path produces. This is the same logic exercised in
    // `color::tests::separation_with_type4_calculator_evaluates_program`
    // but here we run it through the whole pipeline so we also verify
    // the resolver composition (alpha fold, overprint plan, blend plan,
    // clip plan) doesn't interfere.
    let program = b"{ 0.0 exch 0.0 0.0 }";
    let mut func_dict: HashMap<String, Object> = HashMap::new();
    func_dict.insert("FunctionType".into(), Object::Integer(4));
    let func_obj = Object::Stream {
        dict: func_dict,
        data: program.to_vec().into(),
    };
    let space = Object::Array(vec![
        Object::Name("Separation".into()),
        Object::Name("MagentaSpot".into()),
        Object::Name("DeviceCMYK".into()),
        func_obj,
    ]);

    let doc = fixture_doc();
    let spaces = HashMap::new();
    let ctx = ResolutionContext::new(&doc, &spaces);
    let pipeline = ResolutionPipeline::new();
    let path = rectangle_path();
    let gs = GraphicsState::new();
    let intent = PaintIntent {
        kind: PaintKind::Path {
            path: &path,
            fill_rule: tiny_skia::FillRule::Winding,
        },
        side: PaintSide::Fill,
        gs: &gs,
        color: LogicalColor::Spaced {
            space: &space,
            components: smallvec![1.0],
        },
        ctm: Matrix::identity(),
    };
    let cmd = pipeline.resolve(&intent, &ctx, None).unwrap();
    // Separation with a DeviceCMYK alternate now emits Cmyk so the
    // per-plate router has the channel decomposition. Project to
    // RGBA through the same composite converter the renderer uses
    // (process-ink `cmyk_to_rgb_via_intent`) and pin the process-ink
    // magenta corner #EC008C = (0.9255, 0, 0.5490).
    let (r, g, b, a) = match cmd.color {
        ResolvedColor::Rgba { r, g, b, a } => (r, g, b, a),
        ResolvedColor::Cmyk { c, m, y, k, a } => {
            let (rr, gg, bb) =
                crate::rendering::resolution::color::cmyk_to_rgb_via_intent(c, m, y, k, &ctx);
            (rr, gg, bb, a)
        },
        other => panic!("expected Rgba or Cmyk; got {other:?}"),
    };
    assert!((r - 0.9255).abs() < 1e-3, "r={r}");
    assert!((g - 0.0).abs() < 1e-3, "g={g}");
    assert!((b - 0.5490).abs() < 1e-3, "b={b}");
    assert!((a - 1.0).abs() < 1e-3, "a={a}");
}
