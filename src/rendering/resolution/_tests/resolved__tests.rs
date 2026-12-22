use super::*;
use smallvec::smallvec;

#[test]
fn ink_name_round_trip() {
    let i = InkName::new("PANTONE 185 C");
    assert_eq!(i.as_str(), "PANTONE 185 C");
}

#[test]
fn ink_name_equality_is_string_equality() {
    // Spot ink routing depends on case-sensitive name matching per
    // ISO 32000-1 §8.6.6.4; the canonical inks ("Cyan", "Magenta",
    // …) are compared as their exact names.
    assert_eq!(InkName::new("Cyan"), InkName::new("Cyan"));
    assert_ne!(InkName::new("Cyan"), InkName::new("cyan"));
}

#[test]
fn overprint_plan_disabled_is_no_op_marker() {
    // When OP/op is false, the plan is a marker only — backends short
    // circuit and paint every channel.
    let plan = OverprintPlan {
        enabled: false,
        mode: 0,
        participating: SmallVec::new(),
        selector: InkSelector::Listed,
        all_tint: 0.0,
        spot_source: None,
        alt_cmyk_fallback: None,
    };
    assert!(!plan.enabled);
}

#[test]
fn overprint_plan_participating_inline_capacity() {
    // 4-process DeviceCMYK stays inline.
    let plan = OverprintPlan {
        enabled: true,
        mode: 0,
        participating: smallvec![
            ParticipatingChannel {
                ink: InkName::new("Cyan"),
                value: 0.5
            },
            ParticipatingChannel {
                ink: InkName::new("Magenta"),
                value: 0.0
            },
            ParticipatingChannel {
                ink: InkName::new("Yellow"),
                value: 0.3
            },
            ParticipatingChannel {
                ink: InkName::new("Black"),
                value: 0.1
            },
        ],
        selector: InkSelector::Listed,
        all_tint: 0.0,
        spot_source: None,
        alt_cmyk_fallback: None,
    };
    assert_eq!(plan.participating.len(), 4);
    assert!(!plan.participating.spilled());
}

#[test]
fn resolved_color_rgba_includes_alpha() {
    let c = ResolvedColor::Rgba {
        r: 1.0,
        g: 0.5,
        b: 0.25,
        a: 0.75,
    };
    match c {
        ResolvedColor::Rgba { a, .. } => assert!((a - 0.75).abs() < 1e-6),
        _ => panic!("expected Rgba"),
    }
}

#[test]
fn blend_plan_native_carries_skia_mode() {
    let p = BlendPlan::Native(tiny_skia::BlendMode::Multiply);
    match p {
        BlendPlan::Native(m) => assert_eq!(m, tiny_skia::BlendMode::Multiply),
        BlendPlan::Simulated(_) => panic!("expected Native"),
    }
}

#[test]
fn clip_plan_mask_is_arc_shared() {
    let mask = Arc::new(tiny_skia::Mask::new(4, 4).expect("4x4 mask allocates"));
    let plan_a = ClipPlan::Mask(mask.clone());
    let plan_b = ClipPlan::Mask(mask.clone());
    // The point of using Arc is that the fill and stroke sides of a
    // single B/b operator share one composed mask without copying.
    match (&plan_a, &plan_b) {
        (ClipPlan::Mask(a), ClipPlan::Mask(b)) => assert!(Arc::ptr_eq(a, b)),
        _ => panic!("both should be Mask"),
    }
}
