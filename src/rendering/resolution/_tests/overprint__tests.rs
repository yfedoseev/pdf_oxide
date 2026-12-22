use super::*;

fn fresh_gs() -> GraphicsState {
    GraphicsState::new()
}

#[test]
fn default_state_yields_disabled_plan() {
    // ISO 32000-1 §11.7.4 default: OP/op false, OPM 0. The plan is a
    // marker only; backends short-circuit.
    let gs = fresh_gs();
    let color = ResolvedColor::Rgba {
        r: 1.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    let r = OverprintResolver::new();
    let plan = r.resolve(&gs, PaintSide::Fill, &color);
    assert!(!plan.enabled);
    assert_eq!(plan.mode, 0);
}

#[test]
fn fill_op_reads_lowercase_op() {
    // /op is the non-stroking overprint per §11.7.4; the resolver reads
    // it for Fill intents.
    let mut gs = fresh_gs();
    gs.fill_overprint = true;
    gs.stroke_overprint = false;
    let color = ResolvedColor::Cmyk {
        c: 0.5,
        m: 0.0,
        y: 0.0,
        k: 0.0,
        a: 1.0,
    };
    let plan = OverprintResolver::new().resolve(&gs, PaintSide::Fill, &color);
    assert!(plan.enabled);
}

#[test]
fn stroke_op_reads_uppercase_op() {
    let mut gs = fresh_gs();
    gs.fill_overprint = false;
    gs.stroke_overprint = true;
    let color = ResolvedColor::Cmyk {
        c: 0.5,
        m: 0.0,
        y: 0.0,
        k: 0.0,
        a: 1.0,
    };
    let plan = OverprintResolver::new().resolve(&gs, PaintSide::Stroke, &color);
    assert!(plan.enabled);
}

#[test]
fn cmyk_color_lists_four_process_inks_with_values() {
    let mut gs = fresh_gs();
    gs.fill_overprint = true;
    let color = ResolvedColor::Cmyk {
        c: 0.1,
        m: 0.2,
        y: 0.3,
        k: 0.4,
        a: 1.0,
    };
    let plan = OverprintResolver::new().resolve(&gs, PaintSide::Fill, &color);
    assert_eq!(plan.participating.len(), 4);
    assert_eq!(plan.participating[0].ink, InkName::new("Cyan"));
    assert!((plan.participating[0].value - 0.1).abs() < 1e-6);
    assert_eq!(plan.participating[1].ink, InkName::new("Magenta"));
    assert!((plan.participating[1].value - 0.2).abs() < 1e-6);
    assert_eq!(plan.participating[3].ink, InkName::new("Black"));
    assert!((plan.participating[3].value - 0.4).abs() < 1e-6);
}

#[test]
fn rgb_color_lists_no_participating_channels() {
    // §11.7.4 overprint is a separation concept; RGB sources don't
    // route to plates. The resolver returns an empty participating
    // set so per-plate backends naturally skip the intent.
    let mut gs = fresh_gs();
    gs.fill_overprint = true;
    let color = ResolvedColor::Rgba {
        r: 1.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    let plan = OverprintResolver::new().resolve(&gs, PaintSide::Fill, &color);
    assert!(plan.participating.is_empty());
}

#[test]
fn opm_passthrough() {
    // /OPM is opaque to this stage — we just pass it through. The
    // per-channel routing logic (the OPM=1 "zero = unspecified"
    // rule) lives in the InkRouter stage where it can consult the
    // target ink.
    let mut gs = fresh_gs();
    gs.overprint_mode = 1;
    gs.fill_overprint = true;
    let color = ResolvedColor::Cmyk {
        c: 0.0,
        m: 0.5,
        y: 0.0,
        k: 0.0,
        a: 1.0,
    };
    let plan = OverprintResolver::new().resolve(&gs, PaintSide::Fill, &color);
    assert_eq!(plan.mode, 1);
}
