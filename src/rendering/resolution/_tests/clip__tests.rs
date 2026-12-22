use super::*;

#[test]
fn no_mask_yields_none() {
    let plan = ClipResolver::new().resolve_with_mask(None);
    match plan {
        ClipPlan::None => {},
        _ => panic!("expected None"),
    }
}

#[test]
fn mask_round_trip_preserves_arc_identity() {
    // The pipeline's contract is that the fill and stroke sides of a
    // single B/b operator share one composed mask. Cloning the Arc
    // (not the Mask) is how we achieve that without rasterising twice.
    let mask = Arc::new(tiny_skia::Mask::new(8, 8).expect("8x8 mask"));
    let plan_a = ClipResolver::new().resolve_with_mask(Some(mask.clone()));
    let plan_b = ClipResolver::new().resolve_with_mask(Some(mask.clone()));
    let (a, b) = match (&plan_a, &plan_b) {
        (ClipPlan::Mask(a), ClipPlan::Mask(b)) => (a, b),
        _ => panic!("both plans should be Mask"),
    };
    assert!(Arc::ptr_eq(a, b), "the resolver must wrap, not clone, the underlying Mask");
}

#[test]
fn mask_dimensions_round_trip() {
    // Sanity check that the resolver doesn't accidentally re-allocate
    // or resize the mask; we hand the same data to the backend.
    let mask = Arc::new(tiny_skia::Mask::new(13, 17).expect("13x17 mask"));
    let plan = ClipResolver::new().resolve_with_mask(Some(mask));
    match plan {
        ClipPlan::Mask(m) => {
            assert_eq!(m.width(), 13);
            assert_eq!(m.height(), 17);
        },
        _ => panic!("expected Mask"),
    }
}
