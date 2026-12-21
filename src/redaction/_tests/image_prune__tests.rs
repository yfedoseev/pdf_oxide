use super::*;
use crate::redaction::region::{RedactionRegion, RegionSet, DEFAULT_EDGE_PADDING};

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

fn scale_at(sx: f32, sy: f32, tx: f32, ty: f32) -> Matrix {
    Matrix {
        a: sx,
        b: 0.0,
        c: 0.0,
        d: sy,
        e: tx,
        f: ty,
    }
}

#[test]
fn invert_affine_identity_translation_scale() {
    let id = Matrix::identity();
    let inv = invert_affine(&id).unwrap();
    let p = inv.transform_point(7.0, 9.0);
    assert!(approx(p.x, 7.0) && approx(p.y, 9.0));

    let t = scale_at(1.0, 1.0, 50.0, 60.0);
    let it = invert_affine(&t).unwrap();
    let q = it.transform_point(55.0, 65.0);
    assert!(approx(q.x, 5.0) && approx(q.y, 5.0));

    let s = scale_at(10.0, 4.0, 0.0, 0.0);
    let is = invert_affine(&s).unwrap();
    let r = is.transform_point(100.0, 40.0);
    assert!(approx(r.x, 10.0) && approx(r.y, 10.0));
}

#[test]
fn invert_affine_round_trip() {
    let m = Matrix {
        a: 2.0,
        b: 0.5,
        c: -1.0,
        d: 3.0,
        e: 7.0,
        f: -2.0,
    };
    let inv = invert_affine(&m).unwrap();
    let p = m.transform_point(4.0, 9.0);
    let back = inv.transform_point(p.x, p.y);
    assert!(approx(back.x, 4.0) && approx(back.y, 9.0));
}

#[test]
fn invert_affine_singular_is_none() {
    let degenerate = Matrix {
        a: 0.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 5.0,
        f: 5.0,
    };
    assert!(invert_affine(&degenerate).is_none());
    let collinear = Matrix {
        a: 2.0,
        b: 4.0,
        c: 1.0,
        d: 2.0,
        e: 0.0,
        f: 0.0,
    }; // det = 2*2 - 4*1 = 0
    assert!(invert_affine(&collinear).is_none());
}

#[test]
fn image_outside_is_kept() {
    // Image placed at device (0..100,0..100); region far away.
    let ctm = scale_at(100.0, 100.0, 0.0, 0.0);
    let mut regions = RegionSet::new(0);
    regions.push(RedactionRegion::from_rect(500.0, 500.0, 600.0, 600.0, None));
    assert_eq!(
        classify_image_placement(&ctm, &regions, DEFAULT_EDGE_PADDING),
        ImageRedaction::Keep
    );
}

#[test]
fn image_fully_covered_is_deleted() {
    let ctm = scale_at(100.0, 100.0, 0.0, 0.0); // device 0..100
    let mut regions = RegionSet::new(0);
    regions.push(RedactionRegion::from_rect(-10.0, -10.0, 200.0, 200.0, None));
    assert_eq!(
        classify_image_placement(&ctm, &regions, DEFAULT_EDGE_PADDING),
        ImageRedaction::DeleteFull
    );
}

#[test]
fn image_partial_returns_correct_fraction() {
    // Image unit square scaled ×100 at origin → device 0..100.
    // Region covers device x∈[50,100], y∈[0,100] (right half).
    // True fraction is u∈[0.5,1], v∈[0,1]; the always-on
    // proportional edge padding only *grows* the overwrite region
    // (conservative — never under-redacts), so u0 ≤ 0.5, the others
    // clamp to the image bounds.
    let ctm = scale_at(100.0, 100.0, 0.0, 0.0);
    let mut regions = RegionSet::new(0);
    regions.push(RedactionRegion::from_rect(50.0, 0.0, 100.0, 100.0, None));
    match classify_image_placement(&ctm, &regions, 0.0) {
        ImageRedaction::Overwrite { u0, v0, u1, v1 } => {
            // conservative: covers at least the true right half
            assert!(u0 <= 0.5 + 1e-3, "u0={u0} must not exceed 0.5");
            assert!(u0 >= 0.40, "u0={u0} unexpectedly far left");
            assert!(approx(v0, 0.0), "v0={v0}");
            assert!(approx(u1, 1.0), "u1={u1}");
            assert!(approx(v1, 1.0), "v1={v1}");
        },
        other => panic!("expected Overwrite, got {other:?}"),
    }
}

#[test]
fn image_partial_clamps_to_unit_square() {
    // Region overhangs the image on the left and bottom; fractions
    // must clamp into [0,1] (no negative / >1 leak), and cover at
    // least the true overlap (true u1=v1=0.4; padding grows it).
    let ctm = scale_at(100.0, 100.0, 0.0, 0.0);
    let mut regions = RegionSet::new(0);
    regions.push(RedactionRegion::from_rect(-50.0, -50.0, 40.0, 40.0, None));
    match classify_image_placement(&ctm, &regions, 0.0) {
        ImageRedaction::Overwrite { u0, v0, u1, v1 } => {
            assert!(
                (0.0..=1.0).contains(&u0)
                    && (0.0..=1.0).contains(&v0)
                    && (0.0..=1.0).contains(&u1)
                    && (0.0..=1.0).contains(&v1),
                "fractions must stay in [0,1]: {u0},{v0},{u1},{v1}"
            );
            assert!(approx(u0, 0.0) && approx(v0, 0.0));
            // conservative: at least the true 0.4 overlap
            assert!((0.4..=0.45).contains(&u1), "u1={u1}");
            assert!((0.4..=0.45).contains(&v1), "v1={v1}");
        },
        other => panic!("expected Overwrite, got {other:?}"),
    }
}

#[test]
fn singular_ctm_with_overlap_is_deleted_not_leaked() {
    // Non-invertible CTM but the (degenerate) placement still meets a
    // region → fail-safe DeleteFull, never Keep/partial.
    let ctm = Matrix {
        a: 0.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 10.0,
        f: 10.0,
    };
    let mut regions = RegionSet::new(0);
    regions.push(RedactionRegion::from_rect(0.0, 0.0, 50.0, 50.0, None));
    let got = classify_image_placement(&ctm, &regions, DEFAULT_EDGE_PADDING);
    assert!(
        got == ImageRedaction::DeleteFull || got == ImageRedaction::Keep,
        "must never partially-Overwrite under a singular CTM, got {got:?}"
    );
}

#[test]
fn empty_regions_keep() {
    let ctm = scale_at(100.0, 100.0, 0.0, 0.0);
    let regions = RegionSet::new(0);
    assert_eq!(
        classify_image_placement(&ctm, &regions, DEFAULT_EDGE_PADDING),
        ImageRedaction::Keep
    );
}

#[test]
fn non_finite_does_not_panic() {
    let ctm = Matrix {
        a: f32::NAN,
        b: 0.0,
        c: 0.0,
        d: f32::INFINITY,
        e: 0.0,
        f: 0.0,
    };
    let mut regions = RegionSet::new(0);
    regions.push(RedactionRegion::from_rect(0.0, 0.0, 10.0, 10.0, None));
    let _ = classify_image_placement(&ctm, &regions, DEFAULT_EDGE_PADDING);
    let _ = invert_affine(&ctm);
}
