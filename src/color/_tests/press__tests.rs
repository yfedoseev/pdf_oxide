use super::*;

#[test]
fn test_lab_and_xyz_round_trip_and_d50_white_is_l100() {
    assert!(xyz_to_lab(D50)
        .iter()
        .zip([100.0, 0.0, 0.0])
        .all(|(a, b)| (a - b).abs() < 1e-9));
    assert!(xyz_to_lab([0.0; 3]).iter().all(|v| v.abs() < 1e-9));
    for l in [0.5, 10.0, 50.0, 99.0] {
        for a in [-60.0, 0.0, 40.0] {
            let back = xyz_to_lab(lab_to_xyz([l, a, -a / 2.0]));
            assert!((back[0] - l).abs() < 1e-6 && (back[1] - a).abs() < 1e-6, "{back:?}");
        }
    }
}

#[test]
fn test_parametric_curves_give_their_formulas() {
    let g = Curve::Parametric(0, [2.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert!((g.eval(0.5) - 0.5f64.powf(2.2)).abs() < 1e-12);
    // IEC 61966-2-1 as a type 3 curve.
    let srgb = Curve::Parametric(
        3,
        [
            2.4,
            1.0 / 1.055,
            0.055 / 1.055,
            1.0 / 12.92,
            0.040_45,
            0.0,
            0.0,
        ],
    );
    assert!((srgb.eval(0.02) - 0.02 / 12.92).abs() < 1e-12);
    assert!((srgb.eval(0.5) - ((0.5 + 0.055) / 1.055f64).powf(2.4)).abs() < 1e-12);
    let t = Curve::Table(vec![0.0, 0.25, 1.0]);
    assert!((t.eval(0.25) - 0.125).abs() < 1e-12);
}

/// A table sampled from `f` at `points` per side of `inputs` inputs.
fn sampled(inputs: usize, points: usize, f: impl Fn(&[f64]) -> Vec<f64>) -> Clut {
    let grid = vec![points; inputs];
    let mut values = Vec::new();
    let total = points.pow(inputs as u32);
    let mut outputs = 0;
    for flat in 0..total {
        let mut rest = flat;
        let mut x = vec![0.0; inputs];
        for i in (0..inputs).rev() {
            x[i] = (rest % points) as f64 / (points - 1) as f64;
            rest /= points;
        }
        let v = f(&x);
        outputs = v.len();
        values.extend(v.iter().map(|&x| x as f32));
    }
    Clut::new(grid, outputs, values).unwrap()
}

#[test]
fn test_interpolation_is_exact_on_a_linear_table_and_at_its_nodes() {
    // Exact up to the tables' f32 storage.
    let lin3 = |x: &[f64]| vec![0.2 * x[0] + 0.5 * x[1] + 0.3 * x[2], 1.0 - x[1], x[2] * 0.5];
    let c3 = sampled(3, 5, lin3);
    let lin4 = |x: &[f64]| {
        vec![
            0.1 * x[0] + 0.2 * x[1] + 0.3 * x[2] + 0.4 * x[3],
            x[0],
            1.0 - x[3],
        ]
    };
    let c4 = sampled(4, 4, lin4);
    let mut out = [0.0; 15];
    for p in [
        [0.13, 0.77, 0.42, 0.9],
        [0.5, 0.5, 0.5, 0.5],
        [0.99, 0.01, 0.33, 0.0],
        [0.25, 0.5, 0.75, 1.0],
    ] {
        c3.eval(&p[..3], &mut out);
        let want = lin3(&p[..3]);
        assert!(out.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "{p:?}");
        c4.eval(&p, &mut out);
        let want = lin4(&p);
        assert!(out.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "{p:?}");
    }
    // A table of no linear form reproduces its nodes.
    let curved = sampled(3, 3, |x| vec![x[0] * x[1] * x[2], x[0] * x[0], (x[1] - x[2]).abs()]);
    c3.eval(&[0.5, 0.5, 0.5], &mut out);
    curved.eval(&[0.5, 1.0, 0.0], &mut out);
    assert!(
        (out[0] - 0.0).abs() < 1e-6 && (out[1] - 0.25).abs() < 1e-6 && (out[2] - 1.0).abs() < 1e-6
    );
}

#[test]
fn test_tetrahedral_interpolation_is_continuous_across_faces() {
    let c = sampled(3, 3, |x| vec![x[0] * x[1] + x[2] * x[2]]);
    let mut a = [0.0; 15];
    let mut b = [0.0; 15];
    for t in [0.1, 0.3, 0.45] {
        // On the face x = y two tetrahedra meet.
        c.eval(&[t + 1e-9, t, 0.2], &mut a);
        c.eval(&[t, t + 1e-9, 0.2], &mut b);
        assert!((a[0] - b[0]).abs() < 1e-6);
    }
}

#[test]
fn test_black_point_compensation_maps_black_to_black_and_keeps_white() {
    let j = Join::black_points([0.02, 0.021, 0.017], [0.004, 0.0042, 0.0035]);
    let black = j.apply([0.02, 0.021, 0.017]);
    assert!(black
        .iter()
        .zip([0.004, 0.0042, 0.0035])
        .all(|(a, b)| (a - b).abs() < 1e-12));
    assert!(j
        .apply(D50)
        .iter()
        .zip(D50)
        .all(|(a, b)| (a - b).abs() < 1e-12));
}

#[test]
fn test_a_malformed_profile_is_refused_not_guessed() {
    assert!(PressProfile::parse(&[0u8; 64]).is_err());
    let mut header = vec![0u8; 132];
    header[0..4].copy_from_slice(&132u32.to_be_bytes());
    header[16..20].copy_from_slice(b"CMYK");
    header[20..24].copy_from_slice(b"Lab ");
    header[36..40].copy_from_slice(b"acsp");
    // No tags at all: no A2B0.
    assert!(PressProfile::parse(&header).is_err());
    // A tag that points past the end.
    let mut tagged = header.clone();
    tagged[128..132].copy_from_slice(&1u32.to_be_bytes());
    tagged.extend_from_slice(b"A2B0");
    tagged.extend_from_slice(&1000u32.to_be_bytes());
    tagged.extend_from_slice(&100u32.to_be_bytes());
    let size = tagged.len() as u32;
    tagged[0..4].copy_from_slice(&size.to_be_bytes());
    assert!(PressProfile::parse(&tagged).unwrap_err().0.contains("past"));
    // A grid of one point along an input.
    assert!(Clut::new(vec![1, 2, 2], 3, vec![0.0; 12]).is_err());
    // Five inputs.
    assert!(Clut::new(vec![2; 5], 3, vec![0.0; 96]).is_err());
}

fn curv_identity() -> Vec<u8> {
    let mut c = b"curv".to_vec();
    c.extend_from_slice(&[0; 4]);
    c.extend_from_slice(&0u32.to_be_bytes());
    c
}

fn s15(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

/// An `mAB ` table of three inputs and outputs: identity curves on each
/// side, an identity grid, and a matrix adding `offset`.
fn m_ab(offset: f64) -> Vec<u8> {
    let mut t = b"mAB ".to_vec();
    t.extend_from_slice(&[0; 4]);
    t.extend_from_slice(&[3, 3, 0, 0]);
    let header = 32;
    let curves: Vec<u8> = (0..3).flat_map(|_| curv_identity()).collect();
    let mut matrix = Vec::new();
    for (i, v) in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        .iter()
        .enumerate()
    {
        let _ = i;
        matrix.extend_from_slice(&s15(*v));
    }
    for _ in 0..3 {
        matrix.extend_from_slice(&s15(offset));
    }
    let mut clut = vec![2u8, 2, 2];
    clut.resize(16, 0);
    clut.extend_from_slice(&[2, 0, 0, 0]);
    for flat in 0..8u32 {
        for k in (0..3).rev() {
            let bit = (flat >> k) & 1;
            clut.extend_from_slice(&((bit * 65535) as u16).to_be_bytes());
        }
    }
    let b_off = header;
    let m_off = b_off + curves.len();
    let c_off = m_off + curves.len();
    let clut_off = c_off + matrix.len();
    let a_off = clut_off + clut.len();
    for o in [b_off, m_off, c_off, clut_off, a_off] {
        t.extend_from_slice(&(o as u32).to_be_bytes());
    }
    t.extend_from_slice(&curves);
    t.extend_from_slice(&curves);
    t.extend_from_slice(&matrix);
    t.extend_from_slice(&clut);
    t.extend_from_slice(&curves);
    t
}

#[test]
fn test_an_a_to_b_table_runs_its_elements_in_order_and_adds_the_matrix_offset() {
    let lut = Lut::read(&m_ab(0.1), 0, true, false).expect("an mAB table");
    assert_eq!((lut.inputs, lut.outputs, lut.encoding), (3, 3, Encoding::Full));
    let out = lut.eval(&[0.2, 0.4, 0.6]);
    for (got, want) in out.iter().zip([0.3, 0.5, 0.7]) {
        assert!((got - want).abs() < 1e-4, "{:?}", &out[..3]);
    }
    // The same bytes are no B-to-A table, and a table whose element
    // lies past the end is refused.
    assert!(Lut::read(&m_ab(0.1), 0, false, false).is_err());
    let mut cut = m_ab(0.1);
    cut[24..28].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(Lut::read(&cut, 0, true, false).is_err());
}

#[test]
fn test_a_lut8_table_reads_with_the_full_lab_encoding() {
    // Three inputs, three outputs, a 2-point identity grid.
    let mut t = b"mft1".to_vec();
    t.extend_from_slice(&[0; 4]);
    t.extend_from_slice(&[3, 3, 2, 0]);
    for v in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] {
        t.extend_from_slice(&s15(v));
    }
    for _ in 0..3 {
        t.extend((0..=255u8).collect::<Vec<_>>());
    }
    for flat in 0..8u32 {
        for k in (0..3).rev() {
            t.push((((flat >> k) & 1) * 255) as u8);
        }
    }
    for _ in 0..3 {
        t.extend((0..=255u8).collect::<Vec<_>>());
    }
    let lut = Lut::read(&t, 0, true, false).expect("an mft1 table");
    assert_eq!(lut.encoding, Encoding::Full);
    let out = lut.eval(&[0.25, 0.5, 0.75]);
    for (got, want) in out.iter().zip([0.25, 0.5, 0.75]) {
        assert!((got - want).abs() < 0.01, "{:?}", &out[..3]);
    }
    // Full encoding: 0.5 is L* 50 and a* −0.5.
    let lab = xyz_to_lab(decode_pcs(Pcs::Lab, Encoding::Full, [0.5, 0.5, 0.5]));
    assert!((lab[0] - 50.0).abs() < 1e-6 && (lab[1] + 0.5).abs() < 1e-6, "{lab:?}");
    // The legacy 16-bit encoding puts L* 100 at 0xFF00.
    let white = xyz_to_lab(decode_pcs(Pcs::Lab, Encoding::Legacy16, [65280.0 / 65535.0, 0.5, 0.5]));
    assert!((white[0] - 100.0).abs() < 1e-6, "{white:?}");
}

#[test]
fn test_an_intent_without_tables_of_its_own_has_no_black_to_compensate() {
    let bytes = super::press_profiles::printer(0.85, 0.12, 0.15);
    let v2 = PressProfile::parse(&bytes).expect("a printer profile");
    // Saturation converts through tag 0, yet has no black of its own.
    assert_eq!(v2.black_as_destination(RenderingIntent::Saturation), [0.0; 3]);
    assert_eq!(v2.black_as_source(RenderingIntent::Saturation), [0.0; 3]);
    // The intents with tables of their own keep their measured black.
    for intent in [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
    ] {
        assert!(v2.black_as_destination(intent)[1] > 0.0, "{intent:?}");
        assert!(v2.black_as_source(intent)[1] > 0.0, "{intent:?}");
    }
    // A v4 profile's saturation black is the fixed reference black.
    let mut v4 = bytes;
    v4[8..12].copy_from_slice(&0x0420_0000u32.to_be_bytes());
    let v4 = PressProfile::parse(&v4).expect("a v4 printer profile");
    assert_eq!(v4.black_as_destination(RenderingIntent::Saturation), PERCEPTUAL_BLACK);
}

#[test]
fn test_a_lab_indexed_output_table_interpolates_trilinearly() {
    // A 2-point grid whose only non-zero corner is (1, 1, 0): at
    // (0.5, 0.5, 0.5) trilinear weighs it 1/8; the tetrahedron of that
    // point (all fractions equal) runs 000 to 100 to 110 to 111 and
    // weighs it by the gap between the second and third fractions, 0.
    let mut values = vec![0.0f32; 8];
    values[6] = 1.0;
    let mut clut = Clut::new(vec![2, 2, 2], 1, values).unwrap();
    let mut out = [0.0; 15];
    clut.eval(&[0.5, 0.5, 0.5], &mut out);
    assert!(out[0].abs() < 1e-9, "{}", out[0]);
    clut.trilinear = true;
    clut.eval(&[0.5, 0.5, 0.5], &mut out);
    assert!((out[0] - 0.125).abs() < 1e-9, "{}", out[0]);
    // Read from a profile: the Lab-indexed output tables are trilinear,
    // the device-indexed input tables not.
    let p = PressProfile::parse(&super::press_profiles::printer(0.85, 0.12, 0.15)).unwrap();
    let cluts = |l: &Lut| -> Vec<bool> {
        l.stages
            .iter()
            .filter_map(|s| match s {
                Stage::Clut(c) => Some(c.trilinear),
                _ => None,
            })
            .collect()
    };
    assert_eq!(cluts(p.b2a(RenderingIntent::Perceptual).unwrap()), [true]);
    assert_eq!(cluts(p.a2b(RenderingIntent::Perceptual)), [false]);
}

#[test]
fn test_srgb_white_is_d50_and_black_is_zero() {
    let w = srgb_to_xyz([1.0; 3]);
    assert!(w.iter().zip(D50).all(|(a, b)| (a - b).abs() < 1e-3), "{w:?}");
    assert_eq!(srgb_to_xyz([0.0; 3]), [0.0; 3]);
}
