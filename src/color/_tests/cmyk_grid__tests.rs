use super::*;

/// A CMYK printer profile whose `A2B0` is a lookup table of `points`
/// points per side, `wide` for 16-bit entries, mapping each colour to
/// the connection-space colour `pcs` gives it; input and output
/// curves of `curve_entries` entries bend each channel by `bend`.
pub(crate) fn lut_profile(
    wide: bool,
    lab: bool,
    points: usize,
    curve_entries: usize,
    bend: f32,
    pcs: impl Fn([f32; 4]) -> [f32; 3],
) -> Vec<u8> {
    encoded_lut_profile(wide, lab, points, curve_entries, bend, pcs, wide && lab)
}

/// [`lut_profile`] with its output in the legacy 16-bit L*a*b*
/// encoding when `legacy`, as ICC.1 writes a 16-bit L*a*b* table, or
/// across the full 16-bit range when not: the encoding a CMM that does
/// not read the legacy one takes, so the two describe the same colours
/// to the grid and to that CMM.
fn encoded_lut_profile(
    wide: bool,
    lab: bool,
    points: usize,
    curve_entries: usize,
    bend: f32,
    pcs: impl Fn([f32; 4]) -> [f32; 3],
    legacy: bool,
) -> Vec<u8> {
    let put_output = |out: &mut Vec<u8>, v: f32| {
        let top = if legacy { 65280.0 } else { 65535.0 };
        out.extend_from_slice(&((v.clamp(0.0, 1.0) * top).round() as u16).to_be_bytes());
    };
    let put = |out: &mut Vec<u8>, v: f32| {
        let v = v.clamp(0.0, 1.0);
        if wide {
            out.extend_from_slice(&((v * 65535.0).round() as u16).to_be_bytes());
        } else {
            out.push((v * 255.0).round() as u8);
        }
    };
    let entries = if wide { curve_entries } else { 256 };
    let mut lut = if wide {
        b"mft2".to_vec()
    } else {
        b"mft1".to_vec()
    };
    lut.extend_from_slice(&[0; 4]);
    lut.extend_from_slice(&[4, 3, points as u8, 0]);
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
        lut.extend_from_slice(&v.to_be_bytes());
    }
    if wide {
        lut.extend_from_slice(&(entries as u16).to_be_bytes());
        lut.extend_from_slice(&(entries as u16).to_be_bytes());
    }
    for _ in 0..4 {
        for i in 0..entries {
            put(&mut lut, (i as f32 / (entries - 1) as f32).powf(bend));
        }
    }
    let step = (points - 1) as f32;
    for n in 0..points.pow(4) {
        let idx = [
            n / points.pow(3),
            n / points.pow(2) % points,
            n / points % points,
            n % points,
        ];
        for v in pcs(idx.map(|i| i as f32 / step)) {
            put(&mut lut, v);
        }
    }
    for _ in 0..3 {
        for i in 0..entries {
            let v = (i as f32 / (entries - 1) as f32).powf(1.0 / bend);
            if wide {
                put_output(&mut lut, v);
            } else {
                put(&mut lut, v);
            }
        }
    }
    let mut profile = vec![0u8; 128];
    let total = 128 + 4 + 12 + lut.len() as u32;
    profile[0..4].copy_from_slice(&total.to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(b"CMYK");
    profile[20..24].copy_from_slice(if lab { b"Lab " } else { b"XYZ " });
    profile[36..40].copy_from_slice(b"acsp");
    profile[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
    profile[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    profile[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());
    profile.extend_from_slice(&1u32.to_be_bytes());
    profile.extend_from_slice(b"A2B0");
    profile.extend_from_slice(&144u32.to_be_bytes());
    profile.extend_from_slice(&(lut.len() as u32).to_be_bytes());
    profile.extend_from_slice(&lut);
    profile
}

/// A press-like CMYK → L*a*b*: inks darken and tint the paper, black
/// darkens all three, in the table encoding.
pub(crate) fn press_lab(c: [f32; 4]) -> [f32; 3] {
    let [cy, ma, ye, k] = c;
    let l = (1.0 - 0.55 * cy - 0.6 * ma - 0.1 * ye) * (1.0 - 0.9 * k);
    let a = -0.35 * cy + 0.55 * ma - 0.05 * ye;
    let b = -0.45 * cy - 0.05 * ma + 0.75 * ye;
    [
        l.clamp(0.0, 1.0),
        (a * 100.0 + 128.0) / 255.0,
        (b * 100.0 + 128.0) / 255.0,
    ]
}

/// The same press as XYZ (u1Fixed15 table encoding).
pub(crate) fn press_xyz(c: [f32; 4]) -> [f32; 3] {
    let [cy, ma, ye, k] = c;
    let r = (1.0 - cy) * (1.0 - k);
    let g = (1.0 - ma) * (1.0 - k);
    let b = (1.0 - ye) * (1.0 - k);
    let x = 0.4361 * r + 0.3851 * g + 0.1431 * b;
    let y = 0.2225 * r + 0.7169 * g + 0.0606 * b;
    let z = 0.0139 * r + 0.0971 * g + 0.7141 * b;
    [x, y, z].map(|v| v * 32768.0 / 65535.0)
}

/// Colours spread over the whole CMYK cube: every corner and edge
/// midpoint of the grid's cells somewhere, and an even scatter.
fn sample_colours() -> Vec<[u8; 4]> {
    let mut out = Vec::new();
    let levels = [
        0u8, 1, 15, 16, 17, 64, 100, 127, 128, 200, 239, 240, 254, 255,
    ];
    for &c in &levels {
        for &m in &levels {
            for &y in &levels {
                for &k in &[0u8, 16, 128, 191, 255] {
                    out.push([c, m, y, k]);
                }
            }
        }
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    for _ in 0..20_000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out.push(seed.to_le_bytes()[..4].try_into().unwrap());
    }
    out
}

/// The CMM's own conversion of `colours`, through its full table.
fn cmm(profile: &[u8], colours: &[[u8; 4]]) -> Vec<[u8; 3]> {
    let src = qcms::Profile::new_from_slice(profile, false).expect("the CMM reads it");
    let dst = qcms::Profile::new_sRGB();
    let t = qcms::Transform::new_to(
        &src,
        &dst,
        qcms::DataType::CMYK,
        qcms::DataType::RGB8,
        qcms::Intent::RelativeColorimetric,
    )
    .expect("the CMM builds it");
    colours
        .iter()
        .map(|c| {
            let mut out = [0u8; 3];
            t.convert(c, &mut out);
            out
        })
        .collect()
}

/// The grid on `profile` against the CMM on `cmm_profile`, the same
/// colours in the encoding the CMM reads.
fn assert_within_one_level(profile: &[u8], cmm_profile: &[u8]) {
    let colours = sample_colours();
    let grid = CmykGrid::new(
        CmykLut::parse(profile, RenderingIntent::RelativeColorimetric).expect("a lookup table"),
    );
    let expected = cmm(cmm_profile, &colours);
    // Rounding differs at a level boundary now and then: no more than
    // 3% of the channels may come out one level off.
    let mut off_by_one = 0;
    for (c, want) in colours.iter().zip(&expected) {
        let got = grid.convert(*c);
        for ch in 0..3 {
            let d = (i16::from(got[ch]) - i16::from(want[ch])).abs();
            assert!(d <= 1, "{c:?}: {got:?} against the CMM's {want:?}");
            off_by_one += usize::from(d == 1);
        }
    }
    assert!(
        off_by_one * 100 <= colours.len() * 3 * 3,
        "{off_by_one} channels of {} one level off",
        colours.len() * 3
    );
}

/// A 16-bit L*a*b* table is read in the legacy encoding: its paper,
/// written at 0xFF00 and 0x8000 as ICC.1 writes L* 100 and a* b* 0, is
/// white; read across the full range it was a level or two off white.
#[test]
fn test_a_16_bit_lab_tables_paper_is_white() {
    let grid = CmykGrid::new(
        CmykLut::parse(
            &lut_profile(true, true, 9, 256, 1.0, press_lab),
            RenderingIntent::RelativeColorimetric,
        )
        .expect("a lookup table"),
    );
    assert_eq!(grid.convert([0, 0, 0, 0]), [255, 255, 255]);
}

#[test]
fn test_a_16_bit_lab_table_converts_as_the_cmm_does() {
    assert_within_one_level(
        &lut_profile(true, true, 9, 1024, 1.4, press_lab),
        &encoded_lut_profile(true, true, 9, 1024, 1.4, press_lab, false),
    );
}

#[test]
fn test_an_8_bit_lab_table_converts_as_the_cmm_does() {
    let profile = lut_profile(false, true, 5, 256, 0.8, press_lab);
    assert_within_one_level(&profile, &profile);
}

#[test]
fn test_a_16_bit_xyz_table_converts_as_the_cmm_does() {
    let profile = lut_profile(true, false, 11, 64, 1.0, press_xyz);
    assert_within_one_level(&profile, &profile);
}

#[test]
fn test_a_table_as_fine_as_the_grid_converts_as_the_cmm_does() {
    assert_within_one_level(
        &lut_profile(true, true, 17, 4096, 1.2, press_lab),
        &encoded_lut_profile(true, true, 17, 4096, 1.2, press_lab, false),
    );
}

/// One colour evaluates at most the eight grid nodes around it, and a
/// colour asked again evaluates none.
#[test]
fn test_a_colour_evaluates_only_the_nodes_around_it() {
    let grid = CmykGrid::new(
        CmykLut::parse(
            &lut_profile(true, true, 9, 256, 1.0, press_lab),
            RenderingIntent::RelativeColorimetric,
        )
        .unwrap(),
    );
    let _ = grid.convert([40, 90, 200, 70]);
    let first = grid.nodes_evaluated();
    assert!((1..=8).contains(&first), "{first} nodes");
    let _ = grid.convert([40, 90, 200, 70]);
    assert_eq!(grid.nodes_evaluated(), first);
    // A colour on the grid needs its own node in each K slice.
    let on_grid = CmykGrid::new(
        CmykLut::parse(
            &lut_profile(true, true, 9, 256, 1.0, press_lab),
            RenderingIntent::RelativeColorimetric,
        )
        .unwrap(),
    );
    let _ = on_grid.convert([0, 0, 0, 0]);
    assert_eq!(on_grid.nodes_evaluated(), 1);
}

/// A profile holding `A2B0` from `perceptual` and, when given, `A2B1`
/// from `colorimetric`: two 16-bit L*a*b* tables of nine points.
fn two_table_profile(
    perceptual: impl Fn([f32; 4]) -> [f32; 3],
    colorimetric: Option<&dyn Fn([f32; 4]) -> [f32; 3]>,
) -> Vec<u8> {
    let table = |profile: Vec<u8>| profile[144..].to_vec();
    let mut tables = vec![(b"A2B0", table(lut_profile(true, true, 9, 256, 1.0, perceptual)))];
    if let Some(c) = colorimetric {
        tables.push((b"A2B1", table(lut_profile(true, true, 9, 256, 1.0, c))));
    }
    let mut profile = lut_profile(true, true, 2, 2, 1.0, |_| [0.0; 3])[..128].to_vec();
    profile.extend_from_slice(&(tables.len() as u32).to_be_bytes());
    let mut at = 132 + 12 * tables.len();
    for (name, data) in &tables {
        profile.extend_from_slice(*name);
        profile.extend_from_slice(&(at as u32).to_be_bytes());
        profile.extend_from_slice(&(data.len() as u32).to_be_bytes());
        at += data.len();
    }
    for (_, data) in &tables {
        profile.extend_from_slice(data);
    }
    let total = profile.len() as u32;
    profile[0..4].copy_from_slice(&total.to_be_bytes());
    profile
}

#[test]
fn test_each_intent_reads_its_own_table_and_falls_back_to_the_perceptual_one() {
    // The perceptual table tints the paper; the colorimetric one keeps
    // it white, as a media-relative table does.
    let tinted = |c: [f32; 4]| {
        let [l, a, b] = press_lab(c);
        [l * 0.97, a - 0.01, b - 0.02]
    };
    let both = two_table_profile(tinted, Some(&press_lab));
    let paper = |profile: &[u8], intent| {
        CmykGrid::new(CmykLut::parse(profile, intent).expect("a lookup table"))
            .convert([0, 0, 0, 0])
    };
    assert_eq!(paper(&both, RenderingIntent::RelativeColorimetric), [255, 255, 255]);
    assert_eq!(paper(&both, RenderingIntent::AbsoluteColorimetric), [255, 255, 255]);
    let perceptual = paper(&both, RenderingIntent::Perceptual);
    assert_ne!(perceptual, [255, 255, 255], "the perceptual table tints the paper");
    // No `A2B2`: saturation reads `A2B0`.
    assert_eq!(paper(&both, RenderingIntent::Saturation), perceptual);
    // No `A2B1`: relative colorimetric reads `A2B0`.
    let one = two_table_profile(tinted, None);
    assert_eq!(paper(&one, RenderingIntent::RelativeColorimetric), perceptual);
}

/// Relative colorimetric reads the colorimetric table with black-point
/// compensation: the press's black, a grey in the table, draws as the
/// display's black, the paper stays white, and a deep ink colour draws
/// deeper than the table's own value.
#[test]
fn test_relative_colorimetric_maps_the_press_black_to_black() {
    // A press whose full inks reach only L* 20.
    let press = |c: [f32; 4]| {
        let [l, a, b] = press_lab(c);
        [0.2 + 0.8 * l, a, b]
    };
    let profile = two_table_profile(press, Some(&press));
    let lut = CmykLut::parse(&profile, RenderingIntent::RelativeColorimetric).expect("a lut");
    let raw_black = xyz_to_srgb(lut.xyz([1.0; 4])).map(|v| (v * 255.0).round() as u8);
    // L* 20 with the press's warm cast: its brightest channel is well
    // above black.
    assert!(
        raw_black.iter().any(|&v| v > 40),
        "the table's black is not black: {raw_black:?}"
    );
    let grid = CmykGrid::new(lut);
    assert!(grid.convert([255; 4]).iter().all(|&v| v <= 1), "full inks draw black");
    assert_eq!(grid.convert([0, 0, 0, 0]), [255, 255, 255], "the paper stays white");
    let lut = CmykLut::parse(&profile, RenderingIntent::RelativeColorimetric).expect("a lut");
    let deep = [255, 172, 12, 0];
    let raw = xyz_to_srgb(lut.xyz(deep.map(|v| f32::from(v) / 255.0)));
    let drawn = CmykGrid::new(lut).convert(deep);
    let sum_raw: f32 = raw.iter().map(|v| v * 255.0).sum();
    let sum_drawn: f32 = drawn.iter().map(|&v| f32::from(v)).sum();
    assert!(sum_drawn < sum_raw, "a deep ink draws deeper: {drawn:?} vs {raw:?}");
    // The perceptual table carries its own mapping and is left as it is.
    let perceptual = CmykLut::parse(&profile, RenderingIntent::Perceptual).expect("a lut");
    assert!(perceptual.black_point.is_none());
}

/// Profiles whose `A2B0` is not a four-input lookup table are left to
/// the CMM: a different connection space, an RGB profile, a profile
/// whose declared size is past its bytes.
#[test]
fn test_only_a_cmyk_lookup_table_is_read() {
    let good = lut_profile(true, true, 3, 16, 1.0, press_lab);
    assert!(CmykLut::parse(&good, RenderingIntent::RelativeColorimetric).is_some());
    let mut rgb = good.clone();
    rgb[16..20].copy_from_slice(b"RGB ");
    assert!(CmykLut::parse(&rgb, RenderingIntent::RelativeColorimetric).is_none());
    let mut pcs = good.clone();
    pcs[20..24].copy_from_slice(b"Luv ");
    assert!(CmykLut::parse(&pcs, RenderingIntent::RelativeColorimetric).is_none());
    let mut mab = good.clone();
    mab[144..148].copy_from_slice(b"mAB ");
    assert!(CmykLut::parse(&mab, RenderingIntent::RelativeColorimetric).is_none());
    assert!(
        CmykLut::parse(&good[..good.len() - 1], RenderingIntent::RelativeColorimetric).is_none()
    );
}
