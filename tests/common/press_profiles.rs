//! Synthetic CMYK printer profiles for the press colour-transform tests:
//! ICC v2, `prtr`, L*a*b* connection space, `lut16Type` tables both ways.

/// The L*a*b* a printer of ink `strength` and darkest reflectance
/// `floor` prints for CMYK, and its perceptual rendering, whose
/// lightness is pressed towards the middle by `squash`.
pub fn print(cmyk: [f64; 4], strength: f64, floor: f64, squash: f64) -> [f64; 3] {
    let [c, m, y, k] = cmyk;
    let refl = |ink: f64| {
        let r = (1.0 - strength * ink) * (1.0 - strength * k);
        floor + (1.0 - floor) * r.clamp(0.0, 1.0)
    };
    let lab = rgb_to_lab([refl(c), refl(m), refl(y)]);
    [lab[0] * (1.0 - squash) + 50.0 * squash, lab[1], lab[2]]
}

/// CMYK for an L*a*b*, inverting [`print`]: black carries the lightest
/// channel's share of the darkening, the inks the rest.
pub fn separate(lab: [f64; 3], strength: f64, floor: f64, squash: f64) -> [f64; 4] {
    let lab = [(lab[0] - 50.0 * squash) / (1.0 - squash), lab[1], lab[2]];
    let rgb = lab_to_rgb(lab);
    // Reflectance each channel needs, as a fraction of the paper's range.
    let r = rgb.map(|v| ((v - floor) / (1.0 - floor)).clamp(0.0, 1.0));
    let lightest = r.iter().cloned().fold(0.0, f64::max);
    // (1 − s·c)(1 − s·k) = r: black takes the square root of the lightest
    // channel's reflectance, each ink what is left of its own.
    let k = ((1.0 - lightest.sqrt()) / strength).clamp(0.0, 1.0);
    let under_k = (1.0 - strength * k).max(1e-6);
    let cmy = r.map(|v| ((1.0 - v / under_k) / strength).clamp(0.0, 1.0));
    [cmy[0], cmy[1], cmy[2], k]
}

const D50: [f64; 3] = [0.9642, 1.0, 0.8249];

fn f(t: f64) -> f64 {
    if t > (6.0f64 / 29.0).powi(3) {
        t.cbrt()
    } else {
        t / (3.0 * (6.0f64 / 29.0).powi(2)) + 4.0 / 29.0
    }
}

fn finv(t: f64) -> f64 {
    if t > 6.0 / 29.0 {
        t * t * t
    } else {
        3.0 * (6.0f64 / 29.0).powi(2) * (t - 4.0 / 29.0)
    }
}

/// A linear "RGB" of D50-white primaries, as L*a*b*.
fn rgb_to_lab(rgb: [f64; 3]) -> [f64; 3] {
    let xyz = [
        (0.4 * rgb[0] + 0.35 * rgb[1] + 0.25 * rgb[2]) * D50[0],
        0.25 * rgb[0] + 0.6 * rgb[1] + 0.15 * rgb[2],
        (0.05 * rgb[0] + 0.15 * rgb[1] + 0.8 * rgb[2]) * D50[2],
    ];
    let fx = [f(xyz[0] / D50[0]), f(xyz[1]), f(xyz[2] / D50[2])];
    [
        116.0 * fx[1] - 16.0,
        500.0 * (fx[0] - fx[1]),
        200.0 * (fx[1] - fx[2]),
    ]
}

fn lab_to_rgb(lab: [f64; 3]) -> [f64; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let x = finv(fy + lab[1] / 500.0);
    let y = finv(fy);
    let z = finv(fy - lab[2] / 200.0);
    // Inverse of the primaries above (x, z already relative to white).
    let m = [[0.4, 0.35, 0.25], [0.25, 0.6, 0.15], [0.05, 0.15, 0.8]];
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        (m[c1][r1] * m[c2][r2] - m[c1][r2] * m[c2][r1]) / det
    };
    [0, 1, 2].map(|i| (inv(i, 0) * x + inv(i, 1) * y + inv(i, 2) * z).clamp(0.0, 1.0))
}

fn u16be(v: f64) -> [u8; 2] {
    ((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes()
}

/// `lut16Type` L*a*b* encoding: 0xFF00 is L* 100.
fn enc_lab(lab: [f64; 3]) -> [f64; 3] {
    let s = 65280.0 / 65535.0;
    [
        lab[0] / 100.0 * s,
        (lab[1] + 128.0) / 255.0 * s,
        (lab[2] + 128.0) / 255.0 * s,
    ]
}

fn dec_lab(v: [f64; 3]) -> [f64; 3] {
    let s = 65535.0 / 65280.0;
    [
        v[0] * s * 100.0,
        v[1] * s * 255.0 - 128.0,
        v[2] * s * 255.0 - 128.0,
    ]
}

/// A `lut16Type` table of `inputs` → `outputs` at `grid` points per side,
/// identity curves, filled by `node`.
fn lut16(inputs: usize, outputs: usize, grid: usize, node: impl Fn(&[f64]) -> Vec<f64>) -> Vec<u8> {
    let mut t = b"mft2".to_vec();
    t.extend_from_slice(&[0; 4]);
    t.extend_from_slice(&[inputs as u8, outputs as u8, grid as u8, 0]);
    for i in 0..9 {
        let v: i32 = if i % 4 == 0 { 65536 } else { 0 };
        t.extend_from_slice(&v.to_be_bytes());
    }
    t.extend_from_slice(&2u16.to_be_bytes());
    t.extend_from_slice(&2u16.to_be_bytes());
    for _ in 0..inputs {
        t.extend_from_slice(&[0, 0, 0xFF, 0xFF]);
    }
    for flat in 0..grid.pow(inputs as u32) {
        let mut rest = flat;
        let mut x = vec![0.0; inputs];
        for i in (0..inputs).rev() {
            x[i] = (rest % grid) as f64 / (grid - 1) as f64;
            rest /= grid;
        }
        for v in node(&x) {
            t.extend_from_slice(&u16be(v));
        }
    }
    for _ in 0..outputs {
        t.extend_from_slice(&[0, 0, 0xFF, 0xFF]);
    }
    while !t.len().is_multiple_of(4) {
        t.push(0);
    }
    t
}

/// A printer of ink `strength` and black reflectance `floor`; its
/// perceptual tables (tag 0) press lightness by `squash`, its
/// colorimetric ones (tag 1) do not, and it has no saturation tables.
pub fn printer(strength: f64, floor: f64, squash: f64) -> Vec<u8> {
    let a2b = |sq: f64| {
        lut16(4, 3, 9, |x| {
            enc_lab(print([x[0], x[1], x[2], x[3]], strength, floor, sq)).to_vec()
        })
    };
    let b2a = |sq: f64| {
        lut16(3, 4, 17, |x| {
            separate(dec_lab([x[0], x[1], x[2]]), strength, floor, sq).to_vec()
        })
    };
    let mut wtpt = b"XYZ ".to_vec();
    wtpt.extend_from_slice(&[0; 4]);
    for v in D50 {
        wtpt.extend_from_slice(&((v * 65536.0).round() as i32).to_be_bytes());
    }
    let tags: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"wtpt", wtpt),
        (b"A2B0", a2b(squash)),
        (b"A2B1", a2b(0.0)),
        (b"B2A0", b2a(squash)),
        (b"B2A1", b2a(0.0)),
    ];
    let mut out = vec![0u8; 128];
    out[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    out[12..16].copy_from_slice(b"prtr");
    out[16..20].copy_from_slice(b"CMYK");
    out[20..24].copy_from_slice(b"Lab ");
    out[36..40].copy_from_slice(b"acsp");
    out[68..80].copy_from_slice(&[
        0x00, 0x00, 0xF6, 0xD6, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0xD3, 0x2D,
    ]);
    out.extend_from_slice(&(tags.len() as u32).to_be_bytes());
    let mut offset = 128 + 4 + 12 * tags.len();
    let mut bodies = Vec::new();
    for (name, body) in &tags {
        out.extend_from_slice(*name);
        out.extend_from_slice(&(offset as u32).to_be_bytes());
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        offset += body.len();
        bodies.extend_from_slice(body);
    }
    out.extend_from_slice(&bodies);
    let size = out.len() as u32;
    out[0..4].copy_from_slice(&size.to_be_bytes());
    out
}
