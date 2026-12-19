//! CMYK → sRGB through a CMYK profile's device-to-connection lookup table
//! for the rendering intent (`A2B0`, `A2B1` or `A2B2`), a grid node at a time.
//!
//! The CMM converts a CMYK colour by interpolating a 17 × 17 × 17 × 17 grid
//! of the profile's colours: tetrahedrally inside the C, M, Y cube of each
//! of the two K slices around the colour, then linearly between the slices.
//! Building that grid evaluates the profile 83,521 times, which on a short
//! document costs more than reading it, while a document's text and
//! vector paint touch only a few colours. Here each node is evaluated the
//! first time a colour needs it (at most eight per colour) and kept, and
//! the colour is interpolated from the nodes the same way, so a colour
//! comes out as the CMM's would, within one 8-bit level.
//!
//! A node is the profile's colour (ICC.1:2010 §10.10, `lut8Type` and
//! `lut16Type`: input curves, the multidimensional table, output curves),
//! read as CIE XYZ or L*a*b* relative to D50 as the profile's connection
//! space says, and taken to sRGB (IEC 61966-2-1) adapted to D50 by the
//! Bradford transform.

use crate::color::RenderingIntent;
use std::sync::OnceLock;

/// Nodes per side of the interpolation grid.
const GRID: usize = 17;

/// A CMYK profile's `A2B0` table: four input curves, a four-dimensional
/// table of three outputs, three output curves, all as fractions of 1.
pub(crate) struct CmykLut {
    input_curves: [Vec<f32>; 4],
    /// Points per side of the profile's own table.
    points: usize,
    /// The table, the first input varying slowest, three values per point.
    table: Vec<f32>,
    output_curves: [Vec<f32>; 3],
    /// Whether the connection space is L*a*b* (else XYZ).
    lab: bool,
    /// Whether the table is a 16-bit one in L*a*b*, read in the legacy
    /// 16-bit encoding (ICC.1, `lut16Type`): L* 100 is 0xFF00, a* and b* 0
    /// are 0x8000, so a value read as a fraction of 0xFFFF is 65280 / 65535
    /// of the 8-bit encoding's, and is scaled by 65535 / 65280 to read it.
    legacy_lab16: bool,
    /// The XYZ of the profile's black, when its colorimetric table is read
    /// for relative colorimetric: black-point compensation maps it to the
    /// output's black (see [`CmykLut::xyz`]).
    black_point: Option<[f32; 3]>,
}

fn be_u16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn be_u32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

impl CmykLut {
    /// The table of a CMYK profile for `intent`, when it is an 8- or 16-bit
    /// lookup table of four inputs and three outputs whose connection
    /// space is XYZ or L*a*b*. `None` for any other profile.
    ///
    /// ICC.1 gives each intent its own device-to-connection table:
    /// `A2B0` perceptual, `A2B1` colorimetric, `A2B2` saturation, and a
    /// profile that lacks the one an intent asks for is read through
    /// `A2B0`. The colorimetric table is media-relative: the paper the
    /// profile describes is the connection space's white, so under
    /// relative colorimetric, the PDF default (ISO 32000-1 §8.6.5.8),
    /// blank paper comes out white. Absolute colorimetric is read through
    /// the same table, without the paper's tint.
    pub(crate) fn parse(profile: &[u8], intent: RenderingIntent) -> Option<Self> {
        // The header's size bounds every read (ICC.1:2010 §7.2.2).
        let size = usize::try_from(be_u32(profile, 0)?).ok()?;
        let bytes = profile.get(..size)?;
        if bytes.len() <= 128 || bytes.get(16..20)? != b"CMYK" {
            return None;
        }
        if !matches!(bytes.get(12..16)?, b"scnr" | b"mntr" | b"prtr" | b"spac") {
            return None;
        }
        let lab = match bytes.get(20..24)? {
            b"Lab " => true,
            b"XYZ " => false,
            _ => return None,
        };
        let tags = usize::try_from(be_u32(bytes, 128)?).ok()?;
        // The first entry of the tag table for the intent's table, else for
        // `A2B0`; its data is read within the profile, as a CMM reads it.
        let wanted: &[u8; 4] = match intent {
            RenderingIntent::Perceptual => b"A2B0",
            RenderingIntent::RelativeColorimetric | RenderingIntent::AbsoluteColorimetric => {
                b"A2B1"
            },
            RenderingIntent::Saturation => b"A2B2",
        };
        let entry = |name: &[u8; 4]| {
            (0..tags).find_map(|i| {
                let at = 132 + i * 12;
                (bytes.get(at..at + 4)? == name)
                    .then(|| usize::try_from(be_u32(bytes, at + 4)?).ok())?
            })
        };
        let colorimetric =
            intent == RenderingIntent::RelativeColorimetric && entry(wanted).is_some();
        let offset = entry(wanted).or_else(|| entry(b"A2B0"))?;
        let tag = bytes.get(offset..)?;
        let (wide, input_entries, output_entries, start) = match tag.get(0..4)? {
            b"mft1" => (false, 256, 256, 48),
            b"mft2" => (true, usize::from(be_u16(tag, 48)?), usize::from(be_u16(tag, 50)?), 52),
            _ => return None,
        };
        if tag.get(8..10)? != [4, 3] || !(2..=4096).contains(&input_entries) {
            return None;
        }
        if !(2..=4096).contains(&output_entries) {
            return None;
        }
        let points = usize::from(*tag.get(10)?);
        let nodes = points.checked_pow(4).filter(|&n| n > 0)?;
        let read = |at: usize, n: usize| -> Option<Vec<f32>> {
            (0..n)
                .map(|i| {
                    if wide {
                        be_u16(tag, at + 2 * i).map(|v| f32::from(v) / 65535.0)
                    } else {
                        tag.get(at + i).map(|&v| f32::from(v) / 255.0)
                    }
                })
                .collect()
        };
        let width = if wide { 2 } else { 1 };
        let mut at = start;
        let mut input_curves: [Vec<f32>; 4] = Default::default();
        for curve in &mut input_curves {
            *curve = read(at, input_entries)?;
            at += input_entries * width;
        }
        let table = read(at, nodes.checked_mul(3)?)?;
        at += nodes * 3 * width;
        let mut output_curves: [Vec<f32>; 3] = Default::default();
        for curve in &mut output_curves {
            *curve = read(at, output_entries)?;
            at += output_entries * width;
        }
        let mut lut = Self {
            input_curves,
            points,
            table,
            output_curves,
            lab,
            legacy_lab16: lab && wide,
            black_point: None,
        };
        if colorimetric {
            // The darkest colour the press prints, all four inks at full.
            lut.black_point = Some(lut.xyz([1.0; 4]));
        }
        Some(lut)
    }

    /// The profile's connection-space colour of `cmyk` (fractions of 1),
    /// in the table's own encoding.
    fn pcs(&self, cmyk: [f32; 4]) -> [f32; 3] {
        let last = (self.points - 1) as f32;
        let mut base = [0usize; 4];
        let mut next = [0usize; 4];
        let mut frac = [0f32; 4];
        for i in 0..4 {
            let at = curve(&self.input_curves[i], cmyk[i]) * last;
            let lo = at.floor().clamp(0.0, last);
            base[i] = lo as usize;
            next[i] = (at.ceil().clamp(0.0, last)) as usize;
            frac[i] = at - lo;
        }
        // The table offsets of the 16 corners of the cell, the last input
        // varying fastest: corner bit 3 picks the first input's upper point.
        let p = self.points;
        let mut offsets = [0usize; 16];
        for (corner, offset) in offsets.iter_mut().enumerate() {
            let mut index = 0;
            for i in 0..4 {
                let pick = if corner & (8 >> i) != 0 {
                    next[i]
                } else {
                    base[i]
                };
                index = index * p + pick;
            }
            *offset = index * 3;
        }
        let mut out = [0f32; 3];
        for (o, value) in out.iter_mut().enumerate() {
            // Interpolate along each input in turn, the last first.
            let mut corners = offsets.map(|at| self.table[at + o]);
            let mut width = 16;
            for i in (0..4).rev() {
                width /= 2;
                for c in 0..width {
                    corners[c] = lerp(corners[2 * c], corners[2 * c + 1], frac[i]);
                }
            }
            *value = curve(&self.output_curves[o], corners[0]).clamp(0.0, 1.0);
        }
        out
    }

    /// The sRGB colour (fractions of 1) of grid node `node`, the node's
    /// C, M, Y and K as steps of 1/16.
    fn node(&self, node: [usize; 4]) -> [f32; 3] {
        let step = (GRID - 1) as f32;
        let xyz = self.xyz(node.map(|n| n as f32 / step));
        let xyz = match self.black_point {
            // Black-point compensation, as colour management applies it to
            // relative colorimetric by default: the colorimetric table keeps
            // the press's black, a dark grey well above the display's, so each
            // channel is scaled to map that black to the display's black
            // while the connection space's white stays white. A press's deep
            // blue then draws as deep as under the perceptual table.
            Some(black) => std::array::from_fn(|i| {
                let white = D50_WHITE[i];
                if white - black[i] > f32::EPSILON {
                    white * (xyz[i] - black[i]) / (white - black[i])
                } else {
                    xyz[i]
                }
            }),
            None => xyz,
        };
        xyz_to_srgb(xyz)
    }

    /// The D50 XYZ of `cmyk` (fractions of 1) through the table.
    fn xyz(&self, cmyk: [f32; 4]) -> [f32; 3] {
        let pcs = self.pcs(cmyk);
        if self.legacy_lab16 {
            lab_to_xyz(pcs.map(|v| v * (65535.0 / 65280.0)))
        } else if self.lab {
            lab_to_xyz(pcs)
        } else {
            // u1Fixed15: 1.0 is 0x8000 of 0xFFFF.
            pcs.map(|v| v * (65535.0 / 32768.0))
        }
    }
}

/// `table` read at `x` (a fraction of 1), linearly between its entries.
fn curve(table: &[f32], x: f32) -> f32 {
    let at = x.clamp(0.0, 1.0) * (table.len() - 1) as f32;
    let lo = at.floor();
    let i = lo as usize;
    let j = (i + 1).min(table.len() - 1);
    lerp(table[i], table[j], at - lo)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// The connection space's white, D50.
const D50_WHITE: [f32; 3] = [0.9642, 1.0, 0.8249];

/// The XYZ of a connection-space colour in the table encoding of
/// L*a*b* (`L* / 100`, `(a* + 128) / 255`, `(b* + 128) / 255`), D50.
fn lab_to_xyz(pcs: [f32; 3]) -> [f32; 3] {
    let l = pcs[0] * 100.0;
    let a = pcs[1] * 255.0 - 128.0;
    let b = pcs[2] * 255.0 - 128.0;
    let fy = (l + 16.0) / 116.0;
    let inverse = |t: f32| {
        if t > 6.0 / 29.0 {
            t * t * t
        } else {
            3.0 * (6.0f32 / 29.0).powi(2) * (t - 4.0 / 29.0)
        }
    };
    [
        inverse(fy + a / 500.0) * D50_WHITE[0],
        inverse(fy) * D50_WHITE[1],
        inverse(fy - b / 200.0) * D50_WHITE[2],
    ]
}

/// D50 XYZ → linear sRGB: the inverse of sRGB's primaries and D65 white
/// adapted to D50 by the Bradford transform.
fn xyz_d50_to_linear_srgb() -> &'static [[f32; 3]; 3] {
    static MATRIX: OnceLock<[[f32; 3]; 3]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        let xy = |x: f64, y: f64| [x / y, 1.0, (1.0 - x - y) / y];
        let primaries = [xy(0.64, 0.33), xy(0.30, 0.60), xy(0.15, 0.06)];
        let d65 = xy(0.3127, 0.3290);
        let d50 = [0.9642, 1.0, 0.8249];
        // Columns are the primaries' XYZ, scaled so that they sum to white.
        let p = [
            [primaries[0][0], primaries[1][0], primaries[2][0]],
            [primaries[0][1], primaries[1][1], primaries[2][1]],
            [primaries[0][2], primaries[1][2], primaries[2][2]],
        ];
        let s = mul_vec(&invert(&p), d65);
        let rgb_to_xyz_d65 = [
            [p[0][0] * s[0], p[0][1] * s[1], p[0][2] * s[2]],
            [p[1][0] * s[0], p[1][1] * s[1], p[1][2] * s[2]],
            [p[2][0] * s[0], p[2][1] * s[1], p[2][2] * s[2]],
        ];
        const BRADFORD: [[f64; 3]; 3] = [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ];
        let from = mul_vec(&BRADFORD, d65);
        let to = mul_vec(&BRADFORD, d50);
        let gain = [
            [to[0] / from[0], 0.0, 0.0],
            [0.0, to[1] / from[1], 0.0],
            [0.0, 0.0, to[2] / from[2]],
        ];
        let adapt = mul(&invert(&BRADFORD), &mul(&gain, &BRADFORD));
        let rgb_to_xyz_d50 = mul(&adapt, &rgb_to_xyz_d65);
        invert(&rgb_to_xyz_d50).map(|row| row.map(|v| v as f32))
    })
}

fn mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn mul_vec(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| (0..3).map(|k| a[i][k] * v[k]).sum())
}

fn invert(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |r: usize, k: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det: f64 = (0..3).map(|k| m[0][k] * c(0, k)).sum();
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = c(j, i) / det;
        }
    }
    out
}

/// sRGB (fractions of 1) of a D50 XYZ colour, out-of-gamut channels
/// clipped.
fn xyz_to_srgb(xyz: [f32; 3]) -> [f32; 3] {
    let m = xyz_d50_to_linear_srgb();
    [0, 1, 2].map(|i| {
        let linear = (m[i][0] * xyz[0] + m[i][1] * xyz[1] + m[i][2] * xyz[2]).clamp(0.0, 1.0);
        let encoded = if linear <= 0.003_130_8 {
            12.92 * linear
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        encoded.clamp(0.0, 1.0)
    })
}

#[cfg(test)]
thread_local! {
    /// Colours this thread has interpolated from a grid, for tests that pin
    /// how often a buffer asks.
    pub(crate) static CONVERSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A CMYK profile's conversion to sRGB, its grid filled as colours need it.
pub(crate) struct CmykGrid {
    lut: CmykLut,
    nodes: Box<[OnceLock<[f32; 3]>]>,
}

impl CmykGrid {
    pub(crate) fn new(lut: CmykLut) -> Self {
        Self {
            lut,
            nodes: (0..GRID.pow(4)).map(|_| OnceLock::new()).collect(),
        }
    }

    /// Grid nodes evaluated so far.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn nodes_evaluated(&self) -> usize {
        self.nodes.iter().filter(|n| n.get().is_some()).count()
    }

    /// The node at `index`, `((k × 17 + c) × 17 + m) × 17 + y`, its C, M,
    /// Y and K steps of 1/16, evaluated the first time it is asked for.
    fn node(&self, index: usize) -> [f32; 3] {
        *self.nodes[index].get_or_init(|| {
            let (y, rest) = (index % GRID, index / GRID);
            let (m, rest) = (rest % GRID, rest / GRID);
            let (c, k) = (rest % GRID, rest / GRID);
            self.lut.node([c, m, y, k])
        })
    }

    /// The sRGB colour of an 8-bit CMYK colour.
    ///
    /// In each of the two K slices around the colour, the colour of its C,
    /// M, Y is interpolated in the tetrahedron of the slice's cube that
    /// holds it: the tetrahedron is chosen by the order of the three
    /// fractions, and its path from the cube's low corner to its high one
    /// steps one axis at a time in that order. The two slices are then
    /// interpolated linearly in K.
    pub(crate) fn convert(&self, cmyk: [u8; 4]) -> [u8; 3] {
        #[cfg(test)]
        CONVERSIONS.with(|n| n.set(n.get() + 1));
        let steps = steps();
        let [c, m, y, k] = cmyk.map(|v| steps[usize::from(v)]);
        // A step along C, M or Y in the node index.
        const STRIDE: [usize; 3] = [GRID * GRID, GRID, 1];
        let f = [c.frac, m.frac, y.frac];
        let order: [usize; 3] = if f[0] >= f[1] {
            if f[1] >= f[2] {
                [0, 1, 2]
            } else if f[0] >= f[2] {
                [0, 2, 1]
            } else {
                [2, 0, 1]
            }
        } else if f[2] > f[1] {
            [2, 1, 0]
        } else if f[2] > f[0] {
            [1, 2, 0]
        } else {
            [1, 0, 2]
        };
        let rise = [c, m, y].map(|s| usize::from(s.hi - s.lo));
        let corner = (usize::from(c.lo) * GRID + usize::from(m.lo)) * GRID + usize::from(y.lo);
        let path = {
            let first = STRIDE[order[0]] * rise[order[0]];
            let second = first + STRIDE[order[1]] * rise[order[1]];
            [0, first, second, second + STRIDE[order[2]] * rise[order[2]]]
        };
        let fracs = [f[order[0]], f[order[1]], f[order[2]]];
        let slice = |k_step: u8| {
            let base = usize::from(k_step) * GRID * GRID * GRID + corner;
            let nodes = path.map(|p| self.node(base + p));
            let mut out = nodes[0];
            for step in 0..3 {
                for ch in 0..3 {
                    out[ch] += (nodes[step + 1][ch] - nodes[step][ch]) * fracs[step];
                }
            }
            out
        };
        let a = slice(k.lo);
        let b = if k.hi == k.lo { a } else { slice(k.hi) };
        [0, 1, 2].map(|i| {
            let v = lerp(a[i], b[i], k.frac) * 255.0;
            if v > 255.0 {
                255
            } else if v >= 0.0 {
                (v + 0.5).floor() as u8
            } else {
                0
            }
        })
    }
}

/// Where an 8-bit value falls on the grid: the grid steps below and above
/// it (equal on a node) and how far it is past the lower.
#[derive(Clone, Copy)]
struct Step {
    lo: u8,
    hi: u8,
    frac: f32,
}

/// [`Step`] of each 8-bit value.
fn steps() -> &'static [Step; 256] {
    static CHANNEL_STEPS: OnceLock<[Step; 256]> = OnceLock::new();
    CHANNEL_STEPS.get_or_init(|| {
        let n = GRID - 1;
        std::array::from_fn(|v| {
            let lo = v * n / 255;
            Step {
                lo: lo as u8,
                hi: (v * n).div_ceil(255) as u8,
                frac: v as f32 / 255.0 * n as f32 - lo as f32,
            }
        })
    })
}

#[cfg(test)]
mod tests {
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
        assert!(CmykLut::parse(&good[..good.len() - 1], RenderingIntent::RelativeColorimetric)
            .is_none());
    }
}
