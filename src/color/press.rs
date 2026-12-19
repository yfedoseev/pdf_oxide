//! Press colour transforms in pure Rust: CMYK to CMYK through two printer
//! profiles, and sRGB to a printer profile's CMYK, with the rendering intent
//! choosing the profile's tables and black-point compensation scaling the
//! connection space.
//!
//! A build without a C toolchain (WebAssembly, an ahead-of-time .NET build)
//! cannot link Little CMS, and the CMM it does have reads a profile only as a
//! source of sRGB. This module reads what those transforms need of an ICC
//! profile (ICC.1:2010): the header, the media white point, and the
//! `A2Bn`/`B2An` lookup tables in their `lut8Type`, `lut16Type`,
//! `lutAtoBType` and `lutBtoAType` forms, with their `curveType` and
//! `parametricCurveType` curves. It evaluates a table by tetrahedral
//! interpolation in three inputs, linearly along the first of four, and
//! joins two profiles in CIE XYZ relative to D50, the connection space.
//!
//! - **Intent** (§8.6.5.8 of ISO 32000-1, ICC.1 Table 25): perceptual reads
//!   tag 0, relative colorimetric tag 1, saturation tag 2; a profile without
//!   the tag an intent names is read through tag 0. Absolute colorimetric
//!   reads tag 1 and scales by the two media white points.
//! - **Black-point compensation** (ISO 18619): the source and destination
//!   black points are found as that standard describes — a v4 profile's
//!   perceptual black, a printer profile's black by a round trip through its
//!   own tables, otherwise the darkest colour the profile reaches — and the
//!   connection space is scaled linearly so the one maps onto the other with
//!   white fixed. It never applies to absolute colorimetric.
//!
//! A profile this module cannot read — a truncated tag, a table of more than
//! four inputs, a `chad` adaptation an absolute transform would need, a
//! missing table — is refused with an error, and the caller keeps its
//! profile-less conversion. Nothing is guessed.

use super::{IccProfile, RenderingIntent};
use std::sync::Mutex;

/// The PCS illuminant, D50, as ICC.1 §7.2.16 gives it.
const D50: [f64; 3] = [0.9642, 1.0, 0.8249];

/// Most entries a lookup table may hold, all grids and channels together:
/// a 4-input table of 33 points per side and 4 outputs holds 4.7 million.
const MAX_CLUT_ENTRIES: usize = 1 << 24;

/// Why a profile cannot be used by this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PressError(pub(crate) String);

impl std::fmt::Display for PressError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn fail<T>(why: impl Into<String>) -> Result<T, PressError> {
    Err(PressError(why.into()))
}

fn be_u16(b: &[u8], at: usize) -> Result<u16, PressError> {
    b.get(
        at..at
            .checked_add(2)
            .ok_or_else(|| PressError("an offset past the end".into()))?,
    )
    .map(|s| u16::from_be_bytes([s[0], s[1]]))
    .ok_or_else(|| PressError(format!("a tag ends before byte {}", at + 2)))
}

fn be_u32(b: &[u8], at: usize) -> Result<u32, PressError> {
    b.get(
        at..at
            .checked_add(4)
            .ok_or_else(|| PressError("an offset past the end".into()))?,
    )
    .map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    .ok_or_else(|| PressError(format!("a tag ends before byte {}", at + 4)))
}

fn s15f16(b: &[u8], at: usize) -> Result<f64, PressError> {
    Ok(f64::from(be_u32(b, at)? as i32) / 65536.0)
}

fn sig(b: &[u8], at: usize) -> Result<[u8; 4], PressError> {
    b.get(
        at..at
            .checked_add(4)
            .ok_or_else(|| PressError("an offset past the end".into()))?,
    )
    .map(|s| [s[0], s[1], s[2], s[3]])
    .ok_or_else(|| PressError(format!("a signature ends before byte {}", at + 4)))
}

/// A one-dimensional curve over fractions of 1 (ICC.1 §10.6, §10.18).
#[derive(Debug, Clone)]
enum Curve {
    Identity,
    Gamma(f64),
    /// Samples spaced evenly over [0, 1], read linearly between them.
    Table(Vec<f64>),
    /// `parametricCurveType` function `kind` (0 to 4) with its parameters
    /// `[g, a, b, c, d, e, f]`.
    Parametric(u16, [f64; 7]),
}

impl Curve {
    fn eval(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        let y = match self {
            Curve::Identity => x,
            Curve::Gamma(g) => x.powf(*g),
            Curve::Table(t) => {
                let at = x * (t.len() - 1) as f64;
                let i = (at.floor() as usize).min(t.len() - 1);
                let j = (i + 1).min(t.len() - 1);
                t[i] + (t[j] - t[i]) * (at - i as f64)
            },
            Curve::Parametric(kind, p) => {
                let [g, a, b, c, d, e, f] = *p;
                let pow = |v: f64| if v > 0.0 { v.powf(g) } else { 0.0 };
                match kind {
                    0 => pow(x),
                    1 => {
                        if x >= -b / a {
                            pow(a * x + b)
                        } else {
                            0.0
                        }
                    },
                    2 => {
                        if x >= -b / a {
                            pow(a * x + b) + c
                        } else {
                            c
                        }
                    },
                    3 => {
                        if x >= d {
                            pow(a * x + b)
                        } else {
                            c * x
                        }
                    },
                    _ => {
                        if x >= d {
                            pow(a * x + b) + e
                        } else {
                            c * x + f
                        }
                    },
                }
            },
        };
        y.clamp(0.0, 1.0)
    }

    /// The curve at `at` (a `curveType` or `parametricCurveType`) and the
    /// bytes it takes, padded to four as `lutAtoBType` lays curves out.
    fn read(b: &[u8], at: usize) -> Result<(Curve, usize), PressError> {
        match &sig(b, at)? {
            b"curv" => {
                let n = be_u32(b, at + 8)? as usize;
                let curve = match n {
                    0 => Curve::Identity,
                    1 => Curve::Gamma(f64::from(be_u16(b, at + 12)?) / 256.0),
                    _ if n > 65536 => return fail(format!("a curve of {n} entries")),
                    _ => Curve::Table(
                        (0..n)
                            .map(|i| be_u16(b, at + 12 + 2 * i).map(|v| f64::from(v) / 65535.0))
                            .collect::<Result<_, _>>()?,
                    ),
                };
                Ok((curve, (12 + 2 * n).div_ceil(4) * 4))
            },
            b"para" => {
                let kind = be_u16(b, at + 8)?;
                let count = match kind {
                    0 => 1,
                    1 => 3,
                    2 => 4,
                    3 => 5,
                    4 => 7,
                    _ => return fail(format!("parametric curve type {kind}")),
                };
                let mut p = [0.0; 7];
                for (i, v) in p.iter_mut().enumerate().take(count) {
                    *v = s15f16(b, at + 12 + 4 * i)?;
                }
                if kind != 0 && p[1] == 0.0 {
                    return fail("a parametric curve with a zero slope");
                }
                Ok((Curve::Parametric(kind, p), 12 + 4 * count))
            },
            other => fail(format!("curve type {:?}", String::from_utf8_lossy(other))),
        }
    }
}

/// A colour lookup table: `grid[i]` points along input `i`, the first input
/// varying slowest, `outputs` values per point, all fractions of 1.
#[derive(Debug, Clone)]
struct Clut {
    grid: Vec<usize>,
    outputs: usize,
    /// Held as `f32`: the table's own precision is 16 bits at most.
    values: Vec<f32>,
    /// Three inputs interpolated trilinearly rather than tetrahedrally: for
    /// a table indexed by L*a*b*, whose tetrahedra would split along a
    /// diagonal that is no neutral axis there.
    trilinear: bool,
}

impl Clut {
    fn new(grid: Vec<usize>, outputs: usize, values: Vec<f32>) -> Result<Self, PressError> {
        if grid.is_empty() || grid.len() > 4 {
            return fail(format!("a lookup table of {} inputs", grid.len()));
        }
        if grid.iter().any(|&g| g < 2) {
            return fail("a lookup table with fewer than two points along an input");
        }
        if outputs == 0 || outputs > 15 {
            return fail(format!("a lookup table of {outputs} outputs"));
        }
        Ok(Self {
            grid,
            outputs,
            values,
            trilinear: false,
        })
    }

    /// Entries the table of `grid` and `outputs` holds, or an error past
    /// [`MAX_CLUT_ENTRIES`].
    fn size(grid: &[usize], outputs: usize) -> Result<usize, PressError> {
        grid.iter()
            .try_fold(outputs, |n, &g| n.checked_mul(g))
            .filter(|&n| n <= MAX_CLUT_ENTRIES)
            .ok_or_else(|| PressError("a lookup table too large to read".into()))
    }

    fn at(&self, index: &[usize]) -> usize {
        let mut flat = 0;
        for (i, &x) in index.iter().enumerate() {
            flat = flat * self.grid[i] + x;
        }
        flat * self.outputs
    }

    fn eval(&self, input: &[f64], out: &mut [f64]) {
        let n = self.grid.len();
        let mut base = [0usize; 4];
        let mut frac = [0.0f64; 4];
        for i in 0..n {
            let at = input[i].clamp(0.0, 1.0) * (self.grid[i] - 1) as f64;
            let lo = (at.floor() as usize).min(self.grid[i] - 2);
            base[i] = lo;
            frac[i] = at - lo as f64;
        }
        match n {
            1 => self.linear(&base, &frac, out),
            2 => self.bilinear(&base, &frac, out),
            3 if self.trilinear => self.trilinear(&base[..3], &frac[..3], out),
            3 => self.tetrahedral(&[], &base[..3], &frac[..3], out),
            _ => {
                // Linearly along the first input between the two
                // tetrahedral results in the other three.
                let mut upper = [0.0; 15];
                self.tetrahedral(&[base[0]], &base[1..4], &frac[1..4], out);
                self.tetrahedral(&[base[0] + 1], &base[1..4], &frac[1..4], &mut upper);
                for (o, u) in out.iter_mut().zip(upper).take(self.outputs) {
                    *o += (u - *o) * frac[0];
                }
            },
        }
    }

    fn linear(&self, base: &[usize], frac: &[f64], out: &mut [f64]) {
        let (a, b) = (self.at(&[base[0]]), self.at(&[base[0] + 1]));
        for (k, o) in out.iter_mut().enumerate().take(self.outputs) {
            let (va, vb) = (f64::from(self.values[a + k]), f64::from(self.values[b + k]));
            *o = va + (vb - va) * frac[0];
        }
    }

    fn bilinear(&self, base: &[usize], frac: &[f64], out: &mut [f64]) {
        let c = |i: usize, j: usize| self.at(&[base[0] + i, base[1] + j]);
        let (c00, c01, c10, c11) = (c(0, 0), c(0, 1), c(1, 0), c(1, 1));
        for (k, o) in out.iter_mut().enumerate().take(self.outputs) {
            let v = |p: usize| f64::from(self.values[p + k]);
            let lo = v(c00) + (v(c01) - v(c00)) * frac[1];
            let hi = v(c10) + (v(c11) - v(c10)) * frac[1];
            *o = lo + (hi - lo) * frac[0];
        }
    }

    fn trilinear(&self, base: &[usize], frac: &[f64], out: &mut [f64]) {
        let mut corners = [0usize; 8];
        for (n, c) in corners.iter_mut().enumerate() {
            *c = self.at(&[
                base[0] + (n >> 2),
                base[1] + ((n >> 1) & 1),
                base[2] + (n & 1),
            ]);
        }
        for (k, o) in out.iter_mut().enumerate().take(self.outputs) {
            let v = |n: usize| f64::from(self.values[corners[n] + k]);
            let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
            let x0 = lerp(lerp(v(0), v(1), frac[2]), lerp(v(2), v(3), frac[2]), frac[1]);
            let x1 = lerp(lerp(v(4), v(5), frac[2]), lerp(v(6), v(7), frac[2]), frac[1]);
            *o = lerp(x0, x1, frac[0]);
        }
    }

    /// Tetrahedral interpolation in the cube at `base` of the last three
    /// inputs, the inputs before them fixed at `prefix`.
    fn tetrahedral(&self, prefix: &[usize], base: &[usize], frac: &[f64], out: &mut [f64]) {
        let corner = |dx: usize, dy: usize, dz: usize| {
            let mut idx = [0usize; 4];
            idx[..prefix.len()].copy_from_slice(prefix);
            idx[prefix.len()] = base[0] + dx;
            idx[prefix.len() + 1] = base[1] + dy;
            idx[prefix.len() + 2] = base[2] + dz;
            self.at(&idx[..prefix.len() + 3])
        };
        let (rx, ry, rz) = (frac[0], frac[1], frac[2]);
        let c000 = corner(0, 0, 0);
        let c111 = corner(1, 1, 1);
        // The tetrahedron of the cube holding the point, by the order of
        // its fractions, and the two corners between its ends.
        let (c1, c2, w) = if rx >= ry && ry >= rz {
            (corner(1, 0, 0), corner(1, 1, 0), [rx, ry, rz])
        } else if rx >= rz && rz >= ry {
            (corner(1, 0, 0), corner(1, 0, 1), [rx, rz, ry])
        } else if rz >= rx && rx >= ry {
            (corner(0, 0, 1), corner(1, 0, 1), [rz, rx, ry])
        } else if ry >= rx && rx >= rz {
            (corner(0, 1, 0), corner(1, 1, 0), [ry, rx, rz])
        } else if ry >= rz && rz >= rx {
            (corner(0, 1, 0), corner(0, 1, 1), [ry, rz, rx])
        } else {
            (corner(0, 0, 1), corner(0, 1, 1), [rz, ry, rx])
        };
        for (k, o) in out.iter_mut().enumerate().take(self.outputs) {
            let v = |p: usize| f64::from(self.values[p + k]);
            *o = v(c000)
                + (v(c1) - v(c000)) * w[0]
                + (v(c2) - v(c1)) * w[1]
                + (v(c111) - v(c2)) * w[2];
        }
    }
}

/// One step of a lookup table's evaluation, on fractions of 1.
#[derive(Debug, Clone)]
enum Stage {
    Curves(Vec<Curve>),
    /// `out = m · in + offset`, three in, three out.
    Matrix([f64; 9], [f64; 3]),
    Clut(Clut),
}

/// How a table's connection-space side encodes its colour as fractions of 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    /// `lut16Type` L*a*b*: `0xFF00` is L* 100 (ICC.1 Table 42).
    Legacy16,
    /// `lut8Type`, `lutAtoBType` and `lutBtoAType` L*a*b*: the full range
    /// is L* 0 to 100, a* and b* −128 to 127.
    Full,
}

/// An `A2Bn` or `B2An` table: its stages, its input and output counts.
#[derive(Debug, Clone)]
struct Lut {
    stages: Vec<Stage>,
    inputs: usize,
    outputs: usize,
    encoding: Encoding,
}

impl Lut {
    fn eval(&self, input: &[f64]) -> [f64; 15] {
        let mut a = [0.0f64; 15];
        let mut b = [0.0f64; 15];
        a[..self.inputs].copy_from_slice(&input[..self.inputs]);
        let mut width = self.inputs;
        for stage in &self.stages {
            match stage {
                Stage::Curves(curves) => {
                    for (v, c) in a.iter_mut().zip(curves) {
                        *v = c.eval(*v);
                    }
                },
                Stage::Matrix(m, off) => {
                    for (i, o) in b.iter_mut().enumerate().take(3) {
                        *o = (m[3 * i] * a[0] + m[3 * i + 1] * a[1] + m[3 * i + 2] * a[2] + off[i])
                            .clamp(0.0, 1.0);
                    }
                    a[..3].copy_from_slice(&b[..3]);
                    width = 3;
                },
                Stage::Clut(clut) => {
                    clut.eval(&a[..width], &mut b);
                    width = clut.outputs;
                    a[..width].copy_from_slice(&b[..width]);
                },
            }
        }
        a
    }

    /// The table at `at`, read as the tag type its signature names. An
    /// output table indexed by L*a*b* is interpolated trilinearly, as Little
    /// CMS reads one; input tables, indexed by device values, tetrahedrally.
    fn read(b: &[u8], at: usize, a_to_b: bool, xyz_pcs: bool) -> Result<Lut, PressError> {
        let mut lut = Self::read_tag(b, at, a_to_b, xyz_pcs)?;
        if !a_to_b && !xyz_pcs {
            for stage in &mut lut.stages {
                if let Stage::Clut(clut) = stage {
                    clut.trilinear = true;
                }
            }
        }
        Ok(lut)
    }

    fn read_tag(b: &[u8], at: usize, a_to_b: bool, xyz_pcs: bool) -> Result<Lut, PressError> {
        match &sig(b, at)? {
            t @ (b"mft1" | b"mft2") => Self::read_legacy(b, at, t == b"mft2", !a_to_b && xyz_pcs),
            b"mAB " if a_to_b => Self::read_ab(b, at, true),
            b"mBA " if !a_to_b => Self::read_ab(b, at, false),
            other => fail(format!("lookup table type {:?}", String::from_utf8_lossy(other))),
        }
    }

    /// `lut8Type` / `lut16Type` (ICC.1 §10.9, §10.10).
    fn read_legacy(b: &[u8], at: usize, wide: bool, xyz_input: bool) -> Result<Lut, PressError> {
        let inputs = usize::from(
            *b.get(at + 8)
                .ok_or_else(|| PressError("truncated".into()))?,
        );
        let outputs = usize::from(
            *b.get(at + 9)
                .ok_or_else(|| PressError("truncated".into()))?,
        );
        let grid = usize::from(
            *b.get(at + 10)
                .ok_or_else(|| PressError("truncated".into()))?,
        );
        let mut matrix = [0.0; 9];
        for (i, v) in matrix.iter_mut().enumerate() {
            *v = s15f16(b, at + 12 + 4 * i)?;
        }
        let (in_entries, out_entries, mut p) = if wide {
            (usize::from(be_u16(b, at + 48)?), usize::from(be_u16(b, at + 50)?), at + 52)
        } else {
            (256, 256, at + 48)
        };
        if !(2..=4096).contains(&in_entries) || !(2..=4096).contains(&out_entries) {
            return fail("a lookup table's curves have too few or too many entries");
        }
        let unit = if wide { 2 } else { 1 };
        let read = |p: usize| -> Result<f64, PressError> {
            if wide {
                be_u16(b, p).map(|v| f64::from(v) / 65535.0)
            } else {
                b.get(p)
                    .map(|&v| f64::from(v) / 255.0)
                    .ok_or_else(|| PressError("truncated".into()))
            }
        };
        let curves = |count: usize, entries: usize, p: &mut usize| {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let t = (0..entries)
                    .map(|i| read(*p + i * unit))
                    .collect::<Result<Vec<_>, _>>()?;
                *p += entries * unit;
                out.push(Curve::Table(t));
            }
            Ok::<_, PressError>(out)
        };
        let input_curves = curves(inputs, in_entries, &mut p)?;
        let grid_dims = vec![grid; inputs];
        let n = Clut::size(&grid_dims, outputs)?;
        let values = (0..n)
            .map(|i| read(p + i * unit).map(|v| v as f32))
            .collect::<Result<Vec<_>, _>>()?;
        p += n * unit;
        let output_curves = curves(outputs, out_entries, &mut p)?;
        let clut = Clut::new(grid_dims, outputs, values)?;
        let mut stages = Vec::new();
        // The matrix applies only to XYZ input (ICC.1 §10.10); an identity
        // matrix is the rule elsewhere and is left out.
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        if xyz_input
            && matrix
                .iter()
                .zip(identity)
                .any(|(a, b)| (a - b).abs() > 1e-6)
        {
            stages.push(Stage::Matrix(matrix, [0.0; 3]));
        }
        stages.push(Stage::Curves(input_curves));
        stages.push(Stage::Clut(clut));
        stages.push(Stage::Curves(output_curves));
        Ok(Lut {
            stages,
            inputs,
            outputs,
            encoding: if wide {
                Encoding::Legacy16
            } else {
                Encoding::Full
            },
        })
    }

    /// `lutAtoBType` / `lutBtoAType` (ICC.1 §10.11, §10.12).
    fn read_ab(b: &[u8], at: usize, a_to_b: bool) -> Result<Lut, PressError> {
        let inputs = usize::from(
            *b.get(at + 8)
                .ok_or_else(|| PressError("truncated".into()))?,
        );
        let outputs = usize::from(
            *b.get(at + 9)
                .ok_or_else(|| PressError("truncated".into()))?,
        );
        if inputs == 0 || outputs == 0 || inputs > 15 || outputs > 15 {
            return fail("a lookup table with no or too many channels");
        }
        let offset = |field: usize| -> Result<Option<usize>, PressError> {
            let o = be_u32(b, at + field)? as usize;
            if o == 0 {
                return Ok(None);
            }
            match at.checked_add(o).filter(|&p| p < b.len()) {
                Some(p) => Ok(Some(p)),
                None => fail("a lookup table element past the profile's end"),
            }
        };
        let (b_off, m_off, c_off, clut_off, a_off) =
            (offset(12)?, offset(16)?, offset(20)?, offset(24)?, offset(28)?);
        let curves =
            |start: Option<usize>, count: usize| -> Result<Option<Vec<Curve>>, PressError> {
                let Some(mut p) = start else { return Ok(None) };
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    let (c, len) = Curve::read(b, p)?;
                    out.push(c);
                    p += len;
                }
                Ok(Some(out))
            };
        let matrix = match c_off {
            Some(p) => {
                let mut m = [0.0; 9];
                let mut o = [0.0; 3];
                for (i, v) in m.iter_mut().enumerate() {
                    *v = s15f16(b, p + 4 * i)?;
                }
                for (i, v) in o.iter_mut().enumerate() {
                    *v = s15f16(b, p + 36 + 4 * i)?;
                }
                Some(Stage::Matrix(m, o))
            },
            None => None,
        };
        // The device side of the table is the "A" side: inputs of an
        // A-to-B table, outputs of a B-to-A one.
        let device = if a_to_b { inputs } else { outputs };
        let clut = match clut_off {
            Some(p) => {
                // The grid joins the table's two sides whichever way it runs.
                let (clut_in, clut_out) = (inputs, outputs);
                let grid: Vec<usize> = (0..clut_in)
                    .map(|i| b.get(p + i).map(|&g| usize::from(g)))
                    .collect::<Option<_>>()
                    .ok_or_else(|| PressError("truncated".into()))?;
                let precision = *b
                    .get(p + 16)
                    .ok_or_else(|| PressError("truncated".into()))?;
                let n = Clut::size(&grid, clut_out)?;
                let data = p + 20;
                let values = match precision {
                    1 => (0..n)
                        .map(|i| {
                            b.get(data + i)
                                .map(|&v| f32::from(v) / 255.0)
                                .ok_or_else(|| PressError("truncated".into()))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    2 => (0..n)
                        .map(|i| be_u16(b, data + 2 * i).map(|v| f32::from(v) / 65535.0))
                        .collect::<Result<Vec<_>, _>>()?,
                    _ => return fail(format!("a lookup table of precision {precision}")),
                };
                Some(Stage::Clut(Clut::new(grid, clut_out, values)?))
            },
            None => None,
        };
        let a_curves = curves(a_off, device)?.map(Stage::Curves);
        let m_curves = curves(m_off, 3)?.map(Stage::Curves);
        let b_curves = curves(b_off, 3)?.map(Stage::Curves);
        if b_curves.is_none() {
            return fail("a lookup table without its B curves");
        }
        if a_curves.is_some() != clut.is_some() {
            return fail("a lookup table with A curves and no grid, or a grid and no A curves");
        }
        if device != 3 && clut.is_none() {
            return fail("a lookup table of other than three device channels and no grid");
        }
        let order = if a_to_b {
            [a_curves, clut, m_curves, matrix, b_curves]
        } else {
            [b_curves, matrix, m_curves, clut, a_curves]
        };
        Ok(Lut {
            stages: order.into_iter().flatten().collect(),
            inputs,
            outputs,
            encoding: Encoding::Full,
        })
    }
}

/// The connection space a profile's tables speak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pcs {
    Xyz,
    Lab,
}

/// What this module reads of a CMYK printer profile.
#[derive(Debug, Clone)]
pub(crate) struct PressProfile {
    version: u32,
    output_class: bool,
    pcs: Pcs,
    /// `wtpt`, D50 when absent.
    white: [f64; 3],
    has_chad: bool,
    /// `A2B0`, `A2B1`, `A2B2`.
    a2b: [Option<Lut>; 3],
    /// `B2A0`, `B2A1`, `B2A2`.
    b2a: [Option<Lut>; 3],
}

impl PressProfile {
    /// Read a CMYK profile with tables both ways (ICC.1 §8.6, an output
    /// profile; an input or colour-space profile with both is read too).
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, PressError> {
        if bytes.len() < 132 || bytes.get(36..40) != Some(b"acsp") {
            return fail("not an ICC profile");
        }
        let size = (be_u32(bytes, 0)? as usize).min(bytes.len());
        let bytes = &bytes[..size];
        if &sig(bytes, 16)? != b"CMYK" {
            return fail("not a CMYK profile");
        }
        let pcs = match &sig(bytes, 20)? {
            b"XYZ " => Pcs::Xyz,
            b"Lab " => Pcs::Lab,
            _ => return fail("an unknown connection space"),
        };
        let count = be_u32(bytes, 128)? as usize;
        if count > 1024 {
            return fail("a tag table of more than 1024 entries");
        }
        let mut tags = Vec::with_capacity(count);
        for i in 0..count {
            let e = 132 + 12 * i;
            let (name, off, len) =
                (sig(bytes, e)?, be_u32(bytes, e + 4)? as usize, be_u32(bytes, e + 8)? as usize);
            if off.checked_add(len).is_none_or(|end| end > bytes.len()) {
                return fail(format!(
                    "tag {:?} lies past the profile's end",
                    String::from_utf8_lossy(&name)
                ));
            }
            tags.push((name, off));
        }
        let find = |name: &[u8; 4]| tags.iter().find(|(n, _)| n == name).map(|&(_, off)| off);
        let white = match find(b"wtpt") {
            Some(off) => [
                s15f16(bytes, off + 8)?,
                s15f16(bytes, off + 12)?,
                s15f16(bytes, off + 16)?,
            ],
            None => D50,
        };
        let table =
            |name: &[u8; 4], a_to_b: bool, inputs: usize| -> Result<Option<Lut>, PressError> {
                let Some(off) = find(name) else {
                    return Ok(None);
                };
                let lut = Lut::read(bytes, off, a_to_b, pcs == Pcs::Xyz)?;
                let outputs = if a_to_b { 3 } else { 4 };
                if lut.inputs != inputs || lut.outputs != outputs {
                    return fail(format!(
                        "tag {} has {} inputs and {} outputs",
                        String::from_utf8_lossy(name),
                        lut.inputs,
                        lut.outputs
                    ));
                }
                Ok(Some(lut))
            };
        let a2b = [
            table(b"A2B0", true, 4)?,
            table(b"A2B1", true, 4)?,
            table(b"A2B2", true, 4)?,
        ];
        let b2a = [
            table(b"B2A0", false, 3)?,
            table(b"B2A1", false, 3)?,
            table(b"B2A2", false, 3)?,
        ];
        if a2b[0].is_none() {
            return fail("a CMYK profile without an A2B0 table");
        }
        Ok(Self {
            version: be_u32(bytes, 8)?,
            output_class: &sig(bytes, 12)? == b"prtr",
            pcs,
            white,
            has_chad: find(b"chad").is_some(),
            a2b,
            b2a,
        })
    }

    /// Whether the profile can be written to (it has a `B2A0`).
    pub(crate) fn can_output(&self) -> bool {
        self.b2a[0].is_some()
    }

    fn tag_index(intent: RenderingIntent) -> usize {
        match intent {
            RenderingIntent::Perceptual => 0,
            RenderingIntent::RelativeColorimetric | RenderingIntent::AbsoluteColorimetric => 1,
            RenderingIntent::Saturation => 2,
        }
    }

    fn a2b(&self, intent: RenderingIntent) -> &Lut {
        let i = Self::tag_index(intent);
        self.a2b[i]
            .as_ref()
            .or(self.a2b[0].as_ref())
            .expect("A2B0 checked at parse")
    }

    fn b2a(&self, intent: RenderingIntent) -> Option<&Lut> {
        let i = Self::tag_index(intent);
        self.b2a[i].as_ref().or(self.b2a[0].as_ref())
    }

    /// The colour of device CMYK (fractions of 1) as D50 XYZ.
    fn to_xyz(&self, intent: RenderingIntent, cmyk: [f64; 4]) -> [f64; 3] {
        let lut = self.a2b(intent);
        let out = lut.eval(&cmyk);
        decode_pcs(self.pcs, lut.encoding, [out[0], out[1], out[2]])
    }

    /// The device CMYK (fractions of 1) of a D50 XYZ colour.
    fn from_xyz(&self, intent: RenderingIntent, xyz: [f64; 3]) -> [f64; 4] {
        let lut = self
            .b2a(intent)
            .expect("output tables checked when the transform was built");
        let pcs = encode_pcs(self.pcs, lut.encoding, xyz);
        let out = lut.eval(&pcs);
        [out[0], out[1], out[2], out[3]]
    }

    fn is_v4(&self) -> bool {
        self.version >= 0x0400_0000
    }

    /// The source black point for `intent` (ISO 18619 §7.2): a v4
    /// profile's perceptual black for the perceptual and saturation
    /// intents; a printer's black read by a round trip through its
    /// perceptual tables for relative colorimetric; else the darkest
    /// colour, all inks full, made neutral and no lighter than L* 50.
    fn source_black(&self, intent: RenderingIntent) -> [f64; 3] {
        if self.is_v4()
            && matches!(intent, RenderingIntent::Perceptual | RenderingIntent::Saturation)
        {
            return PERCEPTUAL_BLACK;
        }
        if intent == RenderingIntent::RelativeColorimetric && self.output_class && self.can_output()
        {
            let device = self.from_xyz(RenderingIntent::Perceptual, [0.0; 3]);
            let lab = xyz_to_lab(self.to_xyz(RenderingIntent::RelativeColorimetric, device));
            return lab_to_xyz([lab[0].min(50.0), 0.0, 0.0]);
        }
        let lab = xyz_to_lab(self.to_xyz(intent, [1.0; 4]));
        lab_to_xyz([lab[0].min(50.0), 0.0, 0.0])
    }

    /// Whether the black of `intent` is the fixed perceptual black of a v4
    /// profile, which its perceptual and saturation tables are built to.
    fn has_reference_black(&self, intent: RenderingIntent) -> bool {
        self.is_v4() && matches!(intent, RenderingIntent::Perceptual | RenderingIntent::Saturation)
    }

    /// The black point compensation starts from when the profile is the
    /// source of `intent`. A profile without input tables of that intent's
    /// own (it falls back to `A2B0` to convert) has no black of that intent
    /// to compensate from, and gives none, as Little CMS reads it; a v4
    /// profile's perceptual and saturation black is fixed whatever its tags.
    fn black_as_source(&self, intent: RenderingIntent) -> [f64; 3] {
        if self.has_reference_black(intent) || self.a2b[Self::tag_index(intent)].is_some() {
            self.source_black(intent)
        } else {
            [0.0; 3]
        }
    }

    /// The black point compensation maps to when the profile is the
    /// destination of `intent`: by a round trip through that intent's own
    /// output tables where it has them, and otherwise as the profile's
    /// black as a source, as Little CMS reads it.
    fn black_as_destination(&self, intent: RenderingIntent) -> [f64; 3] {
        if self.has_reference_black(intent) || self.b2a[Self::tag_index(intent)].is_some() {
            self.destination_black(intent)
        } else {
            self.black_as_source(intent)
        }
    }

    /// The destination black point for `intent` (ISO 18619 §7.3): the
    /// L* a round trip through the profile's tables cannot go below. When
    /// the round trip is near straight above its shadows the source black
    /// point is that black; otherwise the vertex of a parabola fitted to the
    /// round trip's shadow is.
    fn destination_black(&self, intent: RenderingIntent) -> [f64; 3] {
        if self.is_v4()
            && matches!(intent, RenderingIntent::Perceptual | RenderingIntent::Saturation)
        {
            return PERCEPTUAL_BLACK;
        }
        let initial = if intent == RenderingIntent::RelativeColorimetric {
            xyz_to_lab(self.source_black(intent))
        } else {
            [0.0; 3]
        };
        let a = initial[1].clamp(-50.0, 50.0);
        let b = initial[2].clamp(-50.0, 50.0);
        let mut ins = [0.0f64; 256];
        let mut outs = [0.0f64; 256];
        for (l, (i, o)) in ins.iter_mut().zip(outs.iter_mut()).enumerate() {
            *i = l as f64 * 100.0 / 255.0;
            let device = self.from_xyz(intent, lab_to_xyz([*i, a, b]));
            *o = xyz_to_lab(self.to_xyz(RenderingIntent::RelativeColorimetric, device))[0];
        }
        for l in (1..255).rev() {
            outs[l] = outs[l].min(outs[l + 1]);
        }
        let (lo_l, hi_l) = (outs[0], outs[255]);
        if lo_l >= hi_l {
            return [0.0; 3];
        }
        if intent == RenderingIntent::RelativeColorimetric
            && ins
                .iter()
                .zip(&outs)
                .all(|(&i, &o)| i <= lo_l + 0.2 * (hi_l - lo_l) || (i - o).abs() < 4.0)
        {
            return lab_to_xyz(initial);
        }
        let (lo, hi) = if intent == RenderingIntent::RelativeColorimetric {
            (0.1, 0.5)
        } else {
            (0.03, 0.25)
        };
        let points: Vec<(f64, f64)> = ins
            .iter()
            .zip(&outs)
            .map(|(&i, &o)| (i, (o - lo_l) / (hi_l - lo_l)))
            .filter(|&(_, y)| y >= lo && y < hi)
            .collect();
        let l = match quadratic_vertex(&points) {
            Some(l) => l,
            None => return [0.0; 3],
        };
        lab_to_xyz([l, initial[1], initial[2]])
    }
}

/// The perceptual intent's reference black of ICC v4 (ICC.1 §6.3.4.4).
const PERCEPTUAL_BLACK: [f64; 3] = [0.00336, 0.0034731, 0.00287];

/// The L* at which the least-squares parabola through `points` meets zero
/// (ISO 18619 Annex A), within L* 0 to 50.
fn quadratic_vertex(points: &[(f64, f64)]) -> Option<f64> {
    if points.len() < 3 {
        return None;
    }
    // Normal equations of y = a x² + b x + c.
    let mut s = [0.0f64; 5];
    let mut t = [0.0f64; 3];
    for &(x, y) in points {
        let mut p = 1.0;
        for v in s.iter_mut() {
            *v += p;
            p *= x;
        }
        t[0] += y;
        t[1] += x * y;
        t[2] += x * x * y;
    }
    let m = [[s[4], s[3], s[2]], [s[3], s[2], s[1]], [s[2], s[1], s[0]]];
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&m);
    if d.abs() < 1e-12 {
        return None;
    }
    let solve = |col: usize| {
        let mut r = m;
        for (row, v) in r.iter_mut().zip([t[2], t[1], t[0]]) {
            row[col] = v;
        }
        det(&r) / d
    };
    let (a, b, c) = (solve(0), solve(1), solve(2));
    // The L* where the fitted shadow curve reaches zero: the black the
    // round trip would reach were its shadow not flattened.
    let root = if a.abs() < 1e-12 {
        if b.abs() < 1e-12 {
            return None;
        }
        -c / b
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc <= 0.0 {
            0.0
        } else {
            (-b + disc.sqrt()) / (2.0 * a)
        }
    };
    Some(root.clamp(0.0, 50.0))
}

fn lab_f(t: f64) -> f64 {
    if t > (6.0f64 / 29.0).powi(3) {
        t.cbrt()
    } else {
        t / (3.0 * (6.0f64 / 29.0).powi(2)) + 4.0 / 29.0
    }
}

fn lab_f_inv(t: f64) -> f64 {
    if t > 6.0 / 29.0 {
        t * t * t
    } else {
        3.0 * (6.0f64 / 29.0).powi(2) * (t - 4.0 / 29.0)
    }
}

/// CIE L*a*b* of D50 XYZ.
pub(crate) fn xyz_to_lab(xyz: [f64; 3]) -> [f64; 3] {
    let f = [0, 1, 2].map(|i| lab_f(xyz[i] / D50[i]));
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

/// D50 XYZ of CIE L*a*b*.
pub(crate) fn lab_to_xyz(lab: [f64; 3]) -> [f64; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    [
        lab_f_inv(fy + lab[1] / 500.0) * D50[0],
        lab_f_inv(fy) * D50[1],
        lab_f_inv(fy - lab[2] / 200.0) * D50[2],
    ]
}

/// The XYZ of a table's connection-space output.
fn decode_pcs(pcs: Pcs, encoding: Encoding, v: [f64; 3]) -> [f64; 3] {
    match pcs {
        // u1Fixed15: 0x8000 is 1.0 (ICC.1 §6.3.4.2).
        Pcs::Xyz => v.map(|x| x * 65535.0 / 32768.0),
        Pcs::Lab => {
            let scale = match encoding {
                Encoding::Legacy16 => 65535.0 / 65280.0,
                Encoding::Full => 1.0,
            };
            lab_to_xyz([
                v[0] * scale * 100.0,
                v[1] * scale * 255.0 - 128.0,
                v[2] * scale * 255.0 - 128.0,
            ])
        },
    }
}

/// A table's connection-space input for D50 XYZ.
fn encode_pcs(pcs: Pcs, encoding: Encoding, xyz: [f64; 3]) -> [f64; 3] {
    match pcs {
        Pcs::Xyz => xyz.map(|x| (x * 32768.0 / 65535.0).clamp(0.0, 1.0)),
        Pcs::Lab => {
            let lab = xyz_to_lab(xyz);
            let scale = match encoding {
                Encoding::Legacy16 => 65280.0 / 65535.0,
                Encoding::Full => 1.0,
            };
            [
                (lab[0] / 100.0 * scale).clamp(0.0, 1.0),
                ((lab[1] + 128.0) / 255.0 * scale).clamp(0.0, 1.0),
                ((lab[2] + 128.0) / 255.0 * scale).clamp(0.0, 1.0),
            ]
        },
    }
}

/// sRGB (fractions of 1) as D50 XYZ: IEC 61966-2-1's transfer function,
/// then its primaries adapted to D50 by the Bradford transform.
fn srgb_to_xyz(rgb: [f64; 3]) -> [f64; 3] {
    const M: [[f64; 3]; 3] = [
        [0.436_074_7, 0.385_064_9, 0.143_080_4],
        [0.222_504_5, 0.716_878_6, 0.060_616_9],
        [0.013_932_2, 0.097_104_5, 0.714_173_3],
    ];
    let lin = rgb.map(|c| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.040_45 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    });
    [0, 1, 2].map(|i| M[i][0] * lin[0] + M[i][1] * lin[1] + M[i][2] * lin[2])
}

/// The connection-space step between a source and a destination: the
/// absolute intent's white-point scaling, or black-point compensation.
#[derive(Debug, Clone, Copy)]
struct Join {
    scale: [f64; 3],
    offset: [f64; 3],
}

impl Join {
    fn identity() -> Self {
        Self {
            scale: [1.0; 3],
            offset: [0.0; 3],
        }
    }

    /// The linear map in XYZ that takes `from` black to `to` black and keeps
    /// D50 white.
    fn black_points(from: [f64; 3], to: [f64; 3]) -> Self {
        let mut j = Self::identity();
        for i in 0..3 {
            let span = D50[i] - from[i];
            if span.abs() > 1e-9 {
                j.scale[i] = (D50[i] - to[i]) / span;
                j.offset[i] = to[i] - from[i] * j.scale[i];
            }
        }
        j
    }

    fn apply(&self, xyz: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|i| xyz[i] * self.scale[i] + self.offset[i])
    }
}

/// The connection-space step for `intent` from a source of white `src_white`
/// and black `src_black` to `dst`.
fn join(
    src_white: [f64; 3],
    src_chad: bool,
    src_black: impl FnOnce() -> [f64; 3],
    dst: &PressProfile,
    intent: RenderingIntent,
    bpc: bool,
) -> Result<Join, PressError> {
    if intent == RenderingIntent::AbsoluteColorimetric {
        // A `chad` tag holds the adaptation a v4 profile's media white went
        // through; scaling by `wtpt` alone would be wrong for either side.
        if dst.has_chad || src_chad {
            return fail(
                "an absolute colorimetric transform with a profile with a chad adaptation",
            );
        }
        let mut j = Join::identity();
        for i in 0..3 {
            j.scale[i] = src_white[i] / dst.white[i];
        }
        return Ok(j);
    }
    // ICC v4 perceptual and saturation tables are built to the reference
    // black, so their compensation is always on (ICC.1 §6.3.4.4).
    let forced =
        dst.is_v4() && matches!(intent, RenderingIntent::Perceptual | RenderingIntent::Saturation);
    if !bpc && !forced {
        return Ok(Join::identity());
    }
    let from = src_black();
    let to = dst.black_as_destination(intent);
    if (0..3).all(|i| (from[i] - to[i]).abs() < 1e-6) {
        return Ok(Join::identity());
    }
    Ok(Join::black_points(from, to))
}

/// Results of a transform kept for colours seen before: an image converts
/// the same few colours many times over.
struct Memo<const N: usize> {
    slots: Mutex<Vec<Option<([u8; N], [u8; 4])>>>,
}

impl<const N: usize> Memo<N> {
    const SLOTS: usize = 4096;

    fn new() -> Self {
        Self {
            slots: Mutex::new(vec![None; Self::SLOTS]),
        }
    }

    fn get_or(&self, key: [u8; N], f: impl FnOnce() -> [u8; 4]) -> [u8; 4] {
        let h = key
            .iter()
            .fold(0x811c_9dc5u32, |h, &b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
        let slot = h as usize % Self::SLOTS;
        if let Ok(slots) = self.slots.lock() {
            if let Some((k, v)) = slots[slot] {
                if k == key {
                    return v;
                }
            }
        }
        let v = f();
        if let Ok(mut slots) = self.slots.lock() {
            slots[slot] = Some((key, v));
        }
        v
    }
}

fn quantize(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Transforms built so far, keyed by the two profiles' contents, the intent
/// and the black-point flag, so a caller without a cache of its own reads a
/// profile pair once: the build reads both profiles and finds their black
/// points by 256 round trips through their tables. A profile that cannot be
/// used is remembered too, and reported once.
struct Built<T> {
    entries: Mutex<Vec<(BuildKey, Result<std::sync::Arc<T>, PressError>)>>,
}

type BuildKey = (u64, u64, RenderingIntent, bool);

impl<T> Built<T> {
    const KEPT: usize = 16;

    const fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }

    fn get_or_build(
        &self,
        key: BuildKey,
        build: impl FnOnce() -> Result<T, PressError>,
    ) -> Result<std::sync::Arc<T>, PressError> {
        if let Ok(entries) = self.entries.lock() {
            if let Some((_, built)) = entries.iter().find(|(k, _)| *k == key) {
                return built.clone();
            }
        }
        let built = build().map(std::sync::Arc::new);
        if let Err(e) = &built {
            log::warn!("an ICC profile could not be used for a CMYK transform: {e}");
        }
        if let Ok(mut entries) = self.entries.lock() {
            if entries.len() == Self::KEPT {
                drop(entries.remove(0));
            }
            entries.push((key, built.clone()));
        }
        built
    }
}

static CMYK_TO_CMYK: Built<CmykToCmyk> = Built::new();
static SRGB_TO_CMYK: Built<SrgbToCmyk> = Built::new();

/// CMYK through a source printer profile into a destination's CMYK, at the
/// 8-bit precision a plate holds.
pub(crate) struct CmykToCmyk {
    src: PressProfile,
    dst: PressProfile,
    intent: RenderingIntent,
    join: Join,
    memo: Memo<4>,
}

impl CmykToCmyk {
    pub(crate) fn new(
        src: &IccProfile,
        dst: &IccProfile,
        intent: RenderingIntent,
        bpc: bool,
    ) -> Result<Self, PressError> {
        let src = PressProfile::parse(src.bytes())?;
        let dst = PressProfile::parse(dst.bytes())?;
        if !dst.can_output() {
            return fail("the destination profile has no B2A0 table");
        }
        let join =
            join(src.white, src.has_chad, || src.black_as_source(intent), &dst, intent, bpc)?;
        Ok(Self {
            src,
            dst,
            intent,
            join,
            memo: Memo::new(),
        })
    }

    /// The transform for these profiles, intent and flag, built once per
    /// process for each (see [`Built`]).
    pub(crate) fn shared(
        src: &IccProfile,
        dst: &IccProfile,
        intent: RenderingIntent,
        bpc: bool,
    ) -> Result<std::sync::Arc<Self>, PressError> {
        let key = (src.content_hash(), dst.content_hash(), intent, bpc);
        CMYK_TO_CMYK.get_or_build(key, || Self::new(src, dst, intent, bpc))
    }

    pub(crate) fn convert(&self, cmyk: [f32; 4]) -> [f32; 4] {
        let key = cmyk.map(|v| quantize(f64::from(v)));
        let out = self.memo.get_or(key, || {
            let device = key.map(|v| f64::from(v) / 255.0);
            let xyz = self.join.apply(self.src.to_xyz(self.intent, device));
            self.dst.from_xyz(self.intent, xyz).map(quantize)
        });
        out.map(|v| f32::from(v) / 255.0)
    }
}

/// sRGB into a printer profile's CMYK, at 8-bit precision.
pub(crate) struct SrgbToCmyk {
    dst: PressProfile,
    intent: RenderingIntent,
    join: Join,
    memo: Memo<3>,
}

impl SrgbToCmyk {
    pub(crate) fn new(
        dst: &IccProfile,
        intent: RenderingIntent,
        bpc: bool,
    ) -> Result<Self, PressError> {
        let dst = PressProfile::parse(dst.bytes())?;
        if !dst.can_output() {
            return fail("the destination profile has no B2A0 table");
        }
        // sRGB's media white is D50 in the connection space, and its black
        // is the zero of its matrix.
        let join = join(D50, false, || [0.0; 3], &dst, intent, bpc)?;
        Ok(Self {
            dst,
            intent,
            join,
            memo: Memo::new(),
        })
    }

    /// The transform for this profile, intent and flag, built once per
    /// process for each (see [`Built`]).
    pub(crate) fn shared(
        dst: &IccProfile,
        intent: RenderingIntent,
        bpc: bool,
    ) -> Result<std::sync::Arc<Self>, PressError> {
        let key = (0, dst.content_hash(), intent, bpc);
        SRGB_TO_CMYK.get_or_build(key, || Self::new(dst, intent, bpc))
    }

    pub(crate) fn convert(&self, rgb: [f32; 3]) -> [f32; 4] {
        let key = rgb.map(|v| quantize(f64::from(v)));
        let out = self.memo.get_or(key, || {
            let xyz = self
                .join
                .apply(srgb_to_xyz(key.map(|v| f64::from(v) / 255.0)));
            self.dst.from_xyz(self.intent, xyz).map(quantize)
        });
        out.map(|v| f32::from(v) / 255.0)
    }
}

/// The synthetic printers of the integration tests (tags 0 and 1 only).
#[cfg(test)]
#[path = "../../tests/common/press_profiles.rs"]
#[allow(dead_code)]
mod press_profiles;

#[cfg(test)]
mod tests {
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
            (out[0] - 0.0).abs() < 1e-6
                && (out[1] - 0.25).abs() < 1e-6
                && (out[2] - 1.0).abs() < 1e-6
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
        let white =
            xyz_to_lab(decode_pcs(Pcs::Lab, Encoding::Legacy16, [65280.0 / 65535.0, 0.5, 0.5]));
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
}
