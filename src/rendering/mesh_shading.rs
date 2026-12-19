//! Mesh and function-based shadings (ISO 32000-1 §8.7.4.5.5–§8.7.4.5.8
//! and §8.7.4.5.2).
//!
//! tiny-skia's gradient shaders cover only the axial (Type 2) and radial
//! (Type 3) shadings. The remaining shading dictionary types carry an
//! explicit geometry stream (Types 4–7) or a colour function evaluated
//! over a domain rectangle (Type 1); none map onto a tiny-skia shader, so
//! they are rasterised here by hand:
//!
//! - **Type 4** free-form Gouraud triangles — a bit-packed vertex stream
//!   with a per-vertex edge flag that stitches triangles together.
//! - **Type 5** lattice-form Gouraud triangles — a flag-free vertex grid
//!   of `/VerticesPerRow` columns, tessellated row by row.
//! - **Type 6** Coons patch meshes — cubic-Bézier boundary patches with
//!   four corner colours, subdivided into a Gouraud grid.
//! - **Type 7** tensor-product patch meshes — like Type 6 but with four
//!   extra interior control points (bicubic surface).
//! - **Type 1** function-based shadings — a `/Function` sampled over the
//!   `/Domain` rectangle, mapped through `/Matrix`.
//!
//! Colours read from the stream (or produced by the shading's optional
//! `/Function`) are handed back to the caller through a `resolve_color`
//! closure so they travel the same colour-space resolution path (§8.6) as
//! every other painted colour. Triangles are filled with barycentric
//! interpolation of the per-vertex RGBA; patches interpolate the four
//! corner RGBAs bilinearly across the subdivision grid.
//!
//! All stream reads are bounded (a short/malformed stream stops decoding
//! and paints what was decoded so far) and every count is capped, so a
//! hostile or corrupt shading can neither panic nor hang — it simply
//! paints less. This mirrors the pre-existing "unsupported shading →
//! leave unpainted" behaviour when nothing at all can be decoded.

use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::Object;
use std::collections::HashMap;
use tiny_skia::{Mask, Pixmap, Transform};

pub(crate) use crate::functions::pdf_function::{
    eval_pdf_function, prepare_function, stitching_breakpoints, PreparedFunction,
};

/// Hard cap on the number of triangles rasterised for one shading. Meshes
/// this large are almost always malformed; the cap bounds worst-case work.
const MAX_TRIANGLES: usize = 4_000_000;
/// Hard cap on Coons/tensor patches decoded for one shading.
const MAX_PATCHES: usize = 500_000;
/// Upper bound on the per-patch subdivision grid (N×N cells).
const MAX_SUBDIV: usize = 10;
/// Upper bound on the Type 1 domain sampling grid (N×N nodes).
const MAX_TYPE1_GRID: usize = 128;

/// A colour resolver: maps colour-space components (already in the
/// shading's `/ColorSpace`) to straight-alpha RGBA. Supplied by the
/// renderer so mesh colours travel the standard §8.6 resolution path.
pub(crate) type ColorResolver<'a> = dyn Fn(&[f32]) -> Option<(f32, f32, f32, f32)> + 'a;

/// Entry point invoked from the `sh`/`render_shading` dispatcher for
/// shading types tiny-skia cannot express as a gradient shader.
///
/// `shading` is the shading dictionary; `shading_obj` is the full resolved
/// object (a stream for Types 4–7, whose bytes carry the geometry).
/// `transform` maps shading space to device space. `resolve_color` maps
/// colour-space components to RGBA. Returns `Ok(())` in every non-fatal
/// case — an unsupported bit depth or malformed stream logs and paints
/// nothing rather than erroring.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_mesh_shading(
    pixmap: &mut Pixmap,
    shading: &HashMap<String, Object>,
    shading_obj: &Object,
    shading_type: i64,
    transform: Transform,
    doc: &PdfDocument,
    clip_mask: Option<&Mask>,
    resolve_color: &ColorResolver<'_>,
) -> Result<()> {
    // The optional `/Function` remaps a single parametric value carried by
    // each vertex/patch corner (or, for Type 1, the 2-D domain point) into
    // the shading colour space's components. When absent the stream carries
    // the colour-space components directly.
    let function = shading
        .get("Function")
        .and_then(|f| doc.resolve_object(f).ok());

    // Resolve a set of stream/function colour components to RGBA, routing
    // through `/Function` first when present.
    //
    // `to_rgba` runs once per grid point — up to 129x129 for a Type 1 shading —
    // so anything the evaluation recomputes from the function object costs the
    // grid rather than being paid once. Work all of it out here: a type 0
    // function's sample stream, a type 4 function's compiled program, and the
    // same for every member of the array form.
    let prepared = match function.as_ref() {
        Some(f) => prepare_function(f, doc),
        None => PreparedFunction::Nothing,
    };

    let to_rgba = |comps: &[f32]| -> (f32, f32, f32, f32) {
        let cs_comps: Vec<f32> = match &function {
            Some(f) => {
                eval_pdf_function(f, doc, comps, &prepared).unwrap_or_else(|| comps.to_vec())
            },
            None => comps.to_vec(),
        };
        resolve_color(&cs_comps).unwrap_or((0.0, 0.0, 0.0, 1.0))
    };

    match shading_type {
        1 => render_function_based(pixmap, shading, transform, clip_mask, &to_rgba),
        4..=7 => {
            let data = match shading_obj.decode_stream_data() {
                Ok(d) => d,
                Err(e) => {
                    log::debug!("Mesh shading type {shading_type}: stream decode failed: {e}");
                    return Ok(());
                },
            };
            let params = match MeshParams::parse(shading) {
                Some(p) => p,
                None => {
                    log::debug!("Mesh shading type {shading_type}: missing/invalid stream params");
                    return Ok(());
                },
            };
            // §8.7.4.5.5 (and .6, .7): with a /Function each vertex carries
            // one parametric value t, "all linear interpolation within the
            // triangle mesh shall be done using the t values" and only then
            // does the function colour the result. Without one, the colour
            // components themselves interpolate.
            let parametric = function.is_some() && params.ncomps() == 1;
            match shading_type {
                4 | 5 => {
                    let tris = if shading_type == 4 {
                        decode_type4_stream(&data, &params, MAX_TRIANGLES)
                    } else {
                        decode_type5_stream(&data, &params, MAX_TRIANGLES)
                    };
                    let shade = if parametric {
                        Shade::parametric(
                            tris.iter()
                                .flatten()
                                .filter_map(|v| v.comps.first().copied()),
                            &to_rgba,
                        )
                    } else {
                        Shade::Colour(&to_rgba)
                    };
                    rasterize_raw_triangles(pixmap, &tris, transform, clip_mask, &shade);
                },
                6 | 7 => {
                    let is_tensor = shading_type == 7;
                    let patches = decode_patches(&data, is_tensor, &params, MAX_PATCHES);
                    let shade = if parametric {
                        Shade::parametric(
                            patches
                                .iter()
                                .flat_map(|p| p.colors.iter().filter_map(|c| c.first().copied())),
                            &to_rgba,
                        )
                    } else {
                        Shade::Colour(&to_rgba)
                    };
                    render_patches(pixmap, &patches, is_tensor, transform, clip_mask, &shade);
                },
                _ => unreachable!(),
            }
            Ok(())
        },
        other => {
            log::debug!("Unsupported shading type {other} in mesh renderer");
            Ok(())
        },
    }
}

// ===========================================================================
// Bit-packed stream reader (MSB-first, no per-field byte alignment).
// ===========================================================================

/// Sequential MSB-first bit reader over a byte slice. Every read is
/// bounded: once the cursor passes the end of the buffer, reads return
/// `None` and decoding stops gracefully.
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    /// Skip to the next byte boundary: a mesh vertex (Type 4/5) or patch
    /// (Type 6/7) occupies a whole number of bytes (§8.7.4.5.5), its last
    /// byte padded.
    fn align_to_byte(&mut self) {
        self.bit_pos = self.bit_pos.div_ceil(8) * 8;
    }

    /// Total bits remaining.
    fn remaining(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    /// Read `nbits` (0..=32) as an unsigned integer, MSB first. Returns
    /// `None` when fewer than `nbits` remain.
    fn read_bits(&mut self, nbits: u32) -> Option<u64> {
        let nbits = nbits as usize;
        if nbits == 0 {
            return Some(0);
        }
        if nbits > 32 || self.remaining() < nbits {
            return None;
        }
        let mut value: u64 = 0;
        for _ in 0..nbits {
            let byte = self.data[self.bit_pos >> 3];
            let bit = (byte >> (7 - (self.bit_pos & 7))) & 1;
            value = (value << 1) | bit as u64;
            self.bit_pos += 1;
        }
        Some(value)
    }
}

/// Map a raw `nbits`-wide unsigned integer onto `[lo, hi]` per a `/Decode`
/// pair (§8.7.4.5.5). `2^nbits - 1` is the maximum representable value.
fn decode_value(raw: u64, nbits: u32, lo: f32, hi: f32) -> f32 {
    let max = if nbits >= 64 {
        u64::MAX
    } else {
        (1u64 << nbits) - 1
    };
    if max == 0 {
        return lo;
    }
    let t = raw as f32 / max as f32;
    lo + t * (hi - lo)
}

// ===========================================================================
// Shared mesh stream parameters.
// ===========================================================================

/// Bit widths and the `/Decode` ranges shared by Types 4–7.
struct MeshParams {
    bits_per_flag: u32,
    bits_per_coord: u32,
    bits_per_comp: u32,
    /// `/VerticesPerRow` (Type 5 only; ignored otherwise).
    vertices_per_row: usize,
    /// `[x, y, c0, c1, ...]` decode ranges. `ncomps == decode.len() - 2`.
    decode: Vec<(f32, f32)>,
}

impl MeshParams {
    fn parse(shading: &HashMap<String, Object>) -> Option<Self> {
        let bits_per_coord = shading.get("BitsPerCoordinate")?.as_integer()? as u32;
        let bits_per_comp = shading.get("BitsPerComponent")?.as_integer()? as u32;
        // BitsPerFlag is absent on Type 5 lattices; default to a byte.
        let bits_per_flag = shading
            .get("BitsPerFlag")
            .and_then(|o| o.as_integer())
            .unwrap_or(8) as u32;
        if bits_per_coord == 0 || bits_per_coord > 32 || bits_per_comp == 0 || bits_per_comp > 32 {
            return None;
        }
        if bits_per_flag > 32 {
            return None;
        }
        let decode_arr = shading.get("Decode")?.as_array()?;
        let decode: Vec<(f32, f32)> = decode_arr
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (num(&c[0]), num(&c[1])))
            .collect();
        // Need at least the x and y ranges plus one colour component.
        if decode.len() < 3 {
            return None;
        }
        let vertices_per_row = shading
            .get("VerticesPerRow")
            .and_then(|o| o.as_integer())
            .unwrap_or(0)
            .max(0) as usize;
        Some(Self {
            bits_per_flag,
            bits_per_coord,
            bits_per_comp,
            vertices_per_row,
            decode,
        })
    }

    fn ncomps(&self) -> usize {
        self.decode.len() - 2
    }

    /// Read one `(x, y, comps)` vertex body (no flag) from the reader.
    fn read_vertex(&self, reader: &mut BitReader) -> Option<RawVertex> {
        let rx = reader.read_bits(self.bits_per_coord)?;
        let ry = reader.read_bits(self.bits_per_coord)?;
        let x = decode_value(rx, self.bits_per_coord, self.decode[0].0, self.decode[0].1);
        let y = decode_value(ry, self.bits_per_coord, self.decode[1].0, self.decode[1].1);
        let comps = self.read_color(reader)?;
        Some(RawVertex { x, y, comps })
    }

    /// Read the colour components (no coordinates) from the reader.
    fn read_color(&self, reader: &mut BitReader) -> Option<Vec<f32>> {
        let n = self.ncomps();
        let mut comps = Vec::with_capacity(n);
        for i in 0..n {
            let raw = reader.read_bits(self.bits_per_comp)?;
            let (lo, hi) = self.decode[2 + i];
            comps.push(decode_value(raw, self.bits_per_comp, lo, hi));
        }
        Some(comps)
    }
}

/// A vertex in shading space with its raw colour-space components.
#[derive(Clone, Debug)]
struct RawVertex {
    x: f32,
    y: f32,
    comps: Vec<f32>,
}

// ===========================================================================
// Type 4 — free-form Gouraud triangles.
// ===========================================================================

/// Decode a Type 4 free-form Gouraud-triangle stream into raw triangles.
/// The per-vertex edge flag stitches successive triangles: flag 0 starts a
/// fresh triangle (its two successors complete it); flags 1/2 reuse an edge
/// of the previous triangle (§8.7.4.5.5, Table 84).
fn decode_type4_stream(data: &[u8], p: &MeshParams, max_tris: usize) -> Vec<[RawVertex; 3]> {
    let mut reader = BitReader::new(data);
    let mut tris: Vec<[RawVertex; 3]> = Vec::new();
    // Previous triangle vertices (va, vb, vc) for shared-edge flags.
    let mut prev: Option<[RawVertex; 3]> = None;

    while reader.remaining() >= p.bits_per_flag as usize && tris.len() < max_tris {
        // Table 84: only the flag's two low bits count.
        let flag = match reader.read_bits(p.bits_per_flag) {
            Some(f) => f & 0b11,
            None => break,
        };
        let v = match p.read_vertex(&mut reader) {
            Some(v) => v,
            None => break,
        };
        reader.align_to_byte();

        let tri = if flag == 0 {
            // New triangle: read the two remaining vertices (their flags are
            // 0 per spec and are consumed and ignored).
            let _f2 = reader.read_bits(p.bits_per_flag);
            let v2 = match p.read_vertex(&mut reader) {
                Some(v) => v,
                None => break,
            };
            reader.align_to_byte();
            let _f3 = reader.read_bits(p.bits_per_flag);
            let v3 = match p.read_vertex(&mut reader) {
                Some(v) => v,
                None => break,
            };
            reader.align_to_byte();
            [v, v2, v3]
        } else {
            let prev_tri = match &prev {
                Some(t) => t,
                // A shared-edge flag with no predecessor is malformed; stop.
                None => break,
            };
            match flag {
                // Share the (vb, vc) edge of the previous triangle.
                1 => [prev_tri[1].clone(), prev_tri[2].clone(), v],
                // Share the (va, vc) edge of the previous triangle.
                2 => [prev_tri[0].clone(), prev_tri[2].clone(), v],
                _ => break,
            }
        };

        prev = Some(tri.clone());
        tris.push(tri);
    }
    tris
}

// ===========================================================================
// Type 5 — lattice-form Gouraud triangles.
// ===========================================================================

/// Decode a Type 5 lattice-form stream (no flags) into raw triangles.
/// Vertices are read row by row (`/VerticesPerRow` columns); each pair of
/// adjacent rows forms a strip of two triangles per cell (§8.7.4.5.6).
fn decode_type5_stream(data: &[u8], p: &MeshParams, max_tris: usize) -> Vec<[RawVertex; 3]> {
    let vpr = p.vertices_per_row;
    if vpr < 2 {
        return Vec::new();
    }
    let mut reader = BitReader::new(data);
    let mut tris: Vec<[RawVertex; 3]> = Vec::new();
    let mut prev_row: Option<Vec<RawVertex>> = None;

    loop {
        // Read a full row; a short final row ends the mesh.
        let mut row = Vec::with_capacity(vpr);
        for _ in 0..vpr {
            match p.read_vertex(&mut reader) {
                Some(v) => row.push(v),
                None => break,
            }
            reader.align_to_byte();
        }
        if row.len() < vpr {
            break;
        }
        if let Some(top) = &prev_row {
            for i in 0..vpr - 1 {
                if tris.len() + 2 > max_tris {
                    return tris;
                }
                // Two triangles per lattice cell.
                tris.push([top[i].clone(), top[i + 1].clone(), row[i].clone()]);
                tris.push([top[i + 1].clone(), row[i + 1].clone(), row[i].clone()]);
            }
        }
        prev_row = Some(row);
    }
    tris
}

// ===========================================================================
// Types 6 & 7 — Coons / tensor-product patches.
// ===========================================================================

type Pt = (f32, f32);

/// A decoded patch: 12 boundary control points (`p1..p12`), 4 interior
/// points (`p13..p16`, tensor only; zeroed for Coons) and 4 corner colour
/// component arrays (`c1..c4`).
struct Patch {
    boundary: [Pt; 12],
    interior: [Pt; 4],
    colors: [Vec<f32>; 4],
}

/// Decode a Type 6 (Coons) or Type 7 (tensor) patch stream. Shared-edge
/// flags reuse four boundary points and two corner colours of the previous
/// patch (§8.7.4.5.7 Table 85 / §8.7.4.5.8 Table 86).
fn decode_patches(data: &[u8], is_tensor: bool, p: &MeshParams, max_patches: usize) -> Vec<Patch> {
    let mut reader = BitReader::new(data);
    let mut patches: Vec<Patch> = Vec::new();
    let mut prev: Option<Patch> = None;
    let total_points = if is_tensor { 16 } else { 12 };

    let read_point = |r: &mut BitReader| -> Option<Pt> {
        let rx = r.read_bits(p.bits_per_coord)?;
        let ry = r.read_bits(p.bits_per_coord)?;
        Some((
            decode_value(rx, p.bits_per_coord, p.decode[0].0, p.decode[0].1),
            decode_value(ry, p.bits_per_coord, p.decode[1].0, p.decode[1].1),
        ))
    };

    while reader.remaining() >= p.bits_per_flag as usize && patches.len() < max_patches {
        // Table 85/86: only the flag's two low bits count.
        let flag = match reader.read_bits(p.bits_per_flag) {
            Some(f) => f & 0b11,
            None => break,
        };

        let mut boundary = [(0.0f32, 0.0f32); 12];
        let mut interior = [(0.0f32, 0.0f32); 4];
        let mut colors: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

        // Index of the first freshly-read boundary point and colour.
        let (start_pt, start_color) = if flag == 0 {
            (0usize, 0usize)
        } else {
            let prev_patch = match &prev {
                Some(pp) => pp,
                None => break,
            };
            // Reuse four boundary points and two corner colours of the
            // previous patch, selected by the shared-edge flag.
            let (pts, cols): ([usize; 4], [usize; 2]) = match flag {
                1 => ([3, 4, 5, 6], [1, 2]),
                2 => ([6, 7, 8, 9], [2, 3]),
                3 => ([9, 10, 11, 0], [3, 0]),
                _ => break,
            };
            for (dst, &src) in pts.iter().enumerate() {
                boundary[dst] = prev_patch.boundary[src];
            }
            colors[0] = prev_patch.colors[cols[0]].clone();
            colors[1] = prev_patch.colors[cols[1]].clone();
            (4usize, 2usize)
        };

        // Read the remaining boundary points.
        let mut ok = true;
        for slot in boundary.iter_mut().take(12).skip(start_pt) {
            match read_point(&mut reader) {
                Some(pt) => *slot = pt,
                None => {
                    ok = false;
                    break;
                },
            }
        }
        // Tensor patches carry four extra interior points after the
        // boundary; Coons patches do not.
        if ok && is_tensor && total_points == 16 {
            for slot in interior.iter_mut() {
                match read_point(&mut reader) {
                    Some(pt) => *slot = pt,
                    None => {
                        ok = false;
                        break;
                    },
                }
            }
        }
        if ok {
            for slot in colors.iter_mut().take(4).skip(start_color) {
                match p.read_color(&mut reader) {
                    Some(c) => *slot = c,
                    None => {
                        ok = false;
                        break;
                    },
                }
            }
        }
        if !ok {
            break;
        }
        // Each patch starts on a byte boundary, as pdf.js reads them.
        reader.align_to_byte();

        let patch = Patch {
            boundary,
            interior,
            colors,
        };
        // Keep a copy for the next patch's shared-edge reference.
        prev = Some(Patch {
            boundary: patch.boundary,
            interior: patch.interior,
            colors: patch.colors.clone(),
        });
        patches.push(patch);
    }
    patches
}

/// Cubic Bézier point at parameter `t` over four control points.
fn bezier(p0: Pt, p1: Pt, p2: Pt, p3: Pt, t: f32) -> Pt {
    let mt = 1.0 - t;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * t;
    let b2 = 3.0 * mt * t * t;
    let b3 = t * t * t;
    (
        b0 * p0.0 + b1 * p1.0 + b2 * p2.0 + b3 * p3.0,
        b0 * p0.1 + b1 * p1.1 + b2 * p2.1 + b3 * p3.1,
    )
}

/// Evaluate a tensor-product (Type 7) patch surface at `(s, t)`.
/// The 16 control points map onto a 4×4 grid; the surface is the bicubic
/// Bézier combination.
fn tensor_surface(b: &[Pt; 12], interior: &[Pt; 4], s: f32, t: f32) -> Pt {
    // 4×4 control grid `g[row][col]` = p(col, row): row → t (bottom..top),
    // col → s. The stream order is p00 p01 p02 p03 p13 p23 p33 p32 p31 p30
    // p20 p10 then the interior p11 p12 p22 p21 (§8.7.4.5.8, Table 85), so
    // stream points 13..16 are p11, p12, p22, p21.
    let g: [[Pt; 4]; 4] = [
        [b[0], b[11], b[10], b[9]],             // row0 (bottom): p00 p10 p20 p30
        [b[1], interior[0], interior[3], b[8]], // row1: p01 p11 p21 p31
        [b[2], interior[1], interior[2], b[7]], // row2: p02 p12 p22 p32
        [b[3], b[4], b[5], b[6]],               // row3 (top): p03 p13 p23 p33
    ];
    let bt = bernstein(t);
    let bs = bernstein(s);
    let mut x = 0.0;
    let mut y = 0.0;
    for (r, brow) in g.iter().enumerate() {
        for (c, pt) in brow.iter().enumerate() {
            let w = bt[r] * bs[c];
            x += w * pt.0;
            y += w * pt.1;
        }
    }
    (x, y)
}

/// Cubic Bernstein basis weights at `t`.
#[inline]
fn bernstein(t: f32) -> [f32; 4] {
    let mt = 1.0 - t;
    [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t]
}

/// Evaluate a Coons patch surface point at `(s, t)` directly from the 12
/// boundary control points (bilinearly-blended Coons formula).
fn coons_point(b: &[Pt; 12], s: f32, t: f32) -> Pt {
    let left = bezier(b[0], b[1], b[2], b[3], t);
    let right = bezier(b[9], b[8], b[7], b[6], t);
    let bottom = bezier(b[0], b[11], b[10], b[9], s);
    let top = bezier(b[3], b[4], b[5], b[6], s);
    let (p1, p4, p7, p10) = (b[0], b[3], b[6], b[9]);
    let blend = |lb: f32, rb: f32, bb: f32, tb: f32, c1: f32, c4: f32, c7: f32, c10: f32| -> f32 {
        (1.0 - t) * bb + t * tb + (1.0 - s) * lb + s * rb
            - ((1.0 - s) * (1.0 - t) * c1 + s * (1.0 - t) * c10 + (1.0 - s) * t * c4 + s * t * c7)
    };
    (
        blend(left.0, right.0, bottom.0, top.0, p1.0, p4.0, p7.0, p10.0),
        blend(left.1, right.1, bottom.1, top.1, p1.1, p4.1, p7.1, p10.1),
    )
}

/// How a mesh's per-vertex values become a pixel's colour.
enum Shade<'a> {
    /// The vertices carry colour components: resolve each vertex and blend
    /// the colours.
    Colour(&'a dyn Fn(&[f32]) -> (f32, f32, f32, f32)),
    /// The vertices carry the parametric value t: blend t, then colour it
    /// through the function, tabulated over the mesh's range of t as pdf.js
    /// and MuPDF do.
    Parametric {
        table: Vec<(f32, f32, f32, f32)>,
        lo: f32,
        hi: f32,
    },
}

/// Entries in a parametric mesh's colour table.
const SHADE_TABLE_SIZE: usize = 256;

impl<'a> Shade<'a> {
    /// Tabulate `to_rgba` over the range `ts` spans.
    fn parametric(
        ts: impl Iterator<Item = f32>,
        to_rgba: &dyn Fn(&[f32]) -> (f32, f32, f32, f32),
    ) -> Self {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for t in ts.filter(|t| t.is_finite()) {
            lo = lo.min(t);
            hi = hi.max(t);
        }
        if lo > hi {
            (lo, hi) = (0.0, 0.0);
        }
        let last = (SHADE_TABLE_SIZE - 1) as f32;
        let table = (0..SHADE_TABLE_SIZE)
            .map(|i| to_rgba(&[lo + (hi - lo) * i as f32 / last]))
            .collect();
        Shade::Parametric { table, lo, hi }
    }

    /// The value a vertex carries into the interpolation.
    fn vertex(&self, comps: &[f32]) -> (f32, f32, f32, f32) {
        match self {
            Shade::Colour(to_rgba) => to_rgba(comps),
            Shade::Parametric { .. } => (comps.first().copied().unwrap_or(0.0), 0.0, 0.0, 1.0),
        }
    }

    /// The colour of an interpolated value.
    fn pixel(&self, v: (f32, f32, f32, f32)) -> (f32, f32, f32, f32) {
        match self {
            Shade::Colour(_) => v,
            Shade::Parametric { table, lo, hi } => {
                let last = table.len() - 1;
                let x = if hi > lo {
                    ((v.0 - lo) / (hi - lo)).clamp(0.0, 1.0) * last as f32
                } else {
                    0.0
                };
                let i = (x.floor() as usize).min(last);
                let j = (i + 1).min(last);
                let f = x - i as f32;
                let (a, b) = (table[i], table[j]);
                (
                    a.0 + (b.0 - a.0) * f,
                    a.1 + (b.1 - a.1) * f,
                    a.2 + (b.2 - a.2) * f,
                    a.3 + (b.3 - a.3) * f,
                )
            },
        }
    }
}

/// Rasterise decoded patches by subdividing each into an adaptive N×N grid
/// of Gouraud cells. Corner values are resolved once per patch and
/// interpolated bilinearly across the grid.
fn render_patches(
    pixmap: &mut Pixmap,
    patches: &[Patch],
    is_tensor: bool,
    transform: Transform,
    clip_mask: Option<&Mask>,
    shade: &Shade<'_>,
) {
    let (w, h) = (pixmap.width() as f32, pixmap.height() as f32);
    for patch in patches {
        // Resolve the four corner values once.
        let c = [
            shade.vertex(&patch.colors[0]),
            shade.vertex(&patch.colors[1]),
            shade.vertex(&patch.colors[2]),
            shade.vertex(&patch.colors[3]),
        ];

        // Adaptive subdivision from the device-space size of the corners.
        let corners = [
            patch.boundary[0],
            patch.boundary[3],
            patch.boundary[6],
            patch.boundary[9],
        ];
        let dev: Vec<Pt> = corners.iter().map(|&p| map_pt(transform, p)).collect();
        let mut extent = 0.0f32;
        for i in 0..dev.len() {
            for j in i + 1..dev.len() {
                let d = ((dev[i].0 - dev[j].0).powi(2) + (dev[i].1 - dev[j].1).powi(2)).sqrt();
                extent = extent.max(d);
            }
        }
        // Skip patches wholly outside the canvas (cheap corner test).
        if dev
            .iter()
            .all(|p| p.0 < 0.0 || p.0 > w || p.1 < 0.0 || p.1 > h)
            && !bbox_intersects_canvas(&dev, w, h)
        {
            continue;
        }
        let n = ((extent / 16.0).ceil() as usize).clamp(1, MAX_SUBDIV);

        // Precompute grid nodes: device point + bilinear RGBA per (i, j).
        let node = |i: usize, j: usize| -> ((f32, f32), (f32, f32, f32, f32)) {
            let s = i as f32 / n as f32;
            let t = j as f32 / n as f32;
            let sp = if is_tensor {
                tensor_surface(&patch.boundary, &patch.interior, s, t)
            } else {
                coons_point(&patch.boundary, s, t)
            };
            let dp = map_pt(transform, sp);
            // Bilinear corner-colour blend: c1@(0,0) c2@(0,1) c3@(1,1) c4@(1,0).
            let col = bilerp_rgba(c[0], c[1], c[2], c[3], s, t);
            (dp, col)
        };

        for i in 0..n {
            for j in 0..n {
                let (p00, c00) = node(i, j);
                let (p10, c10) = node(i + 1, j);
                let (p01, c01) = node(i, j + 1);
                let (p11, c11) = node(i + 1, j + 1);
                let tri = |a, b, c, pixmap: &mut Pixmap| {
                    fill_gouraud_triangle_shaded(pixmap, clip_mask, a, b, c, shade)
                };
                tri((p00, c00), (p10, c10), (p11, c11), pixmap);
                tri((p00, c00), (p11, c11), (p01, c01), pixmap);
            }
        }
    }
}

/// Bilinear blend of four RGBA corners. `s`, `t` in `[0, 1]`; corners map
/// c1@(0,0), c2@(0,1), c3@(1,1), c4@(1,0).
fn bilerp_rgba(
    c1: (f32, f32, f32, f32),
    c2: (f32, f32, f32, f32),
    c3: (f32, f32, f32, f32),
    c4: (f32, f32, f32, f32),
    s: f32,
    t: f32,
) -> (f32, f32, f32, f32) {
    let w1 = (1.0 - s) * (1.0 - t);
    let w2 = (1.0 - s) * t;
    let w3 = s * t;
    let w4 = s * (1.0 - t);
    (
        w1 * c1.0 + w2 * c2.0 + w3 * c3.0 + w4 * c4.0,
        w1 * c1.1 + w2 * c2.1 + w3 * c3.1 + w4 * c4.1,
        w1 * c1.2 + w2 * c2.2 + w3 * c3.2 + w4 * c4.2,
        w1 * c1.3 + w2 * c2.3 + w3 * c3.3 + w4 * c4.3,
    )
}

// ===========================================================================
// Type 1 — function-based shading.
// ===========================================================================

/// Render a function-based (Type 1) shading: evaluate `/Function` over the
/// `/Domain` rectangle on an adaptive grid, map each node through `/Matrix`
/// then the shading→device transform, and fill the grid cells as Gouraud
/// quads (§8.7.4.5.2).
fn render_function_based(
    pixmap: &mut Pixmap,
    shading: &HashMap<String, Object>,
    transform: Transform,
    clip_mask: Option<&Mask>,
    to_rgba: &dyn Fn(&[f32]) -> (f32, f32, f32, f32),
) -> Result<()> {
    // Domain [x0 x1 y0 y1], default [0 1 0 1].
    let (dx0, dx1, dy0, dy1) = shading
        .get("Domain")
        .and_then(|o| o.as_array())
        .filter(|a| a.len() >= 4)
        .map(|a| (num(&a[0]), num(&a[1]), num(&a[2]), num(&a[3])))
        .unwrap_or((0.0, 1.0, 0.0, 1.0));

    // Matrix maps domain space to the shading's target coordinate space.
    let matrix = shading
        .get("Matrix")
        .and_then(|o| o.as_array())
        .filter(|a| a.len() >= 6)
        .map(|a| {
            [
                num(&a[0]),
                num(&a[1]),
                num(&a[2]),
                num(&a[3]),
                num(&a[4]),
                num(&a[5]),
            ]
        })
        .unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    // Map a domain point → device point (Matrix then shading→device CTM).
    let map_domain = |u: f32, v: f32| -> Pt {
        let sx = matrix[0] * u + matrix[2] * v + matrix[4];
        let sy = matrix[1] * u + matrix[3] * v + matrix[5];
        map_pt(transform, (sx, sy))
    };

    // Grid resolution from the device extent of the domain corners.
    let corners = [
        map_domain(dx0, dy0),
        map_domain(dx1, dy0),
        map_domain(dx1, dy1),
        map_domain(dx0, dy1),
    ];
    let mut extent = 0.0f32;
    for i in 0..corners.len() {
        for j in i + 1..corners.len() {
            let d = ((corners[i].0 - corners[j].0).powi(2) + (corners[i].1 - corners[j].1).powi(2))
                .sqrt();
            extent = extent.max(d);
        }
    }
    let n = (extent.ceil() as usize).clamp(2, MAX_TYPE1_GRID);

    // Precompute the (device point, RGBA) grid.
    let mut grid: Vec<((f32, f32), (f32, f32, f32, f32))> = Vec::with_capacity((n + 1) * (n + 1));
    for i in 0..=n {
        for j in 0..=n {
            let u = dx0 + (dx1 - dx0) * (i as f32 / n as f32);
            let v = dy0 + (dy1 - dy0) * (j as f32 / n as f32);
            // `to_rgba` runs the `/Function` on the 2-D domain point.
            let rgba = to_rgba(&[u, v]);
            grid.push((map_domain(u, v), rgba));
        }
    }
    let at = |i: usize, j: usize| grid[i * (n + 1) + j];
    for i in 0..n {
        for j in 0..n {
            let a = at(i, j);
            let b = at(i + 1, j);
            let c = at(i + 1, j + 1);
            let d = at(i, j + 1);
            fill_gouraud_triangle(pixmap, clip_mask, a, b, c);
            fill_gouraud_triangle(pixmap, clip_mask, a, c, d);
        }
    }
    Ok(())
}

// ===========================================================================
// Rasterisation.
// ===========================================================================

/// Resolve each raw triangle's per-vertex colour and rasterise it with
/// barycentric colour interpolation.
fn rasterize_raw_triangles(
    pixmap: &mut Pixmap,
    tris: &[[RawVertex; 3]],
    transform: Transform,
    clip_mask: Option<&Mask>,
    shade: &Shade<'_>,
) {
    for tri in tris {
        let mut verts = [((0.0f32, 0.0f32), (0.0f32, 0.0f32, 0.0f32, 0.0f32)); 3];
        for (k, rv) in tri.iter().enumerate() {
            verts[k] = (map_pt(transform, (rv.x, rv.y)), shade.vertex(&rv.comps));
        }
        fill_gouraud_triangle_shaded(pixmap, clip_mask, verts[0], verts[1], verts[2], shade);
    }
}

/// Map a shading-space point through the shading→device transform.
#[inline]
fn map_pt(transform: Transform, p: Pt) -> Pt {
    let mut pt = tiny_skia::Point { x: p.0, y: p.1 };
    transform.map_point(&mut pt);
    (pt.x, pt.y)
}

/// True when the device bounding box of the corner points overlaps the
/// canvas rectangle `[0, w] × [0, h]`.
fn bbox_intersects_canvas(corners: &[Pt], w: f32, h: f32) -> bool {
    let (mut minx, mut miny, mut maxx, mut maxy) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in corners {
        minx = minx.min(x);
        miny = miny.min(y);
        maxx = maxx.max(x);
        maxy = maxy.max(y);
    }
    minx <= w && maxx >= 0.0 && miny <= h && maxy >= 0.0
}

type ColoredVertex = ((f32, f32), (f32, f32, f32, f32));

/// Barycentric-interpolated triangle fill directly into the pixmap's
/// premultiplied RGBA buffer, honouring the clip mask. Colours are
/// straight-alpha RGBA per vertex.
fn fill_gouraud_triangle(
    pixmap: &mut Pixmap,
    clip_mask: Option<&Mask>,
    v0: ColoredVertex,
    v1: ColoredVertex,
    v2: ColoredVertex,
) {
    let identity = |_: &[f32]| (0.0, 0.0, 0.0, 0.0);
    fill_gouraud_triangle_shaded(pixmap, clip_mask, v0, v1, v2, &Shade::Colour(&identity));
}

/// [`fill_gouraud_triangle`] with each pixel's interpolated value passed
/// through `shade` before it is painted.
fn fill_gouraud_triangle_shaded(
    pixmap: &mut Pixmap,
    clip_mask: Option<&Mask>,
    v0: ColoredVertex,
    v1: ColoredVertex,
    v2: ColoredVertex,
    shade: &Shade<'_>,
) {
    let width = pixmap.width() as i32;
    let height = pixmap.height() as i32;
    if width == 0 || height == 0 {
        return;
    }
    let (p0, c0) = v0;
    let (p1, c1) = v1;
    let (p2, c2) = v2;

    // Device-space bounding box, clamped to the canvas.
    let minx = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
    let maxx = p0.0.max(p1.0).max(p2.0).ceil().min(width as f32) as i32;
    let miny = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as i32;
    let maxy = p0.1.max(p1.1).max(p2.1).ceil().min(height as f32) as i32;
    if minx >= maxx || miny >= maxy {
        return;
    }

    // Barycentric denominator; a degenerate (zero-area) triangle is skipped.
    let denom = (p1.1 - p2.1) * (p0.0 - p2.0) + (p2.0 - p1.0) * (p0.1 - p2.1);
    if denom.abs() < 1e-9 {
        return;
    }
    let inv_denom = 1.0 / denom;

    let mask_data = clip_mask.map(|m| m.data());
    let dest = pixmap.data_mut();

    for py in miny..maxy {
        for px in minx..maxx {
            let fx = px as f32 + 0.5;
            let fy = py as f32 + 0.5;
            let w0 = ((p1.1 - p2.1) * (fx - p2.0) + (p2.0 - p1.0) * (fy - p2.1)) * inv_denom;
            let w1 = ((p2.1 - p0.1) * (fx - p2.0) + (p0.0 - p2.0) * (fy - p2.1)) * inv_denom;
            let w2 = 1.0 - w0 - w1;
            // Small epsilon so shared edges between adjacent triangles fill.
            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                continue;
            }

            let (r, g, b, mut a) = shade.pixel((
                w0 * c0.0 + w1 * c1.0 + w2 * c2.0,
                w0 * c0.1 + w1 * c1.1 + w2 * c2.1,
                w0 * c0.2 + w1 * c1.2 + w2 * c2.2,
                w0 * c0.3 + w1 * c1.3 + w2 * c2.3,
            ));
            if a <= 0.0 {
                continue;
            }
            let pixel_idx = (py * width + px) as usize;
            if let Some(md) = mask_data {
                if let Some(&m) = md.get(pixel_idx) {
                    a *= m as f32 / 255.0;
                    if a <= 0.0 {
                        continue;
                    }
                }
            }
            blend_premul(dest, pixel_idx * 4, r, g, b, a);
        }
    }
}

/// Source-over blend of a straight-alpha colour into a premultiplied RGBA8
/// destination pixel.
#[inline]
fn blend_premul(dest: &mut [u8], off: usize, r: f32, g: f32, b: f32, a: f32) {
    if off + 3 >= dest.len() {
        return;
    }
    let a = a.clamp(0.0, 1.0);
    let sr = r.clamp(0.0, 1.0) * a;
    let sg = g.clamp(0.0, 1.0) * a;
    let sb = b.clamp(0.0, 1.0) * a;
    let inv = 1.0 - a;
    let dr = dest[off] as f32 / 255.0;
    let dg = dest[off + 1] as f32 / 255.0;
    let db = dest[off + 2] as f32 / 255.0;
    let da = dest[off + 3] as f32 / 255.0;
    dest[off] = ((sr + dr * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
    dest[off + 1] = ((sg + dg * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
    dest[off + 2] = ((sb + db * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
    dest[off + 3] = ((a + da * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
}

// ===========================================================================
// Small numeric helpers.
// ===========================================================================

/// Numeric coercion for `Object` (Integer or Real → f32; else 0).
fn num(o: &Object) -> f32 {
    o.as_real()
        .map(|v| v as f32)
        .or_else(|| o.as_integer().map(|i| i as f32))
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    /// Sixteen control points on a regular grid, p(i, j) = (100 i / 3, 100 j / 3),
    /// in the stream order of §8.7.4.5.8 make the surface the identity map:
    /// the interior points p11 p12 p22 p21 must land in their own cells.
    #[test]
    fn test_a_tensor_patch_on_a_regular_grid_is_the_identity_map() {
        let p = |i: f32, j: f32| (100.0 * i / 3.0, 100.0 * j / 3.0);
        let boundary: [Pt; 12] = [
            p(0.0, 0.0),
            p(0.0, 1.0),
            p(0.0, 2.0),
            p(0.0, 3.0),
            p(1.0, 3.0),
            p(2.0, 3.0),
            p(3.0, 3.0),
            p(3.0, 2.0),
            p(3.0, 1.0),
            p(3.0, 0.0),
            p(2.0, 0.0),
            p(1.0, 0.0),
        ];
        let interior: [Pt; 4] = [p(1.0, 1.0), p(1.0, 2.0), p(2.0, 2.0), p(2.0, 1.0)];
        for &(s, t) in &[(0.25, 0.75), (0.75, 0.25), (0.5, 0.5), (0.1, 0.9)] {
            let (x, y) = tensor_surface(&boundary, &interior, s, t);
            assert!(
                (x - 100.0 * s).abs() < 1e-3 && (y - 100.0 * t).abs() < 1e-3,
                "{s} {t}: {x} {y}"
            );
        }
    }

    use super::*;
    use crate::functions::pdf_function::{eval_type2, type2_power};

    /// Table 40: x^N is the ordinary power for an integer N, negative x
    /// included; a non-integer N or a zero base under a negative N gives 0
    /// where the power is undefined.
    #[test]
    fn test_type2_power() {
        assert_eq!(type2_power(-0.5, 2.0), 0.25);
        assert_eq!(type2_power(-0.5, 3.0), -0.125);
        assert_eq!(type2_power(0.25, 0.5), 0.5);
        assert_eq!(type2_power(-0.25, 0.5), 0.0);
        assert_eq!(type2_power(0.0, -1.0), 0.0);
        assert_eq!(type2_power(2.0, 1.0), 2.0);
    }

    #[test]
    fn bit_reader_reads_msb_first_and_bounds() {
        // 0b1011_0010, 0b1100_0000
        let data = [0b1011_0010u8, 0b1100_0000u8];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read_bits(1), Some(1));
        assert_eq!(r.read_bits(3), Some(0b011));
        assert_eq!(r.read_bits(4), Some(0b0010));
        assert_eq!(r.read_bits(2), Some(0b11));
        // Two bits left after this (the trailing zeros); asking for more
        // than remain returns None.
        assert_eq!(r.read_bits(8), None);
    }

    #[test]
    fn decode_value_maps_endpoints() {
        // 8-bit: 0 → lo, 255 → hi, midpoint ≈ centre.
        assert!((decode_value(0, 8, -2.0, 2.0) - (-2.0)).abs() < 1e-6);
        assert!((decode_value(255, 8, -2.0, 2.0) - 2.0).abs() < 1e-6);
        assert!((decode_value(128, 8, 0.0, 1.0) - 0.5019608).abs() < 1e-4);
    }

    /// §8.7.4.5.5: each vertex is padded to a whole byte, and a flag's two
    /// low bits are the flag.
    #[test]
    fn type4_vertices_are_byte_aligned_and_flags_masked() {
        let params = MeshParams {
            bits_per_flag: 2,
            bits_per_coord: 8,
            bits_per_comp: 8,
            vertices_per_row: 0,
            decode: vec![(0.0, 255.0), (0.0, 255.0), (0.0, 1.0)],
        };
        // 2 + 8 + 8 + 8 = 26 bits per vertex, padded to 32.
        let mut bytes = Vec::new();
        for (x, y) in [(10u32, 10u32), (20, 10), (15, 20)] {
            bytes.extend_from_slice(&((x << 22) | (y << 14)).to_be_bytes());
        }
        let tris = decode_type4_stream(&bytes, &params, 10);
        assert_eq!(tris.len(), 1);
        assert!((tris[0][2].x - 15.0).abs() < 1e-3 && (tris[0][2].y - 20.0).abs() < 1e-3);

        let params = MeshParams {
            bits_per_flag: 8,
            ..params
        };
        let mut bytes = vec![4u8, 10, 10, 0];
        bytes.extend_from_slice(&[0, 20, 10, 0, 0, 15, 20, 0]);
        assert_eq!(decode_type4_stream(&bytes, &params, 10).len(), 1, "flag 4 is flag 0");
    }

    /// Build a minimal Type 4 vertex stream by hand and confirm the decoder
    /// reconstructs the two triangles (one fresh, one edge-shared).
    #[test]
    fn type4_stream_decodes_flags_and_triangles() {
        // 8 bits per flag/coord/component; 1 colour component.
        // Decode: x∈[0,1] y∈[0,1] c∈[0,1].
        let params = MeshParams {
            bits_per_flag: 8,
            bits_per_coord: 8,
            bits_per_comp: 8,
            vertices_per_row: 0,
            decode: vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        };
        // Helper to push a vertex: flag, x, y, c (all bytes).
        let mut bytes: Vec<u8> = Vec::new();
        let mut push_v = |flag: u8, x: u8, y: u8, c: u8| {
            bytes.extend_from_slice(&[flag, x, y, c]);
        };
        // First triangle: three flag-0 vertices.
        push_v(0, 0, 0, 0); // (0,0) colour 0
        push_v(0, 255, 0, 255); // (1,0) colour 1
        push_v(0, 0, 255, 128); // (0,1) colour ~0.5
                                // Second triangle: flag 1 reuses edge (vb, vc) of the first.
        push_v(1, 255, 255, 255); // (1,1) colour 1

        let tris = decode_type4_stream(&bytes, &params, 100);
        assert_eq!(tris.len(), 2, "expected two triangles");
        // First triangle corners.
        assert!((tris[0][0].x - 0.0).abs() < 1e-4 && (tris[0][0].y - 0.0).abs() < 1e-4);
        assert!((tris[0][1].x - 1.0).abs() < 1e-4);
        assert!((tris[0][2].y - 1.0).abs() < 1e-4);
        // Shared triangle: first two vertices are the previous vb, vc.
        assert!((tris[1][0].x - 1.0).abs() < 1e-4); // prev vb = (1,0)
        assert!((tris[1][1].y - 1.0).abs() < 1e-4); // prev vc = (0,1)
        assert!((tris[1][2].x - 1.0).abs() < 1e-4 && (tris[1][2].y - 1.0).abs() < 1e-4);
    }

    /// A Type 5 lattice of 2 rows × 3 columns tessellates into 4 triangles.
    #[test]
    fn type5_lattice_tessellates_rows() {
        let params = MeshParams {
            bits_per_flag: 8,
            bits_per_coord: 8,
            bits_per_comp: 8,
            vertices_per_row: 3,
            decode: vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        };
        let mut bytes: Vec<u8> = Vec::new();
        // Row 0 (y=0): three vertices at x=0,0.5,1.
        for &x in &[0u8, 128, 255] {
            bytes.extend_from_slice(&[x, 0, 0]); // x, y=0, colour
        }
        // Row 1 (y=1): three vertices.
        for &x in &[0u8, 128, 255] {
            bytes.extend_from_slice(&[x, 255, 255]);
        }
        let tris = decode_type5_stream(&bytes, &params, 100);
        // (vpr-1) cells × 2 triangles = 4.
        assert_eq!(tris.len(), 4);
    }

    /// Barycentric colour interpolation: a triangle with red/green/blue
    /// corners yields the exact vertex colour at each corner and a mixed
    /// colour near the centroid.
    #[test]
    fn gouraud_triangle_interpolates_colours() {
        let mut pixmap = Pixmap::new(10, 10).unwrap();
        let v0 = ((1.0, 1.0), (1.0, 0.0, 0.0, 1.0)); // red
        let v1 = ((8.0, 1.0), (0.0, 1.0, 0.0, 1.0)); // green
        let v2 = ((1.0, 8.0), (0.0, 0.0, 1.0, 1.0)); // blue
        fill_gouraud_triangle(&mut pixmap, None, v0, v1, v2);
        let data = pixmap.data();
        let px = |x: usize, y: usize| {
            let o = (y * 10 + x) * 4;
            (data[o], data[o + 1], data[o + 2], data[o + 3])
        };
        // Near v0 corner → mostly red.
        let (r, g, b, a) = px(1, 1);
        assert!(a > 0, "corner must be painted");
        assert!(r > g && r > b, "near red corner should be reddish: {r},{g},{b}");
    }

    /// §8.7.4.5.5: with a function, t interpolates across the triangle and
    /// the function colours the result — a red → green → blue function is
    /// green halfway along, where blending the vertex colours gives purple.
    #[test]
    fn test_parametric_shade_colours_the_interpolated_t() {
        let rgb = |c: &[f32]| {
            let t = c[0];
            if t <= 0.5 {
                (1.0 - 2.0 * t, 2.0 * t, 0.0, 1.0)
            } else {
                (0.0, 2.0 - 2.0 * t, 2.0 * t - 1.0, 1.0)
            }
        };
        let shade = Shade::parametric([0.0, 1.0, 1.0].into_iter(), &rgb);
        let (r, g, b, a) = shade.pixel(shade.vertex(&[0.5]));
        assert!(g > 0.95 && r < 0.05 && b < 0.05 && a == 1.0, "({r}, {g}, {b})");

        let mut pixmap = Pixmap::new(20, 20).unwrap();
        fill_gouraud_triangle_shaded(
            &mut pixmap,
            None,
            ((0.0, 10.0), shade.vertex(&[0.0])),
            ((20.0, 0.0), shade.vertex(&[1.0])),
            ((20.0, 20.0), shade.vertex(&[1.0])),
            &shade,
        );
        let o = (10 * 20 + 10) * 4;
        let (r, g, b) = (pixmap.data()[o], pixmap.data()[o + 1], pixmap.data()[o + 2]);
        assert!(g > 200 && r < 40 && b < 40, "({r}, {g}, {b})");
    }

    /// A mesh whose vertices all carry one t tabulates one colour.
    #[test]
    fn test_parametric_shade_of_a_single_t() {
        let grey = |c: &[f32]| (c[0], c[0], c[0], 1.0);
        let shade = Shade::parametric([0.3, 0.3].into_iter(), &grey);
        let (r, ..) = shade.pixel(shade.vertex(&[0.3]));
        assert!((r - 0.3).abs() < 1e-6, "{r}");
    }

    /// A degenerate (collinear) triangle must paint nothing and not panic.
    #[test]
    fn degenerate_triangle_is_skipped() {
        let mut pixmap = Pixmap::new(8, 8).unwrap();
        let c = (1.0, 1.0, 1.0, 1.0);
        fill_gouraud_triangle(&mut pixmap, None, ((0.0, 0.0), c), ((4.0, 4.0), c), ((8.0, 8.0), c));
        assert!(pixmap.data().iter().all(|&b| b == 0), "no pixels painted");
    }

    /// End-to-end: decode a hand-built Type 4 stream and rasterise it
    /// through the full triangle path into a pixmap, asserting the shaded
    /// region actually receives non-background pixels.
    #[test]
    fn type4_renders_non_background_pixels() {
        let params = MeshParams {
            bits_per_flag: 8,
            bits_per_coord: 8,
            bits_per_comp: 8,
            vertices_per_row: 0,
            // Coordinates decode into the 0..40 device range directly.
            decode: vec![(0.0, 40.0), (0.0, 40.0), (0.0, 1.0)],
        };
        // One big triangle covering a chunk of a 50×50 canvas, solid red.
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&[0, 0, 0, 255]); // flag0 (0,0) c=1
        bytes.extend_from_slice(&[0, 255, 0, 255]); // flag0 (40,0) c=1
        bytes.extend_from_slice(&[0, 128, 255, 255]); // flag0 (20,40) c=1

        let tris = decode_type4_stream(&bytes, &params, 100);
        assert_eq!(tris.len(), 1);

        let mut pixmap = Pixmap::new(50, 50).unwrap();
        // Resolver maps a single component to a red-scaled colour.
        let to_rgba = |c: &[f32]| -> (f32, f32, f32, f32) {
            let v = c.first().copied().unwrap_or(0.0);
            (v, 0.0, 0.0, 1.0)
        };
        rasterize_raw_triangles(
            &mut pixmap,
            &tris,
            Transform::identity(),
            None,
            &Shade::Colour(&to_rgba),
        );

        // The triangle centroid (~20,13) must be painted red.
        let data = pixmap.data();
        let o = (13 * 50 + 20) * 4;
        assert!(data[o] > 100, "shaded region should be red, got r={}", data[o]);
        assert!(data[o + 3] > 0, "shaded region should be opaque");
        // A corner well outside the triangle stays background (transparent).
        let corner = (48 * 50 + 48) * 4;
        assert_eq!(data[corner + 3], 0, "outside triangle stays background");
    }

    /// Minimal PDF document used purely as a `&PdfDocument` argument.
    /// `eval_pdf_function` touches it only to resolve `Reference` objects;
    /// the fixtures below are inline, so any successfully-parsed PDF works.
    fn fixture_doc() -> PdfDocument {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"%PDF-1.4\n");
        let cat_off = buf.len();
        buf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let pages_off = buf.len();
        buf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
        let xref_off = buf.len();
        buf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
        buf.extend_from_slice(format!("{:010} 00000 n \n", cat_off).as_bytes());
        buf.extend_from_slice(format!("{:010} 00000 n \n", pages_off).as_bytes());
        buf.extend_from_slice(
            format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_off)
                .as_bytes(),
        );
        PdfDocument::from_bytes(buf).expect("fixture PDF parses")
    }

    /// Sampled (Type 0) function stream: 2 inputs, 2×2 grid, 8-bit RGB
    /// samples — red, green, blue, yellow at the four grid corners.
    fn sampled_rgb_function() -> Object {
        let mut dict = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(0));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(1.0),
                Object::Real(0.0),
                Object::Real(1.0),
            ]),
        );
        dict.insert(
            "Range".to_string(),
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(1.0),
                Object::Real(0.0),
                Object::Real(1.0),
                Object::Real(0.0),
                Object::Real(1.0),
            ]),
        );
        dict.insert(
            "Size".to_string(),
            Object::Array(vec![Object::Integer(2), Object::Integer(2)]),
        );
        dict.insert("BitsPerSample".to_string(), Object::Integer(8));
        // Sample order: (0,0) (1,0) (0,1) (1,1).
        let samples: [u8; 12] = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        Object::Stream {
            dict,
            data: bytes::Bytes::copy_from_slice(&samples),
        }
    }

    /// A type 4 PostScript calculator function: 1 input, 3 outputs, so the
    /// program leaves exactly `/Range`-many values on the stack.
    fn calculator_rgb_function() -> Object {
        let mut dict = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(4));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]),
        );
        dict.insert(
            "Range".to_string(),
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(1.0),
                Object::Real(0.0),
                Object::Real(1.0),
                Object::Real(0.0),
                Object::Real(1.0),
            ]),
        );
        // x -> (x, 1 - x, 0.5): a red-to-green ramp at constant blue.
        let program = b"{ dup 1 exch sub 0.5 }";
        Object::Stream {
            dict,
            data: bytes::Bytes::copy_from_slice(program),
        }
    }

    /// The same function with its program **`/FlateDecode`-compressed**, which
    /// is the shape the cache exists for and which no test exercised.
    ///
    /// Names this as one of two test weaknesses that must not be
    /// repeated: the type-0 hoist's fixture carried no `/Filter`, *"so the
    /// decode under test is a 12-byte memcpy: no test exercises the compressed
    /// stream the optimisation exists for"*. [`calculator_rgb_function`] above
    /// repeats it — its 22-byte program is stored raw. Every real type-4
    /// function in a print workflow is compressed, and inflating one per
    /// sample point is the cost being removed, so the counter assertions are
    /// worth far more over this fixture than over a memcpy.
    fn compressed_calculator_rgb_function() -> Object {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;

        let Object::Stream { dict, data } = calculator_rgb_function() else {
            panic!("the helper returns a stream");
        };
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&data).expect("compress");
        let compressed = encoder.finish().expect("finish");
        assert_ne!(
            compressed.as_slice(),
            &data[..],
            "the fixture must actually be compressed, or it measures the same \
             memcpy the uncompressed one does"
        );

        let mut dict = dict;
        dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));
        dict.insert("Length".to_string(), Object::Integer(compressed.len() as i64));
        Object::Stream {
            dict,
            data: bytes::Bytes::from(compressed),
        }
    }

    /// A compressed type-4 program is inflated and compiled **once**.
    ///
    /// The uncompressed sibling below pins the same property, but over a
    /// 22-byte memcpy; this one pins it over the inflate that is the actual
    /// cost.
    #[test]
    fn test_a_compressed_type4_program_is_compiled_once() {
        let doc = fixture_doc();
        let func = compressed_calculator_rgb_function();

        let before = crate::functions::compile_count();
        let prepared = prepare_function(&func, &doc);
        let after_prepare = crate::functions::compile_count();
        assert_eq!(
            after_prepare - before,
            1,
            "preparing a /FlateDecode type-4 function inflates and compiles it \
             exactly once"
        );

        for i in 0..64 {
            eval_pdf_function(&func, &doc, &[i as f32 / 63.0], &prepared).expect("evaluates");
        }
        assert_eq!(
            crate::functions::compile_count(),
            after_prepare,
            "64 evaluations of a compressed program must not inflate it again; \
             on a 129x129 shading grid that was one inflate per sample point \
            "
        );
    }

    /// **The control that makes the counter mean something.** The unprepared
    /// path really does compile once per evaluation.
    ///
    /// Without this, `compiled_once` above is satisfied by a counter that never
    /// moves at all — a `note_compile()` deleted, an instrumentation feature
    /// switched off, a cache that silently returns a stale program. There is no
    /// revert gate available here (the cache this pins landed before this
    /// release and reverting it is not a hunk), so the counter has to prove its
    /// own liveness: N evaluations on the fallback path must cost N compiles,
    /// which is the defect an earlier report reports, reproduced on demand.
    #[test]
    fn test_the_unprepared_path_recompiles_once_per_evaluation() {
        let doc = fixture_doc();
        let func = compressed_calculator_rgb_function();

        let before = crate::functions::compile_count();
        const N: usize = 16;
        for i in 0..N {
            eval_pdf_function(
                &func,
                &doc,
                &[i as f32 / (N - 1) as f32],
                &PreparedFunction::Nothing,
            )
            .expect("evaluates");
        }
        assert_eq!(
            crate::functions::compile_count() - before,
            N,
            "the fallback path must inflate and compile on every call — that is \
             what `prepare_function` removes, and if this does not hold the \
             compile-once assertions above are measuring a counter that cannot \
             move"
        );
    }

    /// **The control.** Compression must not change the answer.
    ///
    /// Without this the assertion above would pass on a build that failed to
    /// inflate at all and compiled an empty program once.
    #[test]
    fn test_a_compressed_type4_program_evaluates_like_its_plain_form() {
        let doc = fixture_doc();
        let plain = calculator_rgb_function();
        let packed = compressed_calculator_rgb_function();
        let plain_prepared = prepare_function(&plain, &doc);
        let packed_prepared = prepare_function(&packed, &doc);

        for i in 0..17 {
            let x = i as f32 / 16.0;
            let a = eval_pdf_function(&plain, &doc, &[x], &plain_prepared).expect("plain");
            let b = eval_pdf_function(&packed, &doc, &[x], &packed_prepared).expect("packed");
            assert_eq!(a, b, "compression changed the result at x = {x}");
            assert!((b[0] - x).abs() < 1e-5, "x = {x}: got {b:?}");
        }
    }

    /// The point of the whole change: a type 4 function is compiled **once**
    /// per function object, not once per evaluation.
    ///
    /// [`crate::functions::Program`]'s own documentation says to compile once
    /// and evaluate many times, and a Type 1 shading evaluates its function at
    /// up to 129x129 grid points, so recompiling inside the loop made the cost
    /// of the program proportional to the grid. The compile counter is what
    /// makes that observable — timing would be flaky and would not say *why*.
    #[test]
    fn test_type4_program_is_compiled_once_per_function_object() {
        let doc = fixture_doc();
        let func = calculator_rgb_function();

        let before = crate::functions::compile_count();
        let prepared = prepare_function(&func, &doc);
        let after_prepare = crate::functions::compile_count();
        assert_eq!(
            after_prepare - before,
            1,
            "preparing the function compiles its program exactly once"
        );

        for i in 0..64 {
            let x = i as f32 / 63.0;
            eval_pdf_function(&func, &doc, &[x], &prepared).expect("evaluates");
        }
        assert_eq!(
            crate::functions::compile_count(),
            after_prepare,
            "64 evaluations must not compile the program again; that is the \
             defect — the program was decoded and recompiled on every call"
        );
    }

    /// The prepared path and the per-call path must agree on every input.
    /// A cache that returned a stale or wrong program would still compile once
    /// and pass the counter assertion above, so the values are pinned too.
    #[test]
    fn test_type4_prepared_program_matches_the_per_call_compile() {
        let doc = fixture_doc();
        let func = calculator_rgb_function();
        let prepared = prepare_function(&func, &doc);

        for i in 0..17 {
            let x = i as f32 / 16.0;
            let fast = eval_pdf_function(&func, &doc, &[x], &prepared).expect("fast path");
            let slow = eval_pdf_function(&func, &doc, &[x], &PreparedFunction::Nothing)
                .expect("fallback path");
            assert_eq!(fast, slow, "paths diverge at x = {x}");
            assert_eq!(fast.len(), 3);
            assert!((fast[0] - x).abs() < 1e-5, "x = {x}: got {fast:?}");
            assert!((fast[1] - (1.0 - x)).abs() < 1e-5, "x = {x}: got {fast:?}");
            assert!((fast[2] - 0.5).abs() < 1e-5, "x = {x}: got {fast:?}");
        }
    }

    /// The array form gets the same treatment. It had no benefit from the
    /// type-0 hoist either and cost n times the old price, because each member
    /// was evaluated with no prepared entry at all.
    #[test]
    fn each_member_of_a_function_array_is_prepared_once() {
        let doc = fixture_doc();
        let func = Object::Array(vec![calculator_rgb_function(), calculator_rgb_function()]);

        let before = crate::functions::compile_count();
        let prepared = prepare_function(&func, &doc);
        for i in 0..32 {
            eval_pdf_function(&func, &doc, &[i as f32 / 31.0], &prepared).expect("evaluates");
        }
        assert_eq!(
            crate::functions::compile_count() - before,
            2,
            "two array members, each compiled once, at its first evaluation"
        );
    }

    /// A function whose program does not compile must not become a hard error
    /// at preparation time. It falls back to the per-call path, which reports
    /// the failure exactly as it did before — the cache is an optimisation and
    /// must not change which documents render.
    #[test]
    fn test_uncompilable_type4_function_still_falls_back() {
        let doc = fixture_doc();
        let mut dict = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(4));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]),
        );
        dict.insert("Range".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
        let func = Object::Stream {
            dict,
            data: bytes::Bytes::copy_from_slice(b"{ this is not postscript"),
        };

        let prepared = prepare_function(&func, &doc);
        assert!(
            matches!(prepared, PreparedFunction::Nothing),
            "a program that does not compile prepares to Nothing"
        );
        assert!(
            eval_pdf_function(&func, &doc, &[0.5], &prepared).is_none(),
            "and the evaluation still reports the failure"
        );
    }

    /// Type 2 has nothing to hoist, and must keep evaluating exactly as
    /// before — the tree gives it `Nothing` and that is not a fallback, it is
    /// the whole story for it.
    #[test]
    fn test_exponential_function_needs_no_preparation() {
        let doc = fixture_doc();
        let mut dict = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(2));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]),
        );
        dict.insert("C0".to_string(), Object::Array(vec![Object::Real(0.0)]));
        dict.insert("C1".to_string(), Object::Array(vec![Object::Real(1.0)]));
        dict.insert("N".to_string(), Object::Integer(1));
        let func = Object::Dictionary(dict);

        let prepared = prepare_function(&func, &doc);
        assert!(matches!(prepared, PreparedFunction::Nothing));
        let out = eval_pdf_function(&func, &doc, &[0.25], &prepared).expect("evaluates");
        assert!((out[0] - 0.25).abs() < 1e-5, "got {out:?}");
    }

    /// A stitching function's own functions are prepared too: evaluating a
    /// type 3 over a type 4 many times compiles the program once, at its
    /// first evaluation, not at every evaluation.
    #[test]
    fn test_stitched_calculator_is_compiled_once() {
        let doc = fixture_doc();
        let mut sub = HashMap::new();
        sub.insert("FunctionType".to_string(), Object::Integer(4));
        sub.insert("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
        sub.insert("Range".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
        let sub = Object::Stream {
            dict: sub,
            data: bytes::Bytes::copy_from_slice(b"{ 1 exch sub }"),
        };
        let mut dict = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(3));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]),
        );
        dict.insert("Functions".to_string(), Object::Array(vec![sub]));
        dict.insert("Bounds".to_string(), Object::Array(vec![]));
        dict.insert(
            "Encode".to_string(),
            Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]),
        );
        let func = Object::Dictionary(dict);

        let prepared = prepare_function(&func, &doc);
        assert!(matches!(prepared, PreparedFunction::Stitched(_)));
        let before = crate::functions::compile_count();
        for i in 0..32 {
            let out = eval_pdf_function(&func, &doc, &[i as f32 / 31.0], &prepared).unwrap();
            assert!((out[0] - (1.0 - i as f32 / 31.0)).abs() < 1e-4);
        }
        assert_eq!(crate::functions::compile_count(), before + 1, "compiled once");
    }

    /// A stitching function that lists one sampled function many times
    /// decodes only the pieces its inputs reach, each once, however many
    /// times it is evaluated.
    #[test]
    fn test_stitched_pieces_are_prepared_when_first_reached() {
        let doc = fixture_doc();
        let mut sub = HashMap::new();
        sub.insert("FunctionType".to_string(), Object::Integer(0));
        sub.insert("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
        sub.insert("Range".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
        sub.insert("Size".to_string(), Object::Array(vec![Object::Integer(2)]));
        sub.insert("BitsPerSample".to_string(), Object::Integer(8));
        let sub = Object::Stream {
            dict: sub,
            data: bytes::Bytes::copy_from_slice(&[0, 255]),
        };
        let pieces = 500;
        let mut dict = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(3));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]),
        );
        dict.insert("Functions".to_string(), Object::Array(vec![sub; pieces]));
        dict.insert(
            "Bounds".to_string(),
            Object::Array(
                (1..pieces)
                    .map(|i| Object::Real(i as f64 / pieces as f64))
                    .collect(),
            ),
        );
        dict.insert(
            "Encode".to_string(),
            Object::Array(
                (0..pieces)
                    .flat_map(|_| [Object::Real(0.0), Object::Real(1.0)])
                    .collect(),
            ),
        );
        let func = Object::Dictionary(dict);

        let prepared = prepare_function(&func, &doc);
        let PreparedFunction::Stitched(entries) = &prepared else {
            panic!("a stitching function has an entry per piece");
        };
        assert_eq!(entries.len(), pieces);
        let decoded = || {
            entries
                .iter()
                .filter(|e| matches!(e.get(), Some(PreparedFunction::Sampled(_))))
                .count()
        };
        assert_eq!(decoded(), 0, "nothing is decoded before it is evaluated");
        for _ in 0..3 {
            let last = eval_pdf_function(&func, &doc, &[0.999], &prepared).unwrap();
            assert!(last[0] > 0.0);
            assert!(eval_pdf_function(&func, &doc, &[0.0], &prepared).is_some());
        }
        assert_eq!(decoded(), 2, "the two pieces reached, once each");
    }

    /// The prepared-bytes fast path and the per-call decode fallback must
    /// agree on every input, and both must yield the grid's interpolated
    /// values — a wrong or empty prepared buffer reads as all-zero samples
    /// (`read_bits_at` → `unwrap_or(0)`) and fails the expected values.
    #[test]
    fn type0_prepared_bytes_matches_per_call_decode() {
        let doc = fixture_doc();
        let func = sampled_rgb_function();
        let prepared = prepare_function(&func, &doc);

        let cases: &[([f32; 2], [f32; 3])] = &[
            ([0.0, 0.0], [1.0, 0.0, 0.0]),
            ([1.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0], [0.0, 0.0, 1.0]),
            ([1.0, 1.0], [1.0, 1.0, 0.0]),
            ([0.5, 0.5], [0.5, 0.5, 0.25]),
            ([0.25, 0.75], [0.375, 0.25, 0.5625]),
        ];
        for (inputs, expected) in cases {
            let fast =
                eval_pdf_function(&func, &doc, inputs, &prepared).expect("fast path evaluates");
            let slow = eval_pdf_function(&func, &doc, inputs, &PreparedFunction::Nothing)
                .expect("fallback path evaluates");
            assert_eq!(fast, slow, "paths diverge at {inputs:?}");
            assert_eq!(fast.len(), 3);
            for (o, (&got, &want)) in fast.iter().zip(expected).enumerate() {
                assert!(
                    (got - want).abs() < 1e-4,
                    "output {o} at {inputs:?}: got {got}, want {want}"
                );
            }
        }
    }

    /// End-to-end: a Type 1 shading whose `/Function` is a sampled stream
    /// goes through the hoisted-bytes path in `render_mesh_shading`; every
    /// probed pixel must match a per-point fallback evaluation of the same
    /// function.
    #[test]
    fn type1_shading_renders_sampled_function_via_prepared_bytes() {
        let doc = fixture_doc();
        let func = sampled_rgb_function();

        let mut shading = HashMap::new();
        shading.insert("ShadingType".to_string(), Object::Integer(1));
        shading.insert(
            "Domain".to_string(),
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(1.0),
                Object::Real(0.0),
                Object::Real(1.0),
            ]),
        );
        shading.insert(
            "Matrix".to_string(),
            Object::Array(vec![
                Object::Real(16.0),
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(16.0),
                Object::Real(0.0),
                Object::Real(0.0),
            ]),
        );
        shading.insert("Function".to_string(), func.clone());

        let mut pixmap = Pixmap::new(16, 16).unwrap();
        let resolve = |c: &[f32]| -> Option<(f32, f32, f32, f32)> {
            Some((
                c.first().copied().unwrap_or(0.0),
                c.get(1).copied().unwrap_or(0.0),
                c.get(2).copied().unwrap_or(0.0),
                1.0,
            ))
        };
        render_mesh_shading(
            &mut pixmap,
            &shading,
            &Object::Dictionary(shading.clone()),
            1,
            Transform::identity(),
            &doc,
            None,
            &resolve,
        )
        .unwrap();

        let data = pixmap.data();
        for &(px, py) in &[(4usize, 4usize), (12, 4), (4, 12), (12, 12), (8, 8)] {
            let (u, v) = ((px as f32 + 0.5) / 16.0, (py as f32 + 0.5) / 16.0);
            let want = eval_pdf_function(&func, &doc, &[u, v], &PreparedFunction::Nothing)
                .expect("fallback path evaluates");
            let o = (py * 16 + px) * 4;
            assert_eq!(data[o + 3], 255, "pixel ({px},{py}) must be opaque");
            for (ch, &w) in want.iter().enumerate().take(3) {
                let got = data[o + ch] as f32 / 255.0;
                assert!(
                    (got - w).abs() < 8.0 / 255.0,
                    "pixel ({px},{py}) channel {ch}: got {got}, want {w}"
                );
            }
        }
    }

    /// Type 2 exponential function evaluates the endpoint interpolation.
    #[test]
    fn type2_function_interpolates() {
        let mut dict = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(2));
        dict.insert(
            "C0".to_string(),
            Object::Array(vec![Object::Real(0.0), Object::Real(0.0), Object::Real(0.0)]),
        );
        dict.insert(
            "C1".to_string(),
            Object::Array(vec![Object::Real(1.0), Object::Real(0.5), Object::Real(0.0)]),
        );
        dict.insert("N".to_string(), Object::Integer(1));
        let doc = fixture_doc();
        let out = eval_type2(&dict, &doc, &[0.5]).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] - 0.25).abs() < 1e-6);
        assert!((out[2] - 0.0).abs() < 1e-6);
    }

    // ========================================================================
    // An earlier report(1) — function nesting is bounded
    // ========================================================================

    /// A document whose objects 3.. are the supplied bodies, so a function can
    /// reference another object — or itself.
    fn doc_with_objects(bodies: &[&str]) -> PdfDocument {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets = Vec::new();
        offsets.push(buf.len());
        buf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets.push(buf.len());
        buf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
        for (i, body) in bodies.iter().enumerate() {
            offsets.push(buf.len());
            buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 3).as_bytes());
        }
        let xref_off = buf.len();
        let n = offsets.len() + 1;
        buf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        buf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n")
                .as_bytes(),
        );
        PdfDocument::from_bytes(buf).expect("fixture PDF parses")
    }

    fn object(doc: &PdfDocument, id: u32) -> Object {
        doc.resolve_object(&Object::Reference(crate::object::ObjectRef { id, gen: 0 }))
            .expect("object resolves")
    }

    /// A stitching function that reaches itself must return, not recurse until
    /// the stack is gone.
    ///
    /// Nothing in §7.10 bounds the nesting, so the limit is ours and says so
    /// at `MAX_FUNCTION_DEPTH`. What makes it necessary rather than tidy is the
    /// crate's `panic = "abort"`: an overflowed stack is a `SIGSEGV`, which a
    /// host cannot catch, so the failure is a dead process rather than a
    /// rejected file. This test passing at all is the assertion — on the
    /// unfixed tree it does not fail, it aborts the runner.
    #[test]
    fn test_self_referential_stitching_function_is_bounded() {
        let doc = doc_with_objects(&[
            "<< /FunctionType 3 /Domain [0 1] /Functions [3 0 R] /Bounds [] /Encode [0 1] >>",
        ]);
        let func = object(&doc, 3);
        assert!(
            eval_pdf_function(&func, &doc, &[0.5], &PreparedFunction::Nothing).is_none(),
            "a function that reaches itself must be refused, not followed"
        );
    }

    /// Two functions that reference each other are the same defect wearing a
    /// second object number.
    #[test]
    fn test_mutually_referential_pair_is_bounded() {
        let doc = doc_with_objects(&[
            "<< /FunctionType 3 /Domain [0 1] /Functions [4 0 R] /Bounds [] /Encode [0 1] >>",
            "<< /FunctionType 3 /Domain [0 1] /Functions [3 0 R] /Bounds [] /Encode [0 1] >>",
        ]);
        let func = object(&doc, 3);
        assert!(eval_pdf_function(&func, &doc, &[0.5], &PreparedFunction::Nothing).is_none());
    }

    /// **The counter-case, and the plan calls it essential.** A cap set too low
    /// silently breaks valid files, which is the same failure class as
    /// rejecting a legal `/Size [131072]`. A legitimately nested stitching
    /// function three levels deep must still evaluate.
    #[test]
    fn test_legally_nested_stitching_function_three_deep_still_evaluates() {
        let doc = doc_with_objects(&[
            // 3 → 4 → 5 → 6, the last an ordinary exponential.
            "<< /FunctionType 3 /Domain [0 1] /Functions [4 0 R] /Bounds [] /Encode [0 1] >>",
            "<< /FunctionType 3 /Domain [0 1] /Functions [5 0 R] /Bounds [] /Encode [0 1] >>",
            "<< /FunctionType 3 /Domain [0 1] /Functions [6 0 R] /Bounds [] /Encode [0 1] >>",
            "<< /FunctionType 2 /Domain [0 1] /C0 [0.0] /C1 [1.0] /N 1 >>",
        ]);
        let func = object(&doc, 3);
        let out = eval_pdf_function(&func, &doc, &[0.25], &PreparedFunction::Nothing)
            .expect("a three-deep legal nest must evaluate");
        assert_eq!(out.len(), 1);
        assert!(
            (out[0] - 0.25).abs() < 1e-4,
            "the nest must carry the exponential's value through, got {out:?}"
        );
    }

    /// An array of functions nests too, and recursing through it is the other
    /// unbounded path.
    #[test]
    fn test_self_referential_function_array_is_bounded() {
        let doc = doc_with_objects(&["[ 3 0 R ]"]);
        let func = object(&doc, 3);
        assert!(eval_pdf_function(&func, &doc, &[0.5], &PreparedFunction::Nothing).is_none());
    }

    /// The same cycles through a prepared tree: each level prepares its
    /// member when first reached, and evaluation still stops at the depth
    /// bound.
    #[test]
    fn test_self_referential_functions_with_prepared_trees_are_bounded() {
        for objects in [
            &["<< /FunctionType 3 /Domain [0 1] /Functions [3 0 R] /Bounds [] /Encode [0 1] >>"][..],
            &["[ 3 0 R ]"][..],
        ] {
            let doc = doc_with_objects(objects);
            let func = object(&doc, 3);
            let prepared = prepare_function(&func, &doc);
            assert!(eval_pdf_function(&func, &doc, &[0.5], &prepared).is_none());
        }
    }
}
