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

use crate::cache::MutexExt;
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::Object;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tiny_skia::{Mask, Pixmap, Transform};

pub(crate) use crate::functions::pdf_function::{
    eval_pdf_function, exponential_entries, prepare_function, prepare_within,
    stitching_breakpoints, PreparedFunction, Room,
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

/// What the mesh and function-based shadings of one page may still cost.
///
/// A shading is painted again for every `sh` and every fill with its pattern, and
/// each of its triangles may cover the page, so a cap for one shading does not
/// bound a page. One unit is a bit read.
pub(crate) struct MeshBudget {
    left: AtomicU64,
}

/// Units one page may spend: over a hundred layers of a 300 dpi A4 page.
const MAX_MESH_WORK: u64 = 1 << 32;
/// Units for a pixel of a triangle, of which a row it reaches costs one more.
const PIXEL_WORK: u64 = 2;
/// Units for a triangle beside its pixels.
const TRIANGLE_WORK: u64 = 16;
/// Units for a cell of a patch beside its two triangles: four points of its surface.
const CELL_WORK: u64 = 32;
/// Units for a colour worked out from its components, beside the steps of the
/// calculator functions run for it.
const COLOUR_WORK: u64 = 64;

impl Default for MeshBudget {
    fn default() -> Self {
        Self::of(MAX_MESH_WORK)
    }
}

impl MeshBudget {
    fn of(work: u64) -> Self {
        Self {
            left: AtomicU64::new(work),
        }
    }

    /// Take `work`; when less is left, say so, once, and refuse from then on.
    pub(crate) fn take(&self, work: u64) -> bool {
        let left = self.left.load(Ordering::Relaxed);
        // Nothing left is how a spent one is known.
        let rest = left.checked_sub(work).filter(|rest| *rest > 0);
        self.left.store(rest.unwrap_or(0), Ordering::Relaxed);
        if rest.is_none() && left > 0 {
            crate::rendering::page_renderer::report_skipped(
                "the shadings and graphics states of the page cost more than a page's budget; \
                 not all of them are used"
                    .to_string(),
            );
        }
        rest.is_some()
    }

    pub(crate) fn is_spent(&self) -> bool {
        self.left.load(Ordering::Relaxed) == 0
    }
}

/// A colour resolver: maps colour-space components (already in the
/// shading's `/ColorSpace`) to straight-alpha RGBA. Supplied by the
/// renderer so mesh colours travel the standard §8.6 resolution path.
pub(crate) type ColorResolver<'a> = dyn Fn(&[f32]) -> Option<(f32, f32, f32, f32)> + 'a;

/// How many distinct features a one-input shading function can have
/// across its domain, and whether it is a stitching function: the
/// `/Functions` count of a type 3 function (§7.10.4, `true`), the first
/// `/Size` of a type 0 sampled function (§7.10.2, `false`), the largest
/// of those across an array of functions, and `(0, false)` for the
/// smooth types (2 and 4).
fn feature_count(func: &Object, doc: &PdfDocument) -> (usize, bool) {
    match func {
        // As evaluation takes an array: of no more than these, and of no array.
        Object::Array(items) if items.len() > crate::limits::MAX_COLOUR_COMPONENTS => (0, false),
        Object::Array(items) => items
            .iter()
            .filter_map(|f| doc.resolve_shared(f).ok())
            .filter(|f| f.as_array().is_none())
            .map(|f| feature_count(&f, doc))
            .max()
            .unwrap_or((0, false)),
        _ => {
            let Some(dict) = func.as_dict() else {
                return (0, false);
            };
            let entry = |key: &str| dict.get(key).and_then(|o| doc.resolve_shared(o).ok());
            match dict.get("FunctionType").and_then(|o| o.as_integer()) {
                Some(3) => (
                    entry("Functions")
                        .and_then(|f| f.as_array().map(|a| a.len()))
                        .unwrap_or(0),
                    true,
                ),
                Some(0) => (
                    entry("Size")
                        .and_then(|s| {
                            s.as_array()
                                .and_then(|a| a.first())
                                .and_then(|o| o.as_integer())
                        })
                        .map(|n| n.max(0) as usize)
                        .unwrap_or(0),
                    false,
                ),
                _ => (0, false),
            }
        },
    }
}

/// The `/Function` of a shading, prepared to be asked for many colours.
pub(crate) struct ShadingFunction {
    function: std::sync::Arc<Object>,
    prepared: PreparedFunction,
    /// How many pieces or samples it has, and whether it is a stitching function.
    pub(crate) features: (usize, bool),
    /// Where it jumps, for each pair of ends that was asked for.
    jumps: std::sync::Mutex<HashMap<[u64; 2], std::sync::Arc<[f64]>>>,
    room: Room,
}

/// What one function or piece looked at for a jump costs of the room: the entry it may leave
/// behind, and the reading of its numbers.
const JUMP_SEARCH_BYTES: usize = 64;

impl ShadingFunction {
    /// The function `stated` is or refers to, within `room` for what is kept of it; `None`
    /// when it does not load. One there is no room for has no value, unless it is an
    /// exponential one, which costs next to nothing to read again.
    pub(crate) fn read(stated: &Object, doc: &PdfDocument, room: &Room) -> Option<Self> {
        let function = doc.resolve_in_the_clear(stated).ok()?;
        if let Some(entries) = exponential_entries(&function, doc) {
            return Some(Self {
                function: std::sync::Arc::new(entries),
                prepared: PreparedFunction::Nothing,
                features: (0, false),
                jumps: std::sync::Mutex::default(),
                room: room.clone(),
            });
        }
        let prepared = if room.take(function.deep_size()) {
            prepare_within(&function, doc, room)
        } else {
            PreparedFunction::Unusable
        };
        let (function, features) = match prepared {
            PreparedFunction::Unusable => (std::sync::Arc::new(Object::Null), (0, false)),
            _ => {
                let features = feature_count(&function, doc);
                (function.into_shared(), features)
            },
        };
        Some(Self {
            function,
            prepared,
            features,
            jumps: std::sync::Mutex::default(),
            room: room.clone(),
        })
    }

    pub(crate) fn eval(&self, inputs: &[f32], doc: &PdfDocument) -> Option<Vec<f32>> {
        eval_pdf_function(&self.function, doc, inputs, &self.prepared)
    }

    /// Where it jumps between `low` and `high` ([`stitching_breakpoints`]). They are looked
    /// for once; with no room left the function has none.
    pub(crate) fn breakpoints(&self, doc: &PdfDocument, low: f64, high: f64) -> Arc<[f64]> {
        let ends = [low.to_bits(), high.to_bits()];
        if let Some(known) = self.jumps.lock_or_recover().get(&ends) {
            return Arc::clone(known);
        }
        let mut jumps = Vec::new();
        if !self.room.is_spent() {
            let (found, looked_at) = stitching_breakpoints(&self.function, doc, (low, high));
            if self.room.take(looked_at.saturating_mul(JUMP_SEARCH_BYTES)) {
                jumps = found;
            }
        }
        let jumps: Arc<[f64]> = jumps.into();
        self.jumps
            .lock_or_recover()
            .insert(ends, Arc::clone(&jumps));
        jumps
    }
}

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
    named: &Object,
    function: Option<&ShadingFunction>,
    shading_type: i64,
    transform: Transform,
    doc: &PdfDocument,
    clip_mask: Option<&Mask>,
    budget: &MeshBudget,
    resolve_color: &ColorResolver<'_>,
) -> Result<()> {
    if budget.is_spent() {
        return Ok(());
    }
    // The optional `/Function` remaps a single parametric value carried by
    // each vertex/patch corner (or, for Type 1, the 2-D domain point) into
    // the shading colour space's components. When absent the stream carries
    // the colour-space components directly.
    // Resolve a set of stream/function colour components to RGBA, routing
    // through `/Function` first when present.
    //
    // `to_rgba` runs once per grid point — up to 129x129 for a Type 1 shading —
    // so anything the evaluation recomputes from the function object costs the
    // grid rather than being paid once. A `ShadingFunction` has all of it worked
    // out: a type 0 function's sample stream, a type 4 function's compiled
    // program, and the same for every member of the array form.

    let to_rgba = |comps: &[f32]| -> (f32, f32, f32, f32) {
        if budget.is_spent() {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let before = crate::functions::steps_run();
        let cs_comps: Vec<f32> = function
            .and_then(|function| function.eval(comps, doc))
            .unwrap_or_else(|| comps.to_vec());
        let colour = resolve_color(&cs_comps).unwrap_or((0.0, 0.0, 0.0, 1.0));
        budget.take(COLOUR_WORK + (crate::functions::steps_run() - before));
        colour
    };

    match shading_type {
        1 => render_function_based(pixmap, shading, transform, clip_mask, budget, &to_rgba),
        4..=7 => {
            let before = crate::decoders::bytes_decoded();
            let decoded = doc.stream_data_at(named);
            // What the filters made counts, also in a stream that then failed, and
            // what is read of one that has none.
            let length = decoded.as_ref().map_or(0, Vec::len) as u64;
            let cost = (crate::decoders::bytes_decoded() - before).max(length);
            if !budget.take(cost.saturating_mul(8)) {
                return Ok(());
            }
            let data = match decoded {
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
            let shade_of = |range: Option<(f32, f32)>| match range {
                Some(range) => Shade::parametric(range, &to_rgba),
                None => Shade::Colour(&to_rgba),
            };
            // The mesh is read as it is painted, and with a parametric value once
            // before that, for the range the value spans: it is never held, as it
            // is many times the size of its stream.
            if shading_type <= 5 {
                let each_triangle = |each: EachTriangle<'_>| match shading_type {
                    4 => each_type4_triangle(&data, &params, MAX_TRIANGLES, each),
                    _ => each_type5_triangle(&data, &params, MAX_TRIANGLES, each),
                };
                let range = parametric.then(|| {
                    let mut range = NO_RANGE;
                    each_triangle(&mut |tri| {
                        widen(&mut range, tri.iter().map(|v| v.comps.as_slice()));
                        true
                    });
                    range
                });
                let shade = shade_of(range);
                each_triangle(&mut |tri| {
                    rasterize_raw_triangle(pixmap, tri, transform, clip_mask, budget, &shade);
                    !budget.is_spent()
                });
            } else {
                let is_tensor = shading_type == 7;
                let each_patch = |each: EachPatch<'_>| {
                    each_mesh_patch(&data, is_tensor, &params, MAX_PATCHES, each)
                };
                let range = parametric.then(|| {
                    let mut range = NO_RANGE;
                    each_patch(&mut |patch| {
                        widen(&mut range, patch.colors.iter().map(Vec::as_slice));
                        true
                    });
                    range
                });
                let shade = shade_of(range);
                each_patch(&mut |patch| {
                    render_patch(pixmap, patch, is_tensor, transform, clip_mask, budget, &shade);
                    !budget.is_spent()
                });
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
        if decode.len() < 3 || decode.len() - 2 > crate::limits::MAX_COLOUR_COMPONENTS {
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

/// What is done with each triangle of a mesh; `false` ends the reading.
type EachTriangle<'a> = &'a mut dyn FnMut(&[RawVertex; 3]) -> bool;

/// Read a Type 4 free-form Gouraud-triangle stream, triangle by triangle.
/// The per-vertex edge flag stitches successive triangles: flag 0 starts a
/// fresh triangle (its two successors complete it); flags 1/2 reuse an edge
/// of the previous triangle (§8.7.4.5.5, Table 84).
fn each_type4_triangle(data: &[u8], p: &MeshParams, max_tris: usize, each: EachTriangle<'_>) {
    let mut reader = BitReader::new(data);
    let mut read = 0;
    // Previous triangle vertices (va, vb, vc) for shared-edge flags.
    let mut prev: Option<[RawVertex; 3]> = None;

    while reader.remaining() >= p.bits_per_flag as usize && read < max_tris {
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
            // A shared-edge flag with no predecessor is malformed; stop.
            let Some([va, vb, vc]) = prev.take() else {
                break;
            };
            match flag {
                // Share the (vb, vc) edge of the previous triangle.
                1 => [vb, vc, v],
                // Share the (va, vc) edge of the previous triangle.
                2 => [va, vc, v],
                _ => break,
            }
        };

        read += 1;
        if !each(&tri) {
            break;
        }
        prev = Some(tri);
    }
}

// ===========================================================================
// Type 5 — lattice-form Gouraud triangles.
// ===========================================================================

/// Read a Type 5 lattice-form stream (no flags), triangle by triangle.
/// Vertices are read row by row (`/VerticesPerRow` columns); each pair of
/// adjacent rows forms a strip of two triangles per cell (§8.7.4.5.6).
fn each_type5_triangle(data: &[u8], p: &MeshParams, max_tris: usize, each: EachTriangle<'_>) {
    let vpr = p.vertices_per_row;
    // Two rows are held, so one may have no more cells than are painted.
    if vpr < 2 || vpr - 1 > max_tris / 2 {
        return;
    }
    let mut reader = BitReader::new(data);
    let mut read = 0;
    let mut prev_row: Option<Vec<RawVertex>> = None;

    loop {
        // Read a full row; a short final row ends the mesh.
        // A vertex takes at least one byte, so the data bounds the row whatever
        // `/VerticesPerRow` says.
        let mut row = Vec::with_capacity(vpr.min(reader.remaining() / 8));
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
                if read + 2 > max_tris {
                    return;
                }
                read += 2;
                // Two triangles per lattice cell.
                if !each(&[top[i].clone(), top[i + 1].clone(), row[i].clone()])
                    || !each(&[top[i + 1].clone(), row[i + 1].clone(), row[i].clone()])
                {
                    return;
                }
            }
        }
        prev_row = Some(row);
    }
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

/// What is done with each patch of a mesh; `false` ends the reading.
type EachPatch<'a> = &'a mut dyn FnMut(&Patch) -> bool;

/// Read a Type 6 (Coons) or Type 7 (tensor) patch stream. Shared-edge
/// flags reuse four boundary points and two corner colours of the previous
/// patch (§8.7.4.5.7 Table 85 / §8.7.4.5.8 Table 86).
fn each_mesh_patch(
    data: &[u8],
    is_tensor: bool,
    p: &MeshParams,
    max_patches: usize,
    each: EachPatch<'_>,
) {
    let mut reader = BitReader::new(data);
    let mut read = 0;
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

    while reader.remaining() >= p.bits_per_flag as usize && read < max_patches {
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
        read += 1;
        if !each(&patch) {
            break;
        }
        // Kept for the edge the next patch may share.
        prev = Some(patch);
    }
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

/// The range of no value, which [`widen`] starts from.
const NO_RANGE: (f32, f32) = (f32::INFINITY, f32::NEG_INFINITY);

/// Widen `range` to the parametric value each of `vertices` carries.
fn widen<'v>(range: &mut (f32, f32), vertices: impl Iterator<Item = &'v [f32]>) {
    for &t in vertices
        .filter_map(<[f32]>::first)
        .filter(|t| t.is_finite())
    {
        *range = (range.0.min(t), range.1.max(t));
    }
}

impl<'a> Shade<'a> {
    /// Tabulate `to_rgba` over `range`; a mesh without a value has none to colour.
    fn parametric(
        (mut lo, mut hi): (f32, f32),
        to_rgba: &dyn Fn(&[f32]) -> (f32, f32, f32, f32),
    ) -> Self {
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

/// Rasterise a patch by subdividing it into an adaptive N×N grid of Gouraud
/// cells. Corner values are resolved once and
/// interpolated bilinearly across the grid.
fn render_patch(
    pixmap: &mut Pixmap,
    patch: &Patch,
    is_tensor: bool,
    transform: Transform,
    clip_mask: Option<&Mask>,
    budget: &MeshBudget,
    shade: &Shade<'_>,
) {
    if !budget.take(TRIANGLE_WORK) {
        return;
    }
    let (w, h) = (pixmap.width() as f32, pixmap.height() as f32);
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
        return;
    }
    let n = ((extent / 16.0).ceil() as usize).clamp(1, MAX_SUBDIV);
    if !budget.take((n * n) as u64 * CELL_WORK) {
        return;
    }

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
                fill_gouraud_triangle_shaded(pixmap, clip_mask, budget, a, b, c, shade)
            };
            tri((p00, c00), (p10, c10), (p11, c11), pixmap);
            tri((p00, c00), (p11, c11), (p01, c01), pixmap);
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
    budget: &MeshBudget,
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

    let nodes = (n + 1) * (n + 1);
    // Precompute the (device point, RGBA) grid.
    let mut grid: Vec<((f32, f32), (f32, f32, f32, f32))> = Vec::with_capacity(nodes);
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
    if budget.is_spent() {
        return Ok(());
    }
    for i in 0..n {
        for j in 0..n {
            let a = at(i, j);
            let b = at(i + 1, j);
            let c = at(i + 1, j + 1);
            let d = at(i, j + 1);
            fill_gouraud_triangle(pixmap, clip_mask, budget, a, b, c);
            fill_gouraud_triangle(pixmap, clip_mask, budget, a, c, d);
        }
    }
    Ok(())
}

// ===========================================================================
// Rasterisation.
// ===========================================================================

/// Resolve a raw triangle's per-vertex colour and rasterise it with
/// barycentric colour interpolation.
fn rasterize_raw_triangle(
    pixmap: &mut Pixmap,
    tri: &[RawVertex; 3],
    transform: Transform,
    clip_mask: Option<&Mask>,
    budget: &MeshBudget,
    shade: &Shade<'_>,
) {
    let [a, b, c] = tri
        .each_ref()
        .map(|v| (map_pt(transform, (v.x, v.y)), shade.vertex(&v.comps)));
    fill_gouraud_triangle_shaded(pixmap, clip_mask, budget, a, b, c, shade);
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
    budget: &MeshBudget,
    v0: ColoredVertex,
    v1: ColoredVertex,
    v2: ColoredVertex,
) {
    let identity = |_: &[f32]| (0.0, 0.0, 0.0, 0.0);
    fill_gouraud_triangle_shaded(pixmap, clip_mask, budget, v0, v1, v2, &Shade::Colour(&identity));
}

/// [`fill_gouraud_triangle`] with each pixel's interpolated value passed
/// through `shade` before it is painted.
fn fill_gouraud_triangle_shaded(
    pixmap: &mut Pixmap,
    clip_mask: Option<&Mask>,
    budget: &MeshBudget,
    v0: ColoredVertex,
    v1: ColoredVertex,
    v2: ColoredVertex,
    shade: &Shade<'_>,
) {
    let width = pixmap.width() as i32;
    let height = pixmap.height() as i32;
    // Its corners were worked out whether it paints anything or not.
    if width == 0 || height == 0 || !budget.take(TRIANGLE_WORK) {
        return;
    }
    let (p0, c0) = v0;
    let (p1, c1) = v1;
    let (p2, c2) = v2;

    // A corner that is nowhere encloses no area.
    if [p0, p1, p2]
        .iter()
        .any(|p| !(p.0.is_finite() && p.1.is_finite()))
    {
        return;
    }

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

    let painted = painted_corners([p0, p1, p2]);
    for py in miny..maxy {
        let (from, to) = row_of_triangle(&painted, py, (minx, maxx));
        if !budget.take(PIXEL_WORK * u64::try_from(to - from).unwrap_or(0) + 1) {
            return;
        }
        for px in from..to {
            let fx = px as f32 + 0.5;
            let fy = py as f32 + 0.5;
            let w0 = ((p1.1 - p2.1) * (fx - p2.0) + (p2.0 - p1.0) * (fy - p2.1)) * inv_denom;
            let w1 = ((p2.1 - p0.1) * (fx - p2.0) + (p0.0 - p2.0) * (fy - p2.1)) * inv_denom;
            let w2 = 1.0 - w0 - w1;
            // Small epsilon so shared edges between adjacent triangles fill. A
            // weight that is no number, from corners too far apart for an f32,
            // is not inside.
            let is_inside = [w0, w1, w2].iter().all(|&w| w >= -EDGE_TOLERANCE);
            if !is_inside {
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

/// How far outside a triangle, in its barycentric weights, a pixel is still
/// painted, so that the edges two triangles share are filled.
const EDGE_TOLERANCE: f32 = 1e-4;

/// The corners of the area a triangle paints: its own, moved out by
/// [`EDGE_TOLERANCE`].
fn painted_corners([p0, p1, p2]: [(f32, f32); 3]) -> [(f64, f64); 3] {
    let out = 1.01 * f64::from(EDGE_TOLERANCE);
    let moved = |p: (f32, f32), q: (f32, f32), r: (f32, f32)| {
        let side = |p: f32, q: f32, r: f32| {
            let (p, q, r) = (f64::from(p), f64::from(q), f64::from(r));
            p + out * (2.0 * p - q - r)
        };
        (side(p.0, q.0, r.0), side(p.1, q.1, r.1))
    };
    [moved(p0, p1, p2), moved(p1, p2, p0), moved(p2, p0, p1)]
}

/// The pixels `from..to` of row `py`, within `reach`, that hold all those a
/// triangle with the painted `corners` has there. Each is still tested.
fn row_of_triangle(corners: &[(f64, f64); 3], py: i32, reach: (i32, i32)) -> (i32, i32) {
    let centre = f64::from(py) + 0.5;
    let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut furthest = 0.0f64;
    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
        let ((ax, ay), (bx, by)) = (corners[a], corners[b]);
        furthest = furthest.max(ax.abs()).max(ay.abs());
        // The part of the edge within a pixel of the row's centres.
        let (low, high) = (ay.min(by).max(centre - 1.0), ay.max(by).min(centre + 1.0));
        if low > high {
            continue;
        }
        for y in [low, high] {
            let along = if by == ay { 0.0 } else { (y - ay) / (by - ay) };
            let x = ax + (bx - ax) * along;
            (left, right) = (left.min(x), right.max(x));
        }
        if by == ay {
            (left, right) = (left.min(bx), right.max(bx));
        }
    }
    // The test is made in f32, whose steps are coarse far from the page.
    let slack = 1.0 + 1e-5 * furthest;
    let within = |x: f64| x.clamp(f64::from(reach.0), f64::from(reach.1)) as i32;
    (within((left - slack).floor()), within((right + slack).ceil()))
}

/// Source-over blend of a straight-alpha colour into a premultiplied RGBA8
/// destination pixel.
#[inline]
fn blend_premul(dest: &mut [u8], off: usize, r: f32, g: f32, b: f32, a: f32) {
    if off + 3 >= dest.len() {
        return;
    }
    let a = a.clamp(0.0, 1.0);
    if a == 1.0 {
        let level = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
        dest[off..off + 4].copy_from_slice(&[level(r), level(g), level(b), 255]);
        return;
    }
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
#[path = "_tests/mesh_shading__tests.rs"]
mod tests;
