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
        assert!((x - 100.0 * s).abs() < 1e-3 && (y - 100.0 * t).abs() < 1e-3, "{s} {t}: {x} {y}");
    }
}

use super::*;
use crate::functions::pdf_function::{eval_type2, type2_power, Stitching};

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

/// The triangles of a Type 4 stream.
fn decode_type4_stream(data: &[u8], p: &MeshParams, max_tris: usize) -> Vec<[RawVertex; 3]> {
    let mut tris = Vec::new();
    each_type4_triangle(data, p, max_tris, &mut |tri| {
        tris.push(tri.clone());
        true
    });
    tris
}

/// The triangles of a Type 5 stream.
fn decode_type5_stream(data: &[u8], p: &MeshParams, max_tris: usize) -> Vec<[RawVertex; 3]> {
    let mut tris = Vec::new();
    each_type5_triangle(data, p, max_tris, &mut |tri| {
        tris.push(tri.clone());
        true
    });
    tris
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

/// A row longer than the stream ends the mesh; the data, not
/// `/VerticesPerRow`, sizes what is read.
#[test]
fn test_a_lattice_row_longer_than_its_data_draws_nothing() {
    let params = MeshParams {
        bits_per_flag: 8,
        bits_per_coord: 8,
        bits_per_comp: 8,
        vertices_per_row: usize::MAX,
        decode: vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
    };
    assert!(decode_type5_stream(&[0, 0, 0, 255, 0, 0], &params, 100).is_empty());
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
    fill_gouraud_triangle(&mut pixmap, None, &MeshBudget::default(), v0, v1, v2);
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
    let shade = Shade::parametric((0.0, 1.0), &rgb);
    let (r, g, b, a) = shade.pixel(shade.vertex(&[0.5]));
    assert!(g > 0.95 && r < 0.05 && b < 0.05 && a == 1.0, "({r}, {g}, {b})");

    let mut pixmap = Pixmap::new(20, 20).unwrap();
    fill_gouraud_triangle_shaded(
        &mut pixmap,
        None,
        &MeshBudget::default(),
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
    let shade = Shade::parametric((0.3, 0.3), &grey);
    let (r, ..) = shade.pixel(shade.vertex(&[0.3]));
    assert!((r - 0.3).abs() < 1e-6, "{r}");
}

/// A degenerate (collinear) triangle must paint nothing and not panic.
#[test]
fn degenerate_triangle_is_skipped() {
    let mut pixmap = Pixmap::new(8, 8).unwrap();
    let c = (1.0, 1.0, 1.0, 1.0);
    fill_gouraud_triangle(
        &mut pixmap,
        None,
        &MeshBudget::default(),
        ((0.0, 0.0), c),
        ((4.0, 4.0), c),
        ((8.0, 8.0), c),
    );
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
    rasterize_raw_triangle(
        &mut pixmap,
        &tris[0],
        Transform::identity(),
        None,
        &MeshBudget::default(),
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
        format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_off).as_bytes(),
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
    dict.insert("Size".to_string(), Object::Array(vec![Object::Integer(2), Object::Integer(2)]));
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
    dict.insert("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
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
        eval_pdf_function(&func, &doc, &[i as f32 / (N - 1) as f32], &PreparedFunction::Nothing)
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
    dict.insert("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
    dict.insert("Range".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
    let func = Object::Stream {
        dict,
        data: bytes::Bytes::copy_from_slice(b"{ this is not postscript"),
    };

    let prepared = prepare_function(&func, &doc);
    assert!(
        matches!(prepared, PreparedFunction::Unusable),
        "a program that does not compile is found so once"
    );
    assert!(eval_pdf_function(&func, &doc, &[0.5], &prepared).is_none(), "and has no value");
}

/// Type 2 has nothing to hoist, and must keep evaluating exactly as
/// before — the tree gives it `Nothing` and that is not a fallback, it is
/// the whole story for it.
#[test]
fn test_exponential_function_needs_no_preparation() {
    let doc = fixture_doc();
    let mut dict = HashMap::new();
    dict.insert("FunctionType".to_string(), Object::Integer(2));
    dict.insert("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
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
    dict.insert("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
    dict.insert("Functions".to_string(), Object::Array(vec![sub]));
    dict.insert("Bounds".to_string(), Object::Array(vec![]));
    dict.insert("Encode".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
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
    dict.insert("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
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
    let PreparedFunction::Stitched(Stitching { entries, .. }) = &prepared else {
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
        let fast = eval_pdf_function(&func, &doc, inputs, &prepared).expect("fast path evaluates");
        let slow = eval_pdf_function(&func, &doc, inputs, &PreparedFunction::Nothing)
            .expect("fallback path evaluates");
        assert_eq!(fast, slow, "paths diverge at {inputs:?}");
        assert_eq!(fast.len(), 3);
        for (o, (&got, &want)) in fast.iter().zip(expected).enumerate() {
            assert!((got - want).abs() < 1e-4, "output {o} at {inputs:?}: got {got}, want {want}");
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
        ShadingFunction::read(&func, &doc, &Room::default()).as_ref(),
        1,
        Transform::identity(),
        &doc,
        None,
        &MeshBudget::default(),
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
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n").as_bytes(),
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

/// A shading of `shading_type` whose stream holds `data`, of one byte for each flag,
/// coordinate and component, over a square of 16 units.
fn mesh_of(shading_type: i64, components: usize, data: Vec<u8>) -> Object {
    let mut decode = [0, 16, 0, 16].map(Object::Integer).to_vec();
    decode.extend((0..components).flat_map(|_| [0, 1]).map(Object::Integer));
    Object::Stream {
        dict: HashMap::from([
            ("ShadingType".to_string(), Object::Integer(shading_type)),
            ("BitsPerFlag".to_string(), Object::Integer(8)),
            ("BitsPerCoordinate".to_string(), Object::Integer(8)),
            ("BitsPerComponent".to_string(), Object::Integer(8)),
            ("Decode".to_string(), Object::Array(decode)),
        ]),
        data: data.into(),
    }
}

/// The pixels of a 16 by 16 canvas `mesh` was painted on within `budget`, grey for its
/// first component, and what was said about it.
fn painted(mesh: &Object, budget: &MeshBudget) -> (Vec<u8>, Vec<String>) {
    crate::extractors::warnings::drain_global_warnings();
    let mut pixmap = Pixmap::new(16, 16).expect("a small canvas");
    let doc = fixture_doc();
    let shading = mesh.as_dict().expect("a shading").clone();
    let shading_type = shading["ShadingType"].as_integer().expect("a type");
    let function = shading
        .get("Function")
        .and_then(|stated| ShadingFunction::read(stated, &doc, &Room::default()));
    render_mesh_shading(
        &mut pixmap,
        &shading,
        mesh,
        function.as_ref(),
        shading_type,
        Transform::identity(),
        &doc,
        None,
        budget,
        &|c| Some((c[0], c[0], c[0], 1.0)),
    )
    .expect("paints");
    let said = crate::extractors::warnings::drain_global_warnings()
        .into_iter()
        .map(|warning| warning.message)
        .collect();
    (pixmap.data().to_vec(), said)
}

/// Half of the square, in white.
const HALF: [u8; 12] = [0, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255];
/// The other half.
const OTHER_HALF: [u8; 12] = [0, 255, 255, 255, 0, 255, 0, 255, 0, 0, 255, 255];

/// The shadings of a page share what a page may cost: a mesh painted again and again is
/// painted until that is spent, and the rest is left out and reported once.
#[test]
fn test_the_meshes_of_a_page_share_one_budget() {
    let (half, other) = (mesh_of(4, 1, HALF.to_vec()), mesh_of(4, 1, OTHER_HALF.to_vec()));
    let whole = MeshBudget::default();
    let (pixels, said) = painted(&half, &whole);
    assert_eq!((pixels[3], said), (255, Vec::new()));
    let one_triangle = MAX_MESH_WORK - whole.left.load(Ordering::Relaxed);
    let budget = MeshBudget::of(one_triangle + 1);
    let (pixels, said) = painted(&half, &budget);
    assert_eq!((pixels[3], said), (255, Vec::new()));
    let (pixels, said) = painted(&other, &budget);
    assert_eq!(pixels, vec![0; 16 * 16 * 4]);
    assert_eq!(
        said,
        [
            "the shadings and graphics states of the page cost more than a page's budget; not all \
          of them are used"
        ]
    );
    assert_eq!(painted(&half, &budget), (vec![0; 16 * 16 * 4], Vec::new()));
}

/// What a mesh costs is counted though it paints nothing: a stream without a filter,
/// triangles that are off the canvas or have no area, and patches of them.
#[test]
fn test_a_mesh_that_paints_nothing_has_its_cost() {
    let cost = |mesh: &Object| {
        let budget = MeshBudget::default();
        assert_eq!(painted(mesh, &budget), (vec![0; 16 * 16 * 4], Vec::new()));
        MAX_MESH_WORK - budget.left.load(Ordering::Relaxed)
    };
    // Flag, x, y and one component for each corner, all in one place.
    let flat = [0, 9, 9, 255].repeat(3);
    assert_eq!(cost(&mesh_of(4, 1, flat)), 12 * 8 + 3 * COLOUR_WORK + TRIANGLE_WORK);
    // A flag, twelve or sixteen points and four colours.
    for (shading_type, points) in [(6, 12), (7, 16)] {
        let length = 1 + 2 * points + 4;
        let patch = mesh_of(shading_type, 1, [0].repeat(length));
        let cells = TRIANGLE_WORK + CELL_WORK + 2 * TRIANGLE_WORK;
        assert_eq!(cost(&patch), length as u64 * 8 + 4 * COLOUR_WORK + cells);
    }
}

/// The steps of a calculator function are part of what its colours cost.
#[test]
fn test_a_long_function_costs_more_than_a_short_one() {
    let numbers = |of: &[i64]| Object::Array(of.iter().copied().map(Object::Integer).collect());
    let cost = |program: &str| {
        let function = Object::Stream {
            dict: HashMap::from([
                ("FunctionType".to_string(), Object::Integer(4)),
                ("Domain".to_string(), numbers(&[0, 1, 0, 1])),
                ("Range".to_string(), numbers(&[0, 1])),
            ]),
            data: program.as_bytes().to_vec().into(),
        };
        let mesh = Object::Dictionary(HashMap::from([
            ("ShadingType".to_string(), Object::Integer(1)),
            ("Function".to_string(), function),
        ]));
        let budget = MeshBudget::default();
        painted(&mesh, &budget);
        MAX_MESH_WORK - budget.left.load(Ordering::Relaxed)
    };
    // The grid has nine points, and two steps more are run at each.
    assert_eq!(cost("{ pop 1 pop }") - cost("{ pop }"), 9 * 2);
}

/// The reading of a mesh ends where its budget does, in each of the stream forms.
#[test]
fn test_a_mesh_is_read_no_further_than_it_is_painted() {
    let params = |vertices_per_row| MeshParams {
        bits_per_flag: 8,
        bits_per_coord: 8,
        bits_per_comp: 8,
        vertices_per_row,
        decode: vec![(0.0, 1.0); 3],
    };
    let data = vec![0u8; 4096];
    let mut read = [0; 3];
    each_type4_triangle(&data, &params(0), MAX_TRIANGLES, &mut |_| {
        read[0] += 1;
        read[0] < 3
    });
    each_type5_triangle(&data, &params(4), MAX_TRIANGLES, &mut |_| {
        read[1] += 1;
        read[1] < 3
    });
    each_mesh_patch(&data, true, &params(0), MAX_PATCHES, &mut |_| {
        read[2] += 1;
        read[2] < 3
    });
    assert_eq!(read, [3, 3, 3]);
}

/// A row of a lattice with more cells than are painted is not read: two rows are held.
#[test]
fn test_a_lattice_row_of_more_cells_than_are_painted_is_not_read() {
    let params = MeshParams {
        bits_per_flag: 8,
        bits_per_coord: 8,
        bits_per_comp: 8,
        vertices_per_row: 6,
        decode: vec![(0.0, 1.0); 3],
    };
    let data = vec![0u8; 3 * 6 * 2];
    assert_eq!(decode_type5_stream(&data, &params, 10).len(), 10);
    assert_eq!(decode_type5_stream(&data, &params, 9).len(), 0);
}

/// Annex C: a colour has at most 32 components.
#[test]
fn test_a_mesh_of_more_components_than_a_colour_has_is_not_painted() {
    let triangle = |components: usize| {
        let mut data = Vec::new();
        for corner in HALF.as_chunks::<4>().0 {
            data.extend_from_slice(&corner[..3]);
            data.extend(std::iter::repeat_n(255, components));
        }
        mesh_of(4, components, data)
    };
    let budget = MeshBudget::default();
    assert_eq!(painted(&triangle(32), &budget).0[..4], [255; 4]);
    assert_eq!(painted(&triangle(33), &budget).0, vec![0; 16 * 16 * 4]);
}

/// A triangle with a corner that is no place, or with corners too far apart to weigh a
/// pixel between them, paints nothing.
#[test]
fn test_a_triangle_without_an_area_to_weigh_paints_nothing() {
    let white = (1.0, 1.0, 1.0, 1.0);
    let corners = [
        [(f32::NAN, 0.0), (8.0, 0.0), (0.0, 8.0)],
        [(0.0, 0.0), (8.0, f32::INFINITY), (0.0, 8.0)],
        [(f32::NAN, f32::NAN); 3],
        [(-3e38, -3e38), (3e38, -3e38), (0.0, 3e38)],
    ];
    for [a, b, c] in corners {
        let mut pixmap = Pixmap::new(8, 8).expect("a small canvas");
        let budget = MeshBudget::default();
        fill_gouraud_triangle(&mut pixmap, None, &budget, (a, white), (b, white), (c, white));
        assert_eq!(pixmap.data(), [0; 8 * 8 * 4], "{a:?} {b:?} {c:?}");
    }
}

/// Of an exponential function only the entries it has are held (Table 40), read through their
/// references: it stays usable where there is no room, and is then cheap to read again.
#[test]
fn test_an_exponential_function_is_held_without_what_it_does_not_use() {
    let doc = fixture_doc();
    let of = |entries: &[(&str, Object)]| {
        let entries = entries.iter().cloned();
        Object::Dictionary(
            entries
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
        )
    };
    let numbers = |values: &[i64]| {
        Object::Array(values.iter().map(|value| Object::Integer(*value)).collect())
    };
    let used = [
        ("FunctionType", Object::Integer(2)),
        ("Domain", numbers(&[0, 1])),
        ("C0", numbers(&[0, 4])),
        ("C1", numbers(&[1, 2])),
        ("N", Object::Integer(1)),
    ];
    let mut stated = used.to_vec();
    stated.push(("Pad", numbers(&[0; 1000])));
    let read = ShadingFunction::read(&of(&stated), &doc, &Room::of(0)).unwrap();
    assert_eq!(*read.function, of(&used));
    assert_eq!(read.eval(&[0.5], &doc), Some(vec![0.5, 3.0]));
}

/// A function that evaluation refuses has no places where it jumps: one of too many bounds, one
/// of an array in an array, and one there is no room for.
#[test]
fn test_a_refused_function_has_no_breakpoints() {
    let doc = fixture_doc();
    let read = |text: &str, room: usize| {
        let function = crate::parser::parse_object(text.as_bytes()).unwrap().1;
        let read = ShadingFunction::read(&function, &doc, &Room::of(room)).unwrap();
        (read.features, read.breakpoints(&doc, 0.0, 1.0).to_vec())
    };
    let piece = "<< /FunctionType 2 /Domain [0 1] /N 1 >>";
    let halves = format!(
        "<< /FunctionType 3 /Domain [0 1] /Bounds [0.5] /Encode [0 1 0 1] \
         /Functions [{piece} {piece}] >>"
    );
    assert_eq!(read(&halves, 100_000), ((2, true), vec![0.5]));
    assert_eq!(read(&format!("[{halves}]"), 100_000), ((2, true), vec![0.5]));
    assert_eq!(read(&halves, 0), ((0, false), Vec::new()));
    assert_eq!(read(&format!("[[{halves}]]"), 100_000), ((0, false), Vec::new()));
    let many = format!("[{}]", halves.repeat(33));
    assert_eq!(read(&many, 1_000_000), ((0, false), Vec::new()));
    let long = halves.replace("[0.5]", &format!("[{}]", "0.5 ".repeat(5_000)));
    assert_eq!(read(&long, 1_000_000).1, Vec::<f64>::new());
}

/// The stitching function that object 3 holds, whose every one of `pieces` pieces is object 4.
fn nested_stitching(pieces: usize, piece: &str) -> (PdfDocument, ShadingFunction) {
    let bounds: String = (1..pieces)
        .map(|k| format!("{} ", k as f32 / pieces as f32))
        .collect();
    let outer = format!(
        "<< /FunctionType 3 /Domain [0 1] /Bounds [{bounds}] /Encode [{}] /Functions [{}] >>",
        "0 1 ".repeat(pieces),
        "4 0 R ".repeat(pieces)
    );
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        &outer,
        piece,
        "<< /FunctionType 2 /Domain [0 1] /N 1 >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    for (at, body) in bodies.iter().enumerate() {
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", at + 1).as_bytes());
    }
    // No cross-reference table: the objects are found where they stand.
    pdf.extend_from_slice(b"trailer\n<< /Size 6 /Root 1 0 R >>\n%%EOF\n");
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let named = Object::Reference(crate::object::ObjectRef::new(3, 0));
    let read = ShadingFunction::read(&named, &doc, &Room::default()).unwrap();
    (doc, read)
}

/// A stitching function of many pieces, each one more with few pieces and very long arrays:
/// of the arrays no more is read than the pieces use, and that once however often it paints.
#[test]
fn test_the_breakpoints_of_nested_functions_are_read_once_and_as_far_as_they_are_used() {
    let pieces = 4_000;
    let inner = format!(
        "<< /FunctionType 3 /Domain [0 1] /Bounds [{}] /Encode [{}] /Functions [5 0 R] >>",
        "0.5 ".repeat(4_096),
        "0 1 ".repeat(4_096)
    );
    let (doc, read) = nested_stitching(pieces, &inner);
    crate::work::reset();
    let found = read.breakpoints(&doc, 0.0, 1.0);
    let expected: Vec<f64> = (1..pieces)
        .map(|k| f64::from(k as f32 / pieces as f32))
        .collect();
    assert_eq!(found.to_vec(), expected);
    let numbers = crate::work::count(crate::work::Work::BreakpointNumbers);
    // Of the outer one its bounds and encodings, and of each piece one pair.
    assert_eq!(numbers, pieces - 1 + 2 * pieces + 2 * pieces);
    assert_eq!(read.breakpoints(&doc, 0.0, 1.0), found);
    assert_eq!(crate::work::count(crate::work::Work::BreakpointNumbers), numbers);
}

/// Pieces that each pick a part of one more stitching function: the jumps of all of them are
/// found, where each costs all the pieces of the function it picks from.
#[test]
fn test_the_jumps_of_hundreds_of_nested_functions_are_all_found() {
    let inner = format!(
        "<< /FunctionType 3 /Domain [0 1] /Bounds [0.5 {}] /Encode [{}] /Functions [{}] >>",
        "1 ".repeat(48),
        "0 1 ".repeat(50),
        "5 0 R ".repeat(50)
    );
    let (doc, read) = nested_stitching(512, &inner);
    let expected: Vec<f64> = (1..1_024).map(|k| f64::from(k) / 1_024.0).collect();
    assert_eq!(read.breakpoints(&doc, 0.0, 1.0).to_vec(), expected);
}

/// The part of a row that is looked at holds every pixel the triangle has in it, for
/// triangles of any shape, near the page and far from it.
#[test]
fn test_no_pixel_of_a_triangle_is_outside_the_part_of_its_row_looked_at() {
    const SIDE: i32 = 48;
    let mut state = 7u32;
    let mut next = |spread: f32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / (1 << 24) as f32 - 0.5) * spread + SIDE as f32 / 2.0
    };
    let mut inside = 0;
    for n in 0..3_000 {
        let spread = [10.0, 60.0, 300.0, 20_000.0][n % 4];
        let mut corners = [(); 3].map(|()| (next(spread), next(spread)));
        if n % 5 == 0 {
            corners[1].1 = corners[0].1;
        }
        let [p0, p1, p2] = corners;
        let denom = (p1.1 - p2.1) * (p0.0 - p2.0) + (p2.0 - p1.0) * (p0.1 - p2.1);
        let painted = painted_corners(corners);
        for py in 0..SIDE {
            let (from, to) = row_of_triangle(&painted, py, (0, SIDE));
            for px in (0..SIDE).filter(|px| !(from..to).contains(px)) {
                let (fx, fy) = (px as f32 + 0.5, py as f32 + 0.5);
                let w0 = ((p1.1 - p2.1) * (fx - p2.0) + (p2.0 - p1.0) * (fy - p2.1)) / denom;
                let w1 = ((p2.1 - p0.1) * (fx - p2.0) + (p0.0 - p2.0) * (fy - p2.1)) / denom;
                let is_inside = [w0, w1, 1.0 - w0 - w1]
                    .iter()
                    .all(|&w| w >= -EDGE_TOLERANCE);
                assert!(!is_inside, "{corners:?}: {px} {py} is not in {from}..{to}");
            }
            inside += (to - from).max(0);
        }
    }
    assert!(inside > 0);
}

/// A fan of triangles that covers the canvas once costs about what the canvas does, not
/// the boxes around its triangles.
#[test]
fn test_a_fan_costs_the_area_it_covers() {
    const SIDE: u32 = 400;
    let mut canvas = Pixmap::new(SIDE, SIDE).expect("a canvas");
    let budget = MeshBudget::default();
    let centre = (SIDE as f32 / 2.0, SIDE as f32 / 2.0);
    let corner = |n: u32| {
        let angle = (n as f32).to_radians();
        (centre.0 + 400.0 * angle.cos(), centre.1 + 400.0 * angle.sin())
    };
    let black = (0.0, 0.0, 0.0, 1.0);
    for n in 0..360 {
        let corners = [centre, corner(n), corner(n + 1)].map(|p| (p, black));
        fill_gouraud_triangle(&mut canvas, None, &budget, corners[0], corners[1], corners[2]);
    }
    assert!(canvas.pixels().iter().all(|px| px.alpha() == 255));
    let cost = MAX_MESH_WORK - budget.left.load(Ordering::Relaxed);
    let canvas_once = PIXEL_WORK * u64::from(SIDE * SIDE);
    assert!((canvas_once..4 * canvas_once).contains(&cost), "{cost} for {canvas_once}");
}
