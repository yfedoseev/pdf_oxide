//! ISO 32000-1:2008 §7.3.10 — any value in a function dictionary may be an
//! indirect reference, and a shading must still evaluate it.
//!
//! §7.3.10 (`docs/spec/pdf.md:2032`): "any object in a PDF file may be labelled
//! as an indirect object … the semantics are equivalent". Nothing in §7.10.4's
//! description of a stitching function restricts `/Functions`, `/Bounds`,
//! `/Encode` or `/Domain` to direct objects.
//!
//! The evaluator read them with `dict.get("Functions").and_then(|o|
//! o.as_array())?` — a `Reference` is not an array, so the whole evaluation
//! returned `None`, and the caller's outermost safety net painted a
//! **black-to-white grey ramp**.
//!
//! That is the signature seen on a stamp annotation filled by a
//! `/PatternType 2` shading whose type-3 function carries indirect `/Bounds`,
//! `/Encode` and `/Functions`. Before this fix the stamp rendered **exactly
//! neutral**, a grey ramp, where the file's own `/C0` and `/C1` ask for pale
//! green. Coverage matched the reference engines, so the geometry was right
//! and only the colour was wrong.
//!
//! Adobe Acrobat writes that shape, so it is not an exotic one.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn assemble(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A 200x50 page painting `sh`, with the shading dict and any extra objects
/// supplied by the caller.
fn page(shading: &str, extra: &[Vec<u8>]) -> Vec<u8> {
    let content = b"q 0 0 200 50 re W n /Sh0 sh Q\n".to_vec();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
           /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        shading.as_bytes().to_vec(),
    ];
    objects.extend_from_slice(extra);
    assemble(&objects)
}

/// Three samples across the axis.
fn samples(pdf: &[u8]) -> [(u8, u8, u8); 3] {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page renders");
    let (w, h) = (img.width as usize, img.height as usize);
    let mut out = [(0u8, 0u8, 0u8); 3];
    for (k, frac) in [0.15f32, 0.5, 0.85].iter().enumerate() {
        let x = ((w as f32 - 1.0) * frac) as usize;
        let i = ((h / 2) * w + x) * 4;
        out[k] = (img.data[i], img.data[i + 1], img.data[i + 2]);
    }
    out
}

fn neutral(s: &[(u8, u8, u8); 3]) -> bool {
    s.iter().all(|&(r, g, b)| {
        let mx = r.max(g).max(b) as i32;
        let mn = r.min(g).min(b) as i32;
        mx - mn <= 6
    })
}

/// The direct-object control: the same shading with everything written inline.
/// This already worked, and it is what the indirect cases must match.
#[test]
fn test_direct_stitching_function_paints_its_colours() {
    let pdf = page(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
         /Extend [true true] /Function << /FunctionType 3 /Domain [0 1] \
         /Bounds [] /Encode [0 1] /Functions [6 0 R] >> >>",
        &[
            b"<< /FunctionType 2 /Domain [0 1] /C0 [0.2 0.8 0.3] /C1 [0.9 0.95 0.9] /N 1 >>"
                .to_vec(),
        ],
    );
    let s = samples(&pdf);
    assert!(!neutral(&s), "the control must be coloured: {s:?}");
    assert!(s[0].1 > s[0].0 && s[0].1 > s[0].2, "green dominates at t=0: {s:?}");
}

/// `/Functions` as an indirect reference. This is the entry whose failure
/// aborted the whole evaluation.
#[test]
fn test_indirect_functions_array_still_evaluates() {
    let pdf = page(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
         /Extend [true true] /Function << /FunctionType 3 /Domain [0 1] \
         /Bounds [] /Encode [0 1] /Functions 6 0 R >> >>",
        &[
            b"[7 0 R]".to_vec(),
            b"<< /FunctionType 2 /Domain [0 1] /C0 [0.2 0.8 0.3] /C1 [0.9 0.95 0.9] /N 1 >>"
                .to_vec(),
        ],
    );
    let s = samples(&pdf);
    assert!(
        !neutral(&s),
        "an indirect /Functions array made the evaluation return None and the \
         caller painted a black-to-white grey ramp. §7.3.10 makes an indirect \
         reference equivalent to the object it names. Got {s:?}"
    );
    assert!(s[0].1 > s[0].0 && s[0].1 > s[0].2, "green dominates at t=0: {s:?}");
}

/// `/Bounds`, `/Encode` and `/Domain` indirect as well — the shape Acrobat
/// writes, where all three are separate objects.
#[test]
fn test_indirect_bounds_encode_and_domain_still_evaluate() {
    let pdf = page(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
         /Extend [true true] /Function << /FunctionType 3 /Domain 6 0 R \
         /Bounds 7 0 R /Encode 8 0 R /Functions 9 0 R >> >>",
        &[
            b"[0 1]".to_vec(),
            b"[]".to_vec(),
            b"[0 1]".to_vec(),
            b"[10 0 R]".to_vec(),
            b"<< /FunctionType 2 /Domain [0 1] /C0 [0.2 0.8 0.3] /C1 [0.9 0.95 0.9] /N 1 >>"
                .to_vec(),
        ],
    );
    let s = samples(&pdf);
    assert!(!neutral(&s), "every entry may be indirect: {s:?}");
    assert!(s[0].1 > s[0].0 && s[0].1 > s[0].2, "green dominates at t=0: {s:?}");
}

/// `/Encode [1 0]` reverses the sub-function's domain, which is what
/// such a stamp uses. It must be honoured through the indirect reference,
/// not merely survive it — so the ramp runs the other way.
#[test]
fn test_reversed_indirect_encode_reverses_the_ramp() {
    let forward = samples(&page(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
         /Extend [true true] /Function << /FunctionType 3 /Domain [0 1] \
         /Bounds [] /Encode 6 0 R /Functions 7 0 R >> >>",
        &[
            b"[0 1]".to_vec(),
            b"[8 0 R]".to_vec(),
            b"<< /FunctionType 2 /Domain [0 1] /C0 [0.2 0.8 0.3] /C1 [0.9 0.95 0.9] /N 1 >>"
                .to_vec(),
        ],
    ));
    let reversed = samples(&page(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
         /Extend [true true] /Function << /FunctionType 3 /Domain [0 1] \
         /Bounds [] /Encode 6 0 R /Functions 7 0 R >> >>",
        &[
            b"[1 0]".to_vec(),
            b"[8 0 R]".to_vec(),
            b"<< /FunctionType 2 /Domain [0 1] /C0 [0.2 0.8 0.3] /C1 [0.9 0.95 0.9] /N 1 >>"
                .to_vec(),
        ],
    ));
    assert!(!neutral(&forward) && !neutral(&reversed), "both must be coloured");
    // The two ends swap. Within a level or two, because the sample points are
    // at 0.15 and 0.85 of the raster rather than exactly mirrored pixels.
    let close = |a: (u8, u8, u8), b: (u8, u8, u8)| {
        a.0.abs_diff(b.0) <= 3 && a.1.abs_diff(b.1) <= 3 && a.2.abs_diff(b.2) <= 3
    };
    assert!(
        close(forward[0], reversed[2]) && close(forward[2], reversed[0]),
        "/Encode [1 0] mirrors the ramp, so the ends swap: forward {forward:?} \
         reversed {reversed:?}"
    );
    assert!(
        !close(forward[0], forward[2]),
        "the ramp must actually vary, or the mirror assertion is vacuous: {forward:?}"
    );
}

/// A type 0 sampled function with an indirect `/Size`, `/Domain` and `/Range`.
/// The same read pattern appears there, so the same class of file breaks it.
#[test]
fn test_indirect_sampled_function_still_evaluates() {
    let samples_bytes: Vec<u8> = vec![0x33, 0xCC, 0x4C, 0xE5, 0xF2, 0xE5];
    let stream = [
        format!(
            "<< /FunctionType 0 /Domain 7 0 R /Range 8 0 R /Size 9 0 R \
                 /BitsPerSample 8 /Length {} >>\nstream\n",
            samples_bytes.len()
        )
        .into_bytes(),
        samples_bytes,
        b"\nendstream".to_vec(),
    ]
    .concat();
    let pdf = page(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
         /Extend [true true] /Function 6 0 R >>",
        &[
            stream,
            b"[0 1]".to_vec(),
            b"[0 1 0 1 0 1]".to_vec(),
            b"[2]".to_vec(),
        ],
    );
    let s = samples(&pdf);
    assert!(
        !neutral(&s),
        "a sampled function with indirect /Size, /Domain and /Range must still \
         evaluate: {s:?}"
    );
}
