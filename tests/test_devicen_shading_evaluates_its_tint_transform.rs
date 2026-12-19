//! ISO 32000-1:2008 §8.6.6.5 — a `/DeviceN` shading's colour is its tint
//! transform's output, not its ink amounts.
//!
//! §8.6.6.5 (`docs/spec/pdf.md:11248`) makes the tint transform the *definition*
//! of a DeviceN colour: the samples are ink amounts, and a conforming reader
//! maps them into the alternate space through the function. A shading painting
//! through `/DeviceN [/Black] /DeviceCMYK` with a type-4 tint transform came out
//! **exactly neutral in every band** and 30–50 levels **too dark**, where MuPDF,
//! poppler and Ghostscript all show a yellow cast — blue 15–35 below red and
//! green. Two faults at once, which is why the reported measurement is a band
//! profile rather than a page mean: the mean cannot tell them apart.
//!
//! The evaluator existed and was simply not reached from this path.
//!
//! The assertions here are on **hue direction and lightness**, not exact values.
//! A shading is resampled at a fixed number of stops and the alternate-space
//! conversion is approximate, so pinning exact RGB would fail for reasons that
//! have nothing to do with whether the tint transform ran. What distinguishes
//! the defect from a fix is categorical: neutral versus not, and dark versus the
//! value the transform actually produces.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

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

/// A 200x50 page painting `sh` across its whole area.
fn shading_page(shading: &str, extra: &[Vec<u8>]) -> Vec<u8> {
    let content = b"q 0 0 200 50 re W n /Sh0 sh Q\n".to_vec();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
           /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        shading.as_bytes().to_vec(),
    ];
    objects.extend_from_slice(extra);
    assemble(&objects)
}

/// Mean RGB of the painted row at each of three points along the axis.
fn band_profile(pdf: &[u8]) -> [(f32, f32, f32); 3] {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page renders");
    let (w, h) = (img.width as usize, img.height as usize);
    let mut out = [(0.0, 0.0, 0.0); 3];
    for (k, frac) in [0.25f32, 0.5, 0.75].iter().enumerate() {
        let x = ((w as f32 - 1.0) * frac) as usize;
        let (mut r, mut g, mut b, mut n) = (0u64, 0u64, 0u64, 0u64);
        for y in (h / 4)..(3 * h / 4) {
            let i = (y * w + x) * 4;
            r += img.data[i] as u64;
            g += img.data[i + 1] as u64;
            b += img.data[i + 2] as u64;
            n += 1;
        }
        let n = n.max(1) as f32;
        out[k] = (r as f32 / n, g as f32 / n, b as f32 / n);
    }
    out
}

/// A type-4 tint transform taking one ink to CMYK with a deliberate yellow
/// cast: `t -> (0, 0, 0.6*t, 0.4*t)`. Yellow ink subtracts blue, so the painted
/// colour must have B below R and G — the hue direction the reference engines
/// show and the one a neutral render cannot produce.
fn devicen_shading_pdf() -> Vec<u8> {
    let program = b"{ dup 0.6 mul exch 0.4 mul 0 0 4 2 roll }";
    shading_page(
        "<< /ShadingType 2 /ColorSpace 6 0 R /Coords [0 0 200 0] /Extend [true true] \
         /Function 8 0 R >>",
        &[
            // 6: the DeviceN space, one ink, CMYK alternate, type-4 tint transform.
            b"[/DeviceN [/X] /DeviceCMYK 7 0 R]".to_vec(),
            stream_obj("/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1]", program),
            // 8: the shading's own function, ramping the single ink 0 -> 1.
            b"<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >>".to_vec(),
        ],
    )
}

#[test]
fn test_devicen_shading_is_not_painted_neutral() {
    let bands = band_profile(&devicen_shading_pdf());
    let neutral = bands.iter().all(|&(r, g, b)| {
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        mx - mn <= 4.0
    });
    assert!(
        !neutral,
        "every band came out neutral, which is what painting the ink amount \
         instead of the tint transform's output looks like. §8.6.6.5 makes the \
         transform the definition of the colour. Bands: {bands:?}"
    );
}

#[test]
fn test_devicen_hue_follows_the_tint_transform() {
    // The transform emits yellow, which subtracts blue. Asserting the direction
    // rather than exact values: a shading is resampled at fixed stops and the
    // CMYK conversion is approximate, but the sign of B - R cannot flip.
    let bands = band_profile(&devicen_shading_pdf());
    // Skip the first band: near t = 0 the ink is ~0 and every channel is white.
    for (i, &(r, g, b)) in bands.iter().enumerate().skip(1) {
        assert!(
            b < r && b < g,
            "band {i} must carry the transform's yellow cast (blue below red \
             and green); got ({r:.1}, {g:.1}, {b:.1})"
        );
    }
}

#[test]
fn test_devicen_ramp_darkens_along_the_axis() {
    // The single ink ramps 0 -> 1, so the paint gets darker. A fix that
    // evaluated the transform but ignored the shading's own function would
    // produce a flat band and pass the hue test above.
    let bands = band_profile(&devicen_shading_pdf());
    let lum = |(r, g, b): (f32, f32, f32)| r + g + b;
    assert!(
        lum(bands[0]) > lum(bands[1]) && lum(bands[1]) > lum(bands[2]),
        "the ink ramps 0 to 1 along the axis, so each band must be darker than \
         the last: {bands:?}"
    );
}

/// The regression guard the plan names: a plain `DeviceCMYK` axial in the same
/// shape must be unaffected by anything done to the DeviceN path.
#[test]
fn test_device_cmyk_shading_is_unchanged() {
    let pdf = shading_page(
        "<< /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 0 200 0] \
         /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] \
         /C0 [0 0 0 0] /C1 [0 0 1 0] /N 1 >> >>",
        &[],
    );
    let bands = band_profile(&pdf);
    for (i, &(r, g, b)) in bands.iter().enumerate().skip(1) {
        assert!(
            b < r && b < g,
            "the DeviceCMYK control ramps to yellow, so blue falls below red \
             and green: band {i} = ({r:.1}, {g:.1}, {b:.1})"
        );
    }
    assert!(
        bands[2].0 > 200.0 && bands[2].1 > 200.0,
        "pure yellow keeps red and green high: {:?}",
        bands[2]
    );
}
