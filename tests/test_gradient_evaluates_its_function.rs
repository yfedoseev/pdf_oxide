//! ISO 32000-1:2008 §8.7.4.5.3 — an axial shading's colour at *t* is its
//! function's output at *t*, whatever the function's type.
//!
//! §8.7.4.5.3 (`docs/spec/pdf.md:13141`) with §7.10 (`:6731`): the shading
//! evaluates `/Function` at the parametric distance along the axis. Nothing in
//! either clause privileges one `/FunctionType` over another, and §7.10.1
//! allows `/Function` to be **an array of n 1-out functions** in place of one
//! n-out function.
//!
//! `evaluate_pdf_function_at` is the only evaluator the axial and radial paths
//! reach, and it refused three separate shapes, each for its own reason:
//!
//! 1. **A function array** — it opens with `func.as_dict()?`, and an array is
//!    not a dictionary.
//! 2. **`/FunctionType 4`** — no arm; the match ended in `_ => None`.
//! 3. **A `/FunctionType 0` whose `/BitsPerSample` is not 8** — an explicit
//!    early return, justified by a comment claiming "currently the only
//!    consumer is /BC", which was false: this path is a consumer.
//!
//! Every one of those returns `None`, and the caller's outermost safety net
//! then paints a **black-to-white grey ramp**. So a gradient exported with any
//! of these three shapes silently lost its colour. §7.10.2 admits
//! BitsPerSample of 1, 2, 4, 8, 12, 16, 24 and 32, so the 8-bit restriction
//! rejects seven of the eight legal depths.
//!
//! Three rejections means three red-on-baseline cases, not one. Each test below
//! pins a distinctly *coloured* ramp, because the failure mode is specifically a
//! greyscale one: asserting merely "not black" would pass on the broken path at
//! every stop except the first.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200x50 page painting `sh` over the whole area with the given shading
/// dictionary body. The axis runs the full width, so sampling across the
/// raster walks the ramp.
fn page_with_shading(shading_body: &str, extra_objects: &[Vec<u8>]) -> Vec<u8> {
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
        shading_body.as_bytes().to_vec(),
    ];
    for o in extra_objects {
        objects.push(o.clone());
    }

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

/// Sample the painted row at 10%, 50% and 90% across the axis.
fn ramp_samples(shading_body: &str, extra: &[Vec<u8>]) -> [(u8, u8, u8); 3] {
    let doc =
        PdfDocument::from_bytes(page_with_shading(shading_body, extra)).expect("fixture parses");
    let img =
        render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page 0 should render");
    let (w, h) = (img.width as usize, img.height as usize);
    let y = h / 2;
    let at = |frac: f32| -> (u8, u8, u8) {
        let x = ((w as f32 - 1.0) * frac).round() as usize;
        let i = (y * w + x) * 4;
        (img.data[i], img.data[i + 1], img.data[i + 2])
    };
    [at(0.1), at(0.5), at(0.9)]
}

/// A stream object with a binary body.
///
/// The body must stay `[u8]` end to end: routing it through a Rust `String`
/// re-encodes every byte above 0x7F as two UTF-8 bytes, so a sample of 0xFF
/// becomes 0xC3 0xBF and the function reads a different ramp than the one the
/// test means to write.
fn stream_object(dict_without_length: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict_without_length} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// A black-to-white grey ramp is exactly the fallback this issue is about, so
/// "every sample is neutral" is the signature to fail on.
fn all_neutral(s: &[(u8, u8, u8); 3]) -> bool {
    s.iter().all(|&(r, g, b)| {
        let mx = r.max(g).max(b) as i32;
        let mn = r.min(g).min(b) as i32;
        mx - mn <= 10
    })
}

fn chromatic(s: &[(u8, u8, u8); 3]) -> bool {
    !all_neutral(s)
}

/// Two type 2 sub-functions stitched — the shape a gradient exported by an
/// authoring tool usually has, and the control: this already worked.
#[test]
fn test_stitched_exponential_gradient_is_still_coloured() {
    let shading = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
                   /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] \
                   /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>";
    let s = ramp_samples(shading, &[]);
    assert!(chromatic(&s), "the control gradient must be coloured, not a grey ramp: {s:?}");
    assert!(s[0].0 > s[2].0, "red falls along the axis: {s:?}");
    assert!(s[0].2 < s[2].2, "blue rises along the axis: {s:?}");
}

/// §7.10.1 allows `/Function` to be an array of n 1-out functions instead of
/// one n-out function. `evaluate_pdf_function_at` opened with
/// `func.as_dict()?`, so an array was rejected outright.
#[test]
fn test_function_array_gradient_is_coloured() {
    // Three 1-out type 2 functions: red 1 -> 0, green flat 0, blue 0 -> 1.
    let shading = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
                   /Extend [true true] /Function [6 0 R 7 0 R 8 0 R] >>";
    let extra = [
        b"<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>".to_vec(),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >>".to_vec(),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >>".to_vec(),
    ];
    let s = ramp_samples(shading, &extra);
    assert!(
        chromatic(&s),
        "a /Function array must be evaluated componentwise; a grey ramp means \
         the array was rejected and the black-to-white fallback painted: {s:?}"
    );
    assert!(s[0].0 > 150 && s[0].2 < 100, "near t = 0 the array's components are red: {s:?}");
    assert!(s[2].2 > 150 && s[2].0 < 100, "near t = 1 they are blue: {s:?}");
}

/// `/FunctionType 4` had no arm at all in the shading evaluator.
#[test]
fn test_type4_calculator_gradient_is_coloured() {
    // t -> (1 - t, 0, t): the same red-to-blue ramp, computed in PostScript.
    let program = b"{ dup 1 exch sub exch 0 exch }";
    let shading = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
                   /Extend [true true] /Function 6 0 R >>";
    let func = stream_object("/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1]", program);
    let s = ramp_samples(shading, &[func]);
    assert!(
        chromatic(&s),
        "a /FunctionType 4 gradient must be evaluated, not fall back to the \
         black-to-white ramp: {s:?}"
    );
    assert!(s[0].0 > s[2].0, "red falls along the axis: {s:?}");
    assert!(s[0].2 < s[2].2, "blue rises along the axis: {s:?}");
}

/// §7.10.2 admits `/BitsPerSample` of 1, 2, 4, 8, 12, 16, 24 and 32. The
/// evaluator rejected all but 8, so seven of the eight legal depths painted a
/// grey ramp. 16 is the common one for a smooth ramp.
#[test]
fn test_sixteen_bit_sampled_gradient_is_coloured() {
    // Two samples, 3 outputs, 16 bits each: red (FFFF 0000 0000) then blue
    // (0000 0000 FFFF).
    let samples: Vec<u8> = vec![
        0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, // red
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, // blue
    ];
    let shading = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
                   /Extend [true true] /Function 6 0 R >>";
    let func = stream_object(
        "/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [2] /BitsPerSample 16",
        &samples,
    );
    let s = ramp_samples(shading, &[func]);
    assert!(
        chromatic(&s),
        "a 16-bit sampled gradient must be evaluated; §7.10.2 admits 1, 2, 4, \
         8, 12, 16, 24 and 32 bits per sample: {s:?}"
    );
    assert!(s[0].0 > s[2].0, "red falls along the axis: {s:?}");
    assert!(s[0].2 < s[2].2, "blue rises along the axis: {s:?}");
}

/// The 8-bit case must keep working — it is the one depth that was already
/// accepted, and the counter-case for the widening above.
#[test]
fn test_eight_bit_sampled_gradient_is_unchanged() {
    let samples: Vec<u8> = vec![0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF];
    let shading = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
                   /Extend [true true] /Function 6 0 R >>";
    let func = stream_object(
        "/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [2] /BitsPerSample 8",
        &samples,
    );
    let s = ramp_samples(shading, &[func]);
    assert!(chromatic(&s), "the 8-bit case already worked: {s:?}");
    assert!(s[0].0 > s[2].0, "red falls along the axis: {s:?}");
    assert!(s[0].2 < s[2].2, "blue rises along the axis: {s:?}");
}

/// A shading whose `/Function` genuinely cannot be evaluated has no colour at
/// any point (§8.7.4.5.3, Table 80), so it paints nothing; an invented
/// black-to-white ramp would be a plausible but wrong result.
#[test]
fn test_unreadable_function_paints_nothing() {
    let shading = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
                   /Extend [true true] /Function << /FunctionType 9 >> >>";
    let doc = PdfDocument::from_bytes(page_with_shading(shading, &[])).expect("fixture parses");
    let img =
        render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page 0 should render");
    let (w, h) = (img.width as usize, img.height as usize);
    let painted = (0..w).any(|x| {
        let j = ((h / 2) * w + x) * 4;
        img.data[j] < 250
    });
    assert!(!painted, "an unsupported /FunctionType must leave the region blank");
}

/// §7.10.4: a stitching function runs a different subfunction on each
/// subdomain `[Bounds[i-1], Bounds[i])`, so its output may jump at every bound —
/// including the bounds of a stitching function nested inside it, and a bound
/// repeated to leave a zero-width middle piece. Each jump is a hard edge.
///
/// The ramp was sampled at evenly spaced stops that know nothing of the
/// bounds, so each jump was blended over a whole stop interval, and where the
/// jumps fell unevenly between the stops one colour took part of the other's
/// share of the axis.
///
/// Five copies of a green | blue piece (the middle piece of each, from green
/// to blue, is zero-width) across a 200-pixel axis: 20 pixels of each colour
/// in turn, with nothing in between.
#[test]
fn test_stitched_gradient_jumps_are_hard_edges_at_their_bounds() {
    let shading = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] \
                   /Domain [0 5] /Extend [false false] /Function << /FunctionType 3 \
                   /Domain [0 5] /Bounds [1 2 3 4] /Encode [0 1 0 1 0 1 0 1 0 1] \
                   /Functions [6 0 R 6 0 R 6 0 R 6 0 R 6 0 R] >> >>";
    let extra = [
        b"<< /FunctionType 3 /Domain [0 1] /Bounds [.5 .5] /Encode [0 1 0 1 0 1] \
                   /Functions [ \
                   << /FunctionType 2 /Domain [0 1] /C0 [0 1 0] /C1 [0 1 0] /N 1 >> \
                   << /FunctionType 2 /Domain [0 1] /C0 [0 1 0] /C1 [0 0 1] /N 1 >> \
                   << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >> ] >>"
            .to_vec(),
    ];
    let doc = PdfDocument::from_bytes(page_with_shading(shading, &extra)).expect("fixture parses");
    let img =
        render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page 0 should render");
    let (w, h) = (img.width as usize, img.height as usize);
    let y = h / 2;
    let (mut green, mut blue, mut mixed) = (0usize, 0usize, Vec::new());
    for x in 0..w {
        let i = (y * w + x) * 4;
        let (r, g, b) = (img.data[i], img.data[i + 1], img.data[i + 2]);
        if r < 10 && g > 245 && b < 10 {
            green += 1;
        } else if r < 10 && g < 10 && b > 245 {
            blue += 1;
        } else {
            mixed.push((x, (r, g, b)));
        }
    }
    assert!(
        mixed.len() <= 9,
        "nine jumps are nine hard edges, at most one blended pixel each; \
         {} pixels are neither green nor blue: {:?}",
        mixed.len(),
        &mixed[..mixed.len().min(12)]
    );
    assert!(
        green.abs_diff(blue) <= 2,
        "green and blue share the axis equally: {green} green, {blue} blue"
    );
    // The first piece of each period is green: the 10th pixel is green, the
    // 30th blue.
    let at = |x: usize| {
        let i = (y * w + x) * 4;
        (img.data[i], img.data[i + 1], img.data[i + 2])
    };
    assert_eq!(at(10), (0, 255, 0), "first half of the first period");
    assert_eq!(at(30), (0, 0, 255), "second half of the first period");
}
