//! The CMYK forward transform and its inverse are one pair, and K-black is not
//! RGB black.
//!
//! Unified five duplicated CMYK→RGB conversions onto one process-ink
//! model — tetralinear interpolation between 16 measured ink corners, the same
//! shape poppler uses. Two things follow that look like defects and are not,
//! and one that would be a defect and is what this file guards.
//!
//! **`0 g` and `0 0 0 1 k` are different blacks, on purpose.** DeviceGray black
//! is `(0, 0, 0)`; the CMYK 000K corner is the measured `(35, 31, 32)`, because
//! K ink on paper is a very dark grey and not the absence of light. An earlier report asks
//! for a test asserting the two are "the same pixel". They must not be — the
//! issue blesses the process-ink model in the same breath ("the forward model
//! is defensible and stays"), and under that model they cannot be. The
//! converters' `is_document_black` exists precisely because they differ. This
//! file pins the difference so it cannot be "fixed" away, and pins the K value
//! so the model cannot drift.
//!
//! **What would be a defect** is an inverse that does not match the forward
//! transform — a report's first item, "the previous additive inverse fed into the
//! new forward transform", which would make a CMYK round trip land somewhere
//! else. `color::rgb_to_cmyk` is a Newton inversion *of* `cmyk_to_rgb`, so the
//! two move together by construction; the round trip below is the property that
//! says so, and the last test shows the additive complement does not satisfy
//! it, so the assertion is not free.
//!
//! On §8.6.7: the clause restricts the overprint
//! *mode* to DeviceCMYK, not the overprint parameter, and says the effect of
//! overprinting is "device-dependent and is not defined here".

#![cfg(feature = "rendering")]

use pdf_oxide::color::{cmyk_to_rgb, rgb_to_cmyk};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R >>".to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Render the two-square fixture and return `(gray black, cmyk black)`.
fn the_two_blacks() -> ([u8; 3], [u8; 3]) {
    let doc = PdfDocument::from_bytes(page("0 g 10 10 80 80 re f\n0 0 0 1 k 110 10 80 80 re f\n"))
        .expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8();
    (px.get_pixel(50, 50).0, px.get_pixel(150, 50).0)
}

#[test]
fn test_device_gray_black_is_rgb_zero() {
    let (gray, _) = the_two_blacks();
    assert_eq!(gray, [0, 0, 0], "`0 g` is DeviceGray black and has no ink model to go through");
}

#[test]
fn test_cmyk_black_is_the_measured_ink_corner_not_rgb_zero() {
    let (_, cmyk) = the_two_blacks();
    assert_eq!(
        cmyk,
        [35, 31, 32],
        "`0 0 0 1 k` is the 000K process-ink corner. It is deliberately not \
         (0, 0, 0): K ink on paper is a very dark grey, which is what poppler, \
         pdfium and pdf.js each produce in their own way. A test asserting this \
         equals `0 g` would contradict the forward model."
    );
}

#[test]
fn test_two_blacks_are_deliberately_different() {
    // Stated on its own so the intent survives a future reader who meets one of
    // the two values and reads it as a bug.
    let (gray, cmyk) = the_two_blacks();
    assert_ne!(
        gray, cmyk,
        "DeviceGray black and DeviceCMYK black are different colours under a \
         process-ink model, and collapsing them would mean discarding the model"
    );
}

/// RGB values comfortably inside the process gamut.
const IN_GAMUT: &[(f32, f32, f32)] = &[
    (1.0, 1.0, 1.0),
    (0.5, 0.5, 0.5),
    (0.3, 0.4, 0.5),
    (0.8, 0.7, 0.2),
    (0.2, 0.5, 0.6),
];

#[test]
fn test_in_gamut_colour_survives_the_round_trip() {
    // An earlier report's item (1) in property form: the inverse must be the inverse *of
    // this* forward transform. An inverse computed some other way — the
    // additive complement, say — would land somewhere else, which is the next
    // test.
    for &(r, g, b) in IN_GAMUT {
        let (c, m, y, k) = rgb_to_cmyk(r, g, b);
        let (rr, gg, bb) = cmyk_to_rgb(c, m, y, k);
        let err = (rr - r).abs().max((gg - g).abs()).max((bb - b).abs());
        assert!(
            err < 0.02,
            "round trip of ({r}, {g}, {b}) gave ({rr}, {gg}, {bb}) via \
             ({c}, {m}, {y}, {k}) — error {err}"
        );
    }
}

#[test]
fn test_additive_complement_does_not_satisfy_that_property() {
    // The control, and the reason the round-trip assertion is not free. The
    // additive complement `C = 1 - R` is the inverse of `R = 1 - C`, which is
    // the model a fix replaced. Fed into the process-ink forward transform it
    // misses, and by a lot — so a regression that reintroduced it would be
    // caught by the test above rather than passing quietly.
    let mut worst = 0.0f32;
    for &(r, g, b) in IN_GAMUT {
        let (c, m, y) = (1.0 - r, 1.0 - g, 1.0 - b);
        let (rr, gg, bb) = cmyk_to_rgb(c, m, y, 0.0);
        worst = worst
            .max((rr - r).abs())
            .max((gg - g).abs())
            .max((bb - b).abs());
    }
    assert!(
        worst > 0.05,
        "the additive complement must be measurably wrong under the process-ink \
         forward transform, or the round-trip test above proves nothing. Worst \
         channel error was only {worst}"
    );
}
