//! ISO 32000-1:2008 §8.6.5.4 — a `/Lab` fill paints its colour, and an
//! `/Indexed` palette over a Lab base is scaled to Lab's ranges.
//!
//! **Two defects, one commit, because fixing either alone is worse than
//! fixing neither.**
//!
//! §8.6.5.4 (`docs/spec/pdf.md:10416`): a Lab space's components "represent the
//! *L\**, *a\**, and *b\** components of a CIE 1976 *L\*a\*b\** space. The range
//! of the first (*L\**) component shall be 0 to 100; the ranges of the second
//! and third … shall be defined by the **Range** entry", defaulting to
//! `[-100 100 -100 100]`.
//!
//! The renderer's colour dispatch had no `Lab` arm. Everything unrecognised
//! fell through to "treat the first component as gray", so `50 20 -30 sc` read
//! *L\** = 50 as a grey level of 50 — far outside 0..1 — and clamped to **pure
//! white**. The projection itself was already written and correct; it was
//! simply never reached.
//!
//! §8.6.6.3 (`:10963`) is the reason the second half cannot wait. An Indexed
//! palette's bytes are not colours, they are scaled coordinates:
//!
//! > Each byte shall be an unsigned integer in the range 0 to 255 that shall be
//! > **scaled to the range of the corresponding colour component in the base
//! > colour space**; that is, 0 corresponds to the minimum value in the range
//! > for that component, and 255 corresponds to the maximum.
//!
//! The palette decode divided every byte by 255 unconditionally, which is right
//! only while every reachable base has 0..1 components. Adding the Lab arm makes
//! Lab reachable as an Indexed base — §8.6.6.3 names it explicitly — and `/255`
//! then reads *L\** = 100 as 0.39 and cannot express a negative `a*` at all.
//! Landing the arm without the scaling would introduce a wrong-colour bug in the
//! same change that fixes one.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100x100 page painting a rectangle over the middle under `content`, with
/// `resources` supplying the colour space. The page is white elsewhere, so the
/// centre pixel is the fill and nothing else can contribute to it.
fn page(content: &str, resources: &str) -> Vec<u8> {
    let body = format!("{content}\n20 20 60 60 re\nf\n").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << {resources} >> >>"
        )
        .into_bytes(),
        [
            format!("<< /Length {} >>\nstream\n", body.len()).into_bytes(),
            body,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];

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

/// The RGB of the pixel at the centre of the filled rectangle.
fn fill_rgb(content: &str, resources: &str) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(page(content, resources)).expect("fixture should parse");
    let img =
        render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page 0 should render");
    let (w, h) = (img.width as usize, img.height as usize);
    let (x, y) = (w / 2, h / 2);
    let i = (y * w + x) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

/// A Lab space with the default `/Range`, per Table 65.
const LAB: &str = "/ColorSpace << /CS0 [/Lab << /WhitePoint [0.9505 1.0 1.089] \
                   /Range [-100 100 -100 100] >>] >>";

fn is_greyish((r, g, b): (u8, u8, u8)) -> bool {
    let max = r.max(g).max(b) as i32;
    let min = r.min(g).min(b) as i32;
    max - min <= 12
}

#[test]
fn test_mid_lightness_lab_fill_is_not_white() {
    // The headline case from the report: `50 20 -30 sc` is a mid-lightness
    // slightly blue-violet tone. Falling through to first-as-gray read L* = 50
    // as a grey level and clamped to white.
    let rgb = fill_rgb("/CS0 cs\n50 20 -30 sc", LAB);
    assert!(
        !(rgb.0 > 240 && rgb.1 > 240 && rgb.2 > 240),
        "a Lab fill of L*=50 a*=20 b*=-30 rendered white ({rgb:?}); §8.6.5.4 \
         says the components convert through CIE 1976 L*a*b*, and treating L* \
         as a grey level clamps every mid-tone to white"
    );
    assert!(
        !is_greyish(rgb),
        "a*=20 b*=-30 is chromatic, so the result must not be neutral: {rgb:?}"
    );
}

#[test]
fn test_lab_lightness_endpoints_pin_black_and_white() {
    // The counter-cases that a "make everything mid-grey" fix would fail.
    // §8.6.5.4: L* runs 0 to 100.
    let black = fill_rgb("/CS0 cs\n0 0 0 sc", LAB);
    let white = fill_rgb("/CS0 cs\n100 0 0 sc", LAB);
    assert!(black.0 < 30 && black.1 < 30 && black.2 < 30, "L*=0 is black, got {black:?}");
    assert!(
        white.0 > 225 && white.1 > 225 && white.2 > 225,
        "L*=100 is white, got {white:?}"
    );
}

#[test]
fn test_neutral_lab_fill_is_grey() {
    // a* = b* = 0 is the neutral axis at any lightness. This separates "the Lab
    // arm is wired" from "the projection is right": a reader that mixed the
    // components up would tint this.
    let rgb = fill_rgb("/CS0 cs\n50 0 0 sc", LAB);
    assert!(
        is_greyish(rgb),
        "L*=50 a*=0 b*=0 is on the neutral axis and must be grey, got {rgb:?}"
    );
    assert!(rgb.0 > 90 && rgb.0 < 160, "L*=50 is a mid grey, got {rgb:?}");
}

#[test]
fn test_device_gray_fill_is_unchanged() {
    // The regression guard named in the plan: DeviceGray is the family the
    // broken fallback was pretending to be, so it must be untouched.
    let rgb = fill_rgb("0.5 g", "");
    assert!(
        is_greyish(rgb) && rgb.0 > 100 && rgb.0 < 150,
        "a DeviceGray 0.5 fill must still be mid-grey, got {rgb:?}"
    );
}

#[test]
fn test_indexed_palette_over_a_lab_base_is_scaled_to_labs_ranges() {
    // §8.6.6.3: a palette byte is "scaled to the range of the corresponding
    // colour component in the base colour space". For Lab that is L* in 0..100
    // and a*/b* in the /Range, not 0..1.
    //
    // Entry 1 is <80 80 80>: byte 0x80 is the midpoint, so L* = 50, a* = 0,
    // b* = 0 — the neutral mid grey asserted above. Under an unconditional
    // /255 it would instead be L* = 0.5, a* = 0.5, b* = 0.5: essentially black.
    let resources = "/ColorSpace << /Pal [/Indexed [/Lab << /WhitePoint [0.9505 1.0 1.089] \
                     /Range [-100 100 -100 100] >>] 1 <000000 808080>] >>";
    let rgb = fill_rgb("/Pal cs\n1 scn", resources);
    assert!(
        is_greyish(rgb),
        "palette entry <80 80 80> over a Lab base is a* = b* = 0, so neutral: {rgb:?}"
    );
    assert!(
        rgb.0 > 90 && rgb.0 < 160,
        "byte 0x80 scales to L* = 50, a mid grey; an unconditional /255 would \
         read L* = 0.5 and paint near-black. Got {rgb:?}"
    );
}

#[test]
fn test_indexed_palette_over_a_device_rgb_base_is_unchanged() {
    // The counter-case for the scaling change: DeviceRGB components really are
    // 0..1, so this path must divide by 255 exactly as before. Entry 1 of
    // <FF0000 0000FF> is pure blue.
    let resources = "/ColorSpace << /Pal [/Indexed /DeviceRGB 1 <FF0000 0000FF>] >>";
    let rgb = fill_rgb("/Pal cs\n1 scn", resources);
    assert!(
        rgb.2 > 200 && rgb.0 < 60 && rgb.1 < 60,
        "index 1 of <FF0000 0000FF> over DeviceRGB is pure blue, got {rgb:?}"
    );
}

#[test]
fn test_indexed_base_index_zero_still_resolves() {
    // §8.6.6.3: "Setting the current stroking or nonstroking colour space to an
    // Indexed colour space shall initialize the corresponding current colour to
    // 0." Index 0 of the same palette is red, and pinning it keeps the stride
    // honest — an off-by-one in the palette offset would swap these two.
    let resources = "/ColorSpace << /Pal [/Indexed /DeviceRGB 1 <FF0000 0000FF>] >>";
    let rgb = fill_rgb("/Pal cs\n0 scn", resources);
    assert!(
        rgb.0 > 200 && rgb.1 < 60 && rgb.2 < 60,
        "index 0 of <FF0000 0000FF> is pure red, got {rgb:?}"
    );
}
