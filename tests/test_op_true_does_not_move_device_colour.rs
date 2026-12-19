//! `/OP true` changes nothing on a composite raster.
//!
//! `0 g` under `/OP true` painted `#231F20`; `0 0 0 rg` painted `(54,54,57)`.
//! Not approximately black — measurably, reproducibly off, on every fill,
//! stroke and glyph of any page that set `/OP` or `/op`.
//!
//! ## One sentence settles it
//!
//! §8.6.7 (`pdf.md:12088`):
//!
//! > **If overprinting is not supported, the value of the overprint parameter
//! > shall be ignored.**
//!
//! An RGB composite raster produces no physical separations. It does not
//! support overprinting. Therefore `/OP true` must change nothing on it.
//!
//! That is a stronger anchor than the §11.7.4.1 sentence the issue quotes
//! (`pdf.md:24410`, *"The remaining colorants shall be either erased or left
//! unchanged"*), which is about the colorants an operation does **not** mark
//! and leaves an RGB target's obligations open.
//!
//! ## The arithmetic, which needs no ink model
//!
//! `0 g` was converted to CMYK (`k = 1 − g`), composed with `B = c_s`, then
//! written back through `cmyk_to_rgb` — whose corner table is a **measured ink
//! table**, not the naive complement. `src/color/mod.rs` carries a doctest on
//! it: `cmyk_to_rgb(0,0,0,1) == [0x23,0x1F,0x20]`, and `0.1373 × 255 = 35 =
//! 0x23`. So black left the round-trip as `#231F20`.
//!
//! The correction is to skip the composition, not to change the table: the
//! table is right about ink, and there is no ink on a composite raster.
//!
//! ## Scope, and what is deliberately still composed
//!
//! The bail-out is extended to `SourceCsClass::OtherProcess` — `DeviceGray`,
//! `DeviceRGB`, `CalGray`, `CalRGB`, `ICCBased` — joining
//! `SeparationOrDeviceN`, which already bailed for a different reason.
//!
//! **`DeviceCmykDirect` is still composed.** Its colour has to pass through
//! `cmyk_to_rgb` regardless, because that *is* its colour; there is no
//! round-trip to avoid.
//!
//! **The separations surface keeps every class**, because it produces real
//! plates and overprinting *is* supported there.
//! `tests/test_separation_compatible_overprint.rs` pins that surface byte-exact
//! through `render_separations` — including case QA-A4, which asserts the
//! DeviceGray→CMYK conversion under `/OP true` and is **correct**, because it
//! renders separations rather than a composite. The issue flags QA-A4 as
//! "currently pinned by a test" and asks which surface it measures; it measures
//! the other one, so it needed no change.
//!
//! ## One assertion did have to change, with its reason
//!
//! `adversarial_rgb_overprint_paint_gamut_compresses_no_panic` asserted
//! `(127, 209, 143)` for green at α=0.5 over white, calling the shift "the
//! physically-correct consequence of unifying the composite path on process
//! inks". Plain source-over gives `(127, 255, 127)`, which is arithmetic.
//!
//! CONTRIBUTING §1 wants a written reason. There are two: the clause above, and
//! that test's own comment four lines above the value — *"the visible RGB
//! doesn't have a useful reference under a constant ICC, so the probe checks
//! only the graceful-completion property"* — after which it asserted a
//! byte-exact RGB read off the implementation.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{ImageFormat, PageRenderer, RenderOptions};

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A 100×100 page running `content`, with `/Ov` in `/ExtGState` set to
/// `extgstate` (empty means no `/ExtGState` resource at all).
fn page(content: &str, extgstate: &str) -> Vec<u8> {
    let res = if extgstate.is_empty() {
        String::new()
    } else {
        format!("/ExtGState << /Ov << /Type /ExtGState {extgstate} >> >>")
    };
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
             /Resources << {res} /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn rgba(pdf: Vec<u8>) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render")
        .data
}

/// The same drawing with and without `/OP true` in front of it.
///
/// The empty-backdrop property is what makes this device-policy independent:
/// with nothing underneath, overprint has nothing to merge with, so any
/// difference at all is the round-trip and not a compositing decision.
fn with_and_without_op(draw: &str) -> (Vec<u8>, Vec<u8>) {
    let plain = page(draw, "");
    let overprinted = page(&format!("/Ov gs\n{draw}"), "/OP true /op true");
    (rgba(plain), rgba(overprinted))
}

#[test]
fn test_zero_g_renders_identically_with_and_without_op_true() {
    let (plain, overprinted) = with_and_without_op("0 g\n10 10 80 80 re\nf\n");
    assert_eq!(
        plain, overprinted,
        "§8.6.7 (pdf.md:12088): an RGB raster does not support overprinting, \
         so /OP true is ignored. `0 g` went through cmyk_to_rgb's measured ink \
         table and came back #231F20"
    );
}

#[test]
fn test_zero_rgb_renders_identically_with_and_without_op_true() {
    // The `(54,54,57)` case.
    let (plain, overprinted) = with_and_without_op("0 0 0 rg\n10 10 80 80 re\nf\n");
    assert_eq!(plain, overprinted, "");
}

#[test]
fn test_a_stroke_in_device_space_is_unmoved_by_op_true() {
    let (plain, overprinted) = with_and_without_op("0 G\n4 w\n10 10 m\n90 90 l\nS\n");
    assert_eq!(plain, overprinted, "");
}

#[test]
fn test_text_in_device_space_is_unmoved_by_op_true() {
    let (plain, overprinted) =
        with_and_without_op("0 g\nBT /F1 24 Tf 1 0 0 1 10 40 Tm (Ag) Tj ET\n");
    assert_eq!(plain, overprinted, "");
}

#[test]
fn test_op_true_leaves_a_neutral_document_neutral() {
    // The property that needs no reference at all: a page whose only colour
    // operators are `0 g` and `0 G` cannot produce a pixel with a colour cast.
    // The measured ink table's black is #231F20 — R≠G≠B — so a cast is exactly
    // what the round-trip introduced.
    let data = rgba(page(
        "/Ov gs\n0 g\n10 10 80 80 re\nf\n0 G\n2 w\n20 20 60 60 re\nS\n",
        "/OP true /op true",
    ));
    for (i, px) in data.chunks(4).enumerate() {
        assert!(
            px[0] == px[1] && px[1] == px[2],
            "pixel {i} is ({}, {}, {}) — a page drawn only in greys must stay \
             neutral, and the ink table's black is #231F20",
            px[0],
            px[1],
            px[2]
        );
    }
}

#[test]
fn test_an_unused_extgstate_changes_nothing() {
    // **The control the issue already measured.** Declaring the ExtGState
    // without invoking it must not move a pixel — if this ever fails, the
    // resource dictionary alone is changing the render.
    let plain = rgba(page("0 g\n10 10 80 80 re\nf\n", ""));
    let declared = rgba(page("0 g\n10 10 80 80 re\nf\n", "/OP true /op true"));
    assert_eq!(plain, declared, "a declared but unused /ExtGState moved a pixel");
}

#[test]
fn test_a_device_cmyk_fill_is_still_converted() {
    // **The scope control.** `DeviceCmykDirect` is deliberately still composed:
    // its colour goes through `cmyk_to_rgb` because that *is* its colour. `0 0
    // 0 1 k` must therefore paint the ink table's black, not #000000 — the fix
    // must not turn every CMYK page additive.
    let data = rgba(page("0 0 0 1 k\n10 10 80 80 re\nf\n", ""));
    let w = 100usize; // 100 pt at the default scale is >= 100 px; sample by fraction
    let _ = w;
    let total = data.len() / 4;
    let mid = (total / 2) * 4;
    let (r, g, b) = (data[mid], data[mid + 1], data[mid + 2]);
    assert!(
        r > 0x18 && r < 0x30 && g < r && b > g,
        "100% K must paint the measured ink black (#231F20-ish), not pure \
         black: got ({r:#04X}, {g:#04X}, {b:#04X})"
    );
}
