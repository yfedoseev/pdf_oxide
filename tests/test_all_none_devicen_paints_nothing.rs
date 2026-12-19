//! A `/DeviceN` whose colorant names are all `/None` paints nothing.
//!
//! `[/DeviceN [/None /None] /DeviceRGB fn]` filled at tint `1.0 1.0` painted
//! the whole page **solid black**. It must paint nothing at all.
//!
//! ## The clause says the two spaces are one case
//!
//! §8.6.6.5 (`pdf.md:11396`):
//!
//! > A **DeviceN** colour space whose component colorant names are all **None**
//! > shall always discard its output, just the same as a **Separation** colour
//! > space for **None**; it shall never revert to the alternate colour space.
//! > Reversion shall occur only if at least one colour component (other than
//! > **None**) is specified and is not available on the device.
//!
//! and the `/Separation` twin the code already honoured, §8.6.6.4
//! (`pdf.md:11145`):
//!
//! > The special colorant name **None** shall not produce any visible output.
//! > Painting operations in a **Separation** space with this colorant name
//! > shall have no effect on the current page.
//!
//! Three prohibitions in the first quote — *always discard*, *never revert*,
//! *reversion only if at least one non-`None` component* — plus an explicit
//! statement that the two cases are the same. There is no reading under which
//! painting the alternate is admissible.
//!
//! ## One token
//!
//! `resolve_separation_or_devicen` tested `matches!(type_name,
//! Some("Separation"))`. The rule is about the **colorant names**, not the
//! space *type*, so a `/DeviceN` fell straight past the guard into the
//! tint-transform path below it. The predicate now reads the names, and both
//! spaces reach the transparent RGBA that was already sitting one line down.
//!
//! ## The mixed case is a different clause and is deliberately untouched
//!
//! A `/DeviceN` with *some* `/None` components drops those channels and keeps
//! the rest. `apply_devicen_override` (`resolution/pipeline.rs`) already does
//! that one channel at a time, and `resolution/ink.rs` already refuses to route
//! to a plate named `None`. Those implement the **mixed** rule, whose
//! consequence (drop one channel) is the opposite of this one's (discard
//! everything). `test_a_devicen_with_one_real_colorant_still_paints` is the
//! control that keeps this fix from swallowing them.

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

/// A page filling its whole 100×100 media box through the colour space in
/// object 5, at the tint values in `scn`.
///
/// The tint transform is a Type 2 exponential from `[0 0 0]` to `[0 0 0]` —
/// **black at every tint**. That is deliberate: if the space is (wrongly)
/// reverted to its alternate, the page goes solid black, which is maximally
/// distinguishable from painting nothing. A transform to white would make the
/// defect invisible against the paper.
fn page_with_space(space: &str, scn: &str) -> Vec<u8> {
    let content = format!("/CS0 cs {scn} scn 0 0 100 100 re f\n");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
           /Resources << /ColorSpace << /CS0 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        space.as_bytes().to_vec(),
        // Object 6: the tint transform, black at every tint.
        b"<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [0 0 0] /N 1 >>".to_vec(),
    ])
}

/// Fraction of inked (non-white) pixels.
fn ink(pdf: Vec<u8>) -> f64 {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    let img = PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render");
    let total = img.data.len() / 4;
    let dark = img
        .data
        .chunks(4)
        .filter(|c| c[0] < 200 || c[1] < 200 || c[2] < 200)
        .count();
    dark as f64 / total.max(1) as f64
}

#[test]
fn test_all_none_devicen_paints_nothing() {
    let painted = ink(page_with_space("[/DeviceN [/None /None] /DeviceRGB 6 0 R]", "1.0 1.0"));
    assert_eq!(
        painted, 0.0,
        "§8.6.6.5 (pdf.md:11396): a DeviceN whose colorant names are all None \
         'shall always discard its output … it shall never revert to the \
         alternate colour space'. The guard tested the space type instead of \
         the names, so this reverted and painted {painted:.5} of the page \
        "
    );
}

#[test]
fn test_a_single_none_devicen_paints_nothing() {
    // One component, still all-None. The array form must be handled as well as
    // the two-name case — a fix that only looked at `names.len() == 2` or at
    // the first entry would pass the test above.
    let painted = ink(page_with_space("[/DeviceN [/None] /DeviceRGB 6 0 R]", "1.0"));
    assert_eq!(painted, 0.0, "got {painted:.5}");
}

#[test]
fn test_separation_none_still_paints_nothing() {
    // The twin, which was already correct and must stay correct. §8.6.6.4
    // (pdf.md:11145). If this ever fails, the predicate lost the Separation
    // case while gaining the DeviceN one.
    let painted = ink(page_with_space("[/Separation /None /DeviceRGB 6 0 R]", "1.0"));
    assert_eq!(painted, 0.0, "got {painted:.5}");
}

#[test]
fn test_a_devicen_with_one_real_colorant_still_paints() {
    // **The control, and the reason this fix is narrow.** A DeviceN with *some*
    // None components is the mixed case: those channels drop and the rest are
    // kept, which is a different clause with the opposite consequence. It must
    // still revert to its alternate and paint.
    let painted = ink(page_with_space("[/DeviceN [/None /Spot1] /DeviceRGB 6 0 R]", "1.0 1.0"));
    assert!(
        painted > 0.0,
        "a DeviceN naming at least one real colorant reverts to its alternate \
         (§8.6.6.5's own next sentence) and must paint; got {painted:.5}"
    );
}

#[test]
fn test_a_separation_with_a_real_colorant_still_paints() {
    // The same control on the Separation side, so neither half of the
    // predicate can be widened without a test noticing.
    let painted = ink(page_with_space("[/Separation /Spot1 /DeviceRGB 6 0 R]", "1.0"));
    assert!(painted > 0.0, "got {painted:.5}");
}

#[test]
fn test_an_all_none_devicen_does_not_paint_at_tint_zero_either() {
    // "Always discard" is unconditional — not "discard when the tint would
    // have produced ink". At tint 0 this fixture's transform still yields
    // black, so a build that discarded only on some tints would show here.
    let painted = ink(page_with_space("[/DeviceN [/None /None] /DeviceRGB 6 0 R]", "0.0 0.0"));
    assert_eq!(painted, 0.0, "got {painted:.5}");
}
