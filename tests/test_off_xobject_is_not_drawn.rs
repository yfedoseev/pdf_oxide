//! A form or image XObject in an off optional-content group is not drawn.
//!
//! The renderer honoured `/OC` on *marked-content sequences* inside a content
//! stream — `excluded_layers_snapshot` and the `BeginMarkedContentDict` arm have
//! been there all along — but not `/OC` on the XObject dictionary itself. So a
//! producer that puts a watermark in a form XObject and switches it off through
//! `/OCProperties/D/OFF` had it painted anyway. The file said not to draw it.
//!
//! ## The clause says more than "skip"
//!
//! Table 96 (`pdf.md:15271`), and `pdf.md:14533` gives image XObjects the same
//! rule in the same words:
//!
//! > **OC** … An optional content group or optional content membership
//! > dictionary … specifying the optional content properties for the form
//! > XObject. **Before the form is processed, its visibility shall be determined
//! > based on this entry. If it is determined to be invisible, the entire form
//! > shall be skipped, as if there were no `Do` operator to invoke it.**
//!
//! Two things follow that a bare "don't paint it" would miss. *Before* the form
//! is processed — so its content stream never executes and no side effect inside
//! it happens. And *entirely* — not clipped, not drawn at zero alpha.
//!
//! Because the two clauses are identical, the check sits at one site in
//! `render_xobject`, ahead of the `/Subtype` dispatch. Fixing only the form arm
//! would leave the crate answering the same question two ways, which is the
//! whole of an earlier report.
//!
//! ## `/OC` is nearly always an indirect reference
//!
//! §7.3.10 permits it and every producer sharing one group between several
//! XObjects writes it that way. `resolve_bdc_properties` accepts a direct
//! dictionary or a `/Properties` name, but a bare reference falls through both
//! and returns `None` — silently "visible". An earlier report in this same release was this
//! exact mistake on `/Group`, so `an_indirect_oc_reference_is_resolved` is not a
//! hypothetical.
//!
//! ## The last test, and the first version of it that proved nothing
//!
//! `a_skipped_form_leaves_no_graphics_state_behind` is the assertion the clause
//! actually turns on. A first version of it stayed **green under the revert**:
//! its form opened with `1 0 0 1 -300 0 cm` and painted at x=100, so the paint
//! landed at x=-200 — off the page — and "no ink on the left half" was true
//! whether the form ran or not. The fixture measured nothing.
//!
//! It now translates by **+150** and measures the *leftmost inked column*
//! instead of a half-page count, which separates three outcomes rather than two:
//!
//! | build | leftmost ink |
//! |---|---|
//! | form drawn (baseline) | ≈150 — the form's own square |
//! | skipped, `cm` did not leak | ≈400 — only the later square |
//! | skipped, `cm` leaked | ≈550 — the later square, displaced |
//!
//! On this tree the third row cannot occur: forms already execute against a
//! cloned graphics state. The row is kept because an implementation that skipped
//! at *paint* time rather than before processing would land there, and that is
//! the distinction "before the form is processed" draws.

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

fn stream(body: &str, extra: &str) -> Vec<u8> {
    format!("<< /Length {} {extra} >>\nstream\n{body}endstream", body.len()).into_bytes()
}

/// A page invoking two form XObjects. `/Fa` paints a black square on the left
/// and carries `/OC` (written as `oc_entry`); `/Fb` paints one on the right and
/// carries none. `config` is the body of `/OCProperties/D`.
fn two_forms(oc_entry: &str, config: &str) -> Vec<u8> {
    let page_content = "q 1 0 0 1 100 400 cm /Fa Do Q\nq 1 0 0 1 400 400 cm /Fb Do Q\n";
    build(&[
        format!(
            "<< /Type /Catalog /Pages 2 0 R \
             /OCProperties << /OCGs [7 0 R] /D << {config} >> >> >>"
        )
        .into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /XObject << /Fa 5 0 R /Fb 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        stream(page_content, ""),
        // 5: the /OC-bearing form
        stream(
            "0 0 0 rg 0 0 80 80 re f\n",
            &format!("/Type /XObject /Subtype /Form /BBox [0 0 80 80] {oc_entry}"),
        ),
        // 6: the control form, no /OC
        stream("0 0 0 rg 0 0 80 80 re f\n", "/Type /XObject /Subtype /Form /BBox [0 0 80 80]"),
        b"<< /Type /OCG /Name (Watermark) >>".to_vec(),
    ])
}

/// Raw RGBA of the rendered page, plus its width, at the default scale.
fn render(pdf: Vec<u8>) -> (Vec<u8>, u32) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    let img = PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render");
    (img.data, img.width)
}

/// Fraction of dark pixels in the left or right half of the page.
fn ink_in_half(rgba: &[u8], width: u32, left: bool) -> f64 {
    let w = width as usize;
    let mut dark = 0usize;
    let mut total = 0usize;
    for (i, px) in rgba.chunks(4).enumerate() {
        let x = i % w;
        let in_half = if left { x < w / 2 } else { x >= w / 2 };
        if !in_half {
            continue;
        }
        total += 1;
        if px[0] < 128 && px[1] < 128 && px[2] < 128 {
            dark += 1;
        }
    }
    dark as f64 / total.max(1) as f64
}

const OFF: &str = "/OFF [7 0 R]";
const ON: &str = "/ON [7 0 R]";

#[test]
fn test_form_xobject_in_an_off_group_is_not_drawn() {
    let (rgba, w) = render(two_forms("/OC << /Type /OCG /Name (Watermark) >>", OFF));
    // The premise: the control form on the right must paint, or "no ink on the
    // left" is satisfied by a blank page.
    assert!(
        ink_in_half(&rgba, w, false) > 0.0,
        "premise: the /OC-free control form must paint"
    );
    assert_eq!(
        ink_in_half(&rgba, w, true),
        0.0,
        "the form carries /OC on an OCG that /OCProperties/D switches off; \
         Table 96 says the entire form shall be skipped"
    );
}

#[test]
fn test_form_xobject_in_an_on_group_is_drawn() {
    // The control. A build that skipped every form carrying /OC — or every form
    // at all — would pass the test above on its own.
    let (rgba, w) = render(two_forms("/OC << /Type /OCG /Name (Watermark) >>", ON));
    assert!(ink_in_half(&rgba, w, true) > 0.0, "an ON group must still be painted");
}

#[test]
fn test_indirect_oc_reference_is_resolved() {
    // §7.3.10: /OC is usually `7 0 R`, because the group is shared. A resolver
    // that accepts only a direct dictionary reads that as "no /OC" and paints.
    let (rgba, w) = render(two_forms("/OC 7 0 R", OFF));
    assert!(ink_in_half(&rgba, w, false) > 0.0, "premise: the control form must paint");
    assert_eq!(
        ink_in_half(&rgba, w, true),
        0.0,
        "/OC 7 0 R must behave exactly as the direct dictionary does — the defect was \
         this same mistake on /Group"
    );
}

#[test]
fn test_image_xobject_in_an_off_group_is_not_drawn() {
    // The twin at `pdf.md:14533`, in the same words. A 2x2 black image scaled
    // over the left half.
    let page_content = "q 200 0 0 200 100 400 cm /Ia Do Q\nq 1 0 0 1 400 400 cm /Fb Do Q\n";
    let pixels = "\u{0}\u{0}\u{0}\u{0}\u{0}\u{0}\u{0}\u{0}\u{0}\u{0}\u{0}\u{0}";
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R \
           /OCProperties << /OCGs [7 0 R] /D << /OFF [7 0 R] >> >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /XObject << /Ia 5 0 R /Fb 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        stream(page_content, ""),
        stream(
            pixels,
            "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace \
             /DeviceRGB /BitsPerComponent 8 /OC 7 0 R",
        ),
        stream("0 0 0 rg 0 0 80 80 re f\n", "/Type /XObject /Subtype /Form /BBox [0 0 80 80]"),
        b"<< /Type /OCG /Name (Watermark) >>".to_vec(),
    ]);
    let (rgba, w) = render(pdf);
    assert!(ink_in_half(&rgba, w, false) > 0.0, "premise: the control form must paint");
    assert_eq!(
        ink_in_half(&rgba, w, true),
        0.0,
        "pdf.md:14533 gives image XObjects the same rule; fixing only the form \
         arm leaves the crate answering one question two ways"
    );
}

/// The leftmost inked column, in PDF user-space x, or `None` if the page is
/// blank. The page is 612 wide and unrotated, so device x maps back linearly.
fn leftmost_ink_x(rgba: &[u8], width: u32) -> Option<f64> {
    let w = width as usize;
    let scale = 612.0 / width as f64;
    rgba.chunks(4)
        .enumerate()
        .filter(|(_, px)| px[0] < 128 && px[1] < 128 && px[2] < 128)
        .map(|(i, _)| (i % w) as f64 * scale)
        .fold(None, |acc: Option<f64>, x| Some(acc.map_or(x, |a| a.min(x))))
}

#[test]
fn test_skipped_form_leaves_no_graphics_state_behind() {
    // "As if there were no Do": the form's content stream is never executed, so
    // neither its paint nor the `cm` it opens with can be observed afterwards.
    // Measuring the leftmost inked column rather than a half-page count is what
    // separates "the form ran" (≈150) from "the cm leaked" (≈550); see the
    // module note for why the first version of this test proved neither.
    let page_content = "q /Fa Do 0 0 0 rg 400 400 80 80 re f Q\n";
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R \
           /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /XObject << /Fa 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        stream(page_content, ""),
        stream(
            "1 0 0 1 150 0 cm 0 0 0 rg 0 400 80 80 re f\n",
            "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /OC 6 0 R",
        ),
        b"<< /Type /OCG /Name (Watermark) >>".to_vec(),
    ]);
    let (rgba, w) = render(pdf);
    let left = leftmost_ink_x(&rgba, w).expect(
        "the square painted after the skipped Do must survive — an empty page \
         would satisfy every bound below",
    );
    assert!(
        left > 380.0,
        "leftmost ink at x={left:.0}; ≈150 means the skipped form painted \
         anyway"
    );
    assert!(
        left < 420.0,
        "leftmost ink at x={left:.0}; ≈550 means the skipped form's `cm` \
         displaced the square drawn after it, so the form was skipped at paint \
         time rather than before processing"
    );
}
