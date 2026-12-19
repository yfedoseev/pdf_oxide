//! A soft mask modulates the paint it is in force for, and nothing else.
//!
//! ISO 32000-1:2008 §11.6.4.3 says the current soft mask "shall be used to
//! modify the results of subsequent painting operations" — *the results of
//! the painting*, not the page. §11.3.3 gives the composite as a blend
//! between the painted result and what was there before, weighted by the
//! mask, so a pixel the paint never reached composites to what it already
//! was, whatever the mask says there.
//!
//! That identity is what an earlier report turns into a saving: the modulation ran two
//! full-canvas per-pixel loops on **every** Fill and Stroke executed under an
//! ExtGState `/SMask`, so its cost was O(canvas) where the paint is O(shape).
//! PowerPoint decomposes one soft-edge or shadow effect into a stack of
//! masked fills — 20 on one measured page, 39 on another — and the two loops
//! were 81-90% of total wall clock at both 1920x1080 and 3840x2160.
//!
//! Skipping a pixel whose destination still equals the pre-paint snapshot is
//! exact rather than approximate: `m * d + (1 - m) * d` is `d` for every `m`,
//! with no rounding and no dependence on the mask. So this file asserts the
//! *behaviour* the skip must not change — the mask still attenuates where the
//! paint landed, and the page outside it is untouched — and the module test
//! `a_soft_mask_skips_the_pixels_the_paint_did_not_touch` asserts the saving,
//! which no rendered page can show.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A 200x200 page carrying a luminosity soft mask that is white (opaque) over
/// the left half of the page and black (transparent) over the right, and a
/// black fill covering the middle band only.
///
/// Three regions therefore answer differently, which is what makes the test
/// discriminating: inside the paint and under white mask (ink), inside the
/// paint and under black mask (paper, because the mask hides it), and
/// outside the paint entirely (paper, and never visited).
fn masked_fill_pdf() -> Vec<u8> {
    // The mask form: white rectangle over the left half only. Luminosity 0
    // elsewhere is alpha 0, which is the spec's default backdrop.
    let mask_form: &[u8] = b"1 1 1 rg 0 0 100 200 re f";
    // The page paints a black band across the full width, y 80..120.
    let content: &[u8] = b"/GS1 gs 0 0 0 rg 0 80 200 40 re f";

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << /ExtGState << /GS1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);

    objs.push(
        b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R /BC [0] >> >>".to_vec(),
    );

    let mut o6 = format!(
        "<< /Type /XObject /Subtype /Form /FormType 1 /BBox [0 0 200 200] \
         /Resources << >> /Group << /Type /Group /S /Transparency /CS /DeviceGray >> \
         /Length {} >>\nstream\n",
        mask_form.len()
    )
    .into_bytes();
    o6.extend_from_slice(mask_form);
    o6.extend_from_slice(b"\nendstream");
    objs.push(o6);

    let mut out = b"%PDF-1.4\n".to_vec();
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

/// Mean grey of the 12x12 block centred on `(cx, cy)` in device pixels.
fn block_grey(px: &[u8], w: usize, cx: usize, cy: usize) -> f64 {
    let (mut s, mut n) = (0.0, 0.0);
    for y in (cy - 6)..(cy + 6) {
        for x in (cx - 6)..(cx + 6) {
            let i = (y * w + x) * 4;
            s += (f64::from(px[i]) + f64::from(px[i + 1]) + f64::from(px[i + 2])) / 3.0;
            n += 1.0;
        }
    }
    s / n
}

fn render() -> (Vec<u8>, usize) {
    let doc = PdfDocument::from_bytes(masked_fill_pdf()).expect("open synthetic pdf");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let decoded = image::load_from_memory(&img.data)
        .expect("decode png")
        .to_rgba8();
    let w = decoded.width() as usize;
    (decoded.into_raw(), w)
}

#[test]
fn test_paint_survives_where_the_mask_is_opaque() {
    let (px, w) = render();
    // Device y grows downward: PDF y 80..120 is device rows 80..120. Left
    // half is under the white part of the mask, so the fill shows.
    let g = block_grey(&px, w, 50, 100);
    assert!(
        g < 60.0,
        "the band is painted black and the mask is white (luminosity 1) over the left \
         half, so it must survive at full strength — got mean grey {g:.1}"
    );
}

#[test]
fn test_paint_is_hidden_where_the_mask_is_transparent() {
    let (px, w) = render();
    // Same band, right half: mask luminosity 0, so alpha 0 and the paint is
    // composited away entirely.
    let g = block_grey(&px, w, 150, 100);
    assert!(
        g > 240.0,
        "the mask is black (luminosity 0) over the right half, so the band must be \
         composited back to paper there — got mean grey {g:.1}. This is the assertion \
         that fails if the modulation is skipped for pixels the paint DID touch."
    );
}

#[test]
fn test_page_outside_the_paint_is_untouched() {
    let (px, w) = render();
    // Above the band, under the white half of the mask. The paint never
    // reached here, so nothing may change — and this is the region the
    // optimisation skips, so it is the one that would show a mistake in it.
    let g = block_grey(&px, w, 50, 30);
    assert!(
        g > 250.0,
        "the paint never reached this pixel, so the composite is the identity and it \
         must stay paper — got mean grey {g:.1}"
    );
}
