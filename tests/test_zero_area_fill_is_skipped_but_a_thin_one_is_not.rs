//! A fill with exactly zero area is drawn as the thinnest line along its
//! edge, without walking the rasteriser's fill. A fill that is merely *thin*
//! is filled as it stands.
//!
//! ISO 32000-1:2008 §10.6.4: "A shape shall be scan-converted by painting
//! any pixel whose square region intersects the shape, no matter how small
//! the intersection." A path enclosing no area has no interior to fill, but
//! its edge still crosses pixels, and those are painted (a hairline). An
//! AutoCAD sheet emits 2,461 such fills per render, so they take the stroke
//! path rather than the fill.
//!
//! **The near-zero case is the trap.** tiny-skia carries a
//! `SCALAR_NEARLY_ZERO` of 1/4096, and applying that tolerance to
//! *user-space* bounds looks like the same test. It is not: a path 1/4096 pt
//! wide under a 4096x CTM is a full device pixel of ink, to be filled. So the
//! extent test is for equality with zero and nothing else.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A 200x200 page whose content is `content`.
fn page_with(content: &[u8]) -> Vec<u8> {
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);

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

/// Count of pixels darker than 250 on the mean channel.
fn inked(content: &[u8]) -> usize {
    let doc = PdfDocument::from_bytes(page_with(content)).expect("open synthetic pdf");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode png")
        .to_rgba8();
    px.pixels()
        .filter(|p| {
            let [r, g, b, _] = p.0;
            (u32::from(r) + u32::from(g) + u32::from(b)) / 3 < 250
        })
        .count()
}

#[test]
fn test_path_one_four_thousand_ninety_sixth_wide_under_a_4096x_scale_still_paints() {
    // 1/4096 pt wide in user space, scaled by 4096 in x: one device pixel of
    // ink, 200 rows of it. This is tiny-skia's own SCALAR_NEARLY_ZERO as a
    // user-space width, and it is the case a tolerance-based guard destroys.
    let ink = inked(b"q 4096 0 0 1 0 0 cm 0 0 0 rg 0 0 0.000244140625 200 re f Q\n");
    assert!(
        ink > 100,
        "a 1/4096 pt path under a 4096x CTM is a full device pixel wide and must paint \
         (got {ink} inked pixels). Rejecting a fill on a NEAR-zero user-space extent \
         drops it: the user-space width says nothing about the painted width until the \
         transform is applied, so the extent test must be for equality with zero."
    );
}

#[test]
fn test_path_of_exactly_zero_width_paints_a_hairline() {
    // A collinear subpath, written with `m`/`l` as a zero-area fill arrives:
    // it paints the column its edge crosses, one pixel wide, not a band.
    let ink = inked(b"0 0 0 rg 20 20 m 20 120 l 20 120 l h f\n");
    assert!(
        (50..=400).contains(&ink),
        "a zero-width fill paints a hairline along its edge, about 100 pixels \
         (got {ink} inked pixels)"
    );
}

#[test]
fn test_ordinary_fill_is_untouched() {
    // The control. Without it, a build that rejected every fill would satisfy
    // the zero-width assertion above and look correct.
    let ink = inked(b"0 0 0 rg 20 20 100 100 re f\n");
    assert!(
        ink > 9000,
        "a 100x100 pt fill at 72 dpi is ~10,000 pixels of ink and must be unaffected \
         by the degenerate-path guard (got {ink})"
    );
}
