//! An image is not smoothed unless `/Interpolate` says so.
//!
//! A 2×2 image scaled to fill a page rendered as four soft gradients instead of
//! four hard quadrants — on every fixture, whether or not the dictionary carried
//! `/Interpolate`.
//!
//! ## The key was read on the wrong path
//!
//! `git grep -n Interpolate -- src/` found six hits and **none in
//! `src/rendering/`**: the extraction path parses it
//! (`extractors/images.rs`), the renderer never saw it. The sampling mode was a
//! constant — Bicubic on upscale, Bilinear on downscale — so there was no
//! predicate to get wrong. The input was never read.
//!
//! ## Table 89 gives the default; §8.9.5.3 gives the *scope*
//!
//! Table 89 (`pdf.md:14512`) gives `/Interpolate` **"Default value: false."**
//! §8.9.5.3 (`pdf.md:14726`) restates it as a requirement:
//!
//! > Image interpolation is enabled by setting the **Interpolate** entry in the
//! > image dictionary to **true**. **It shall be disabled by default** because
//! > it may increase the time required to render the image.
//!
//! "Shall be disabled by default" is normative and unconditional, which is what
//! makes this a defect rather than a rendering preference. The NOTE at
//! `pdf.md:14732` — *"A conforming Reader may choose to not implement this
//! feature of PDF"* — grants latitude in exactly one direction: a reader may
//! decline to interpolate when asked to, never the reverse.
//!
//! **But the clause is scoped, and its first sentence is the scope**
//! (`pdf.md:14716`):
//!
//! > **When the resolution of a source image is significantly lower than that
//! > of the output device, each source sample covers many device pixels.** As a
//! > result, images can appear jaggy or blocky.
//!
//! `/Interpolate` is about **upsampling**. Downsampling is a different
//! operation — many source samples landing in one device pixel are being
//! *averaged*, and there is nothing to interpolate between. No clause forbids
//! that, and suppressing it is actively harmful: a bilevel CCITT scan
//! point-sampled on the way down collapses to pure black and white and its text
//! stops being readable.
//!
//! An earlier version of this fix suppressed smoothing at every scale and broke
//! `tests/test_scanned_page_multiply_overlay.rs` — a fixture from
//! mozilla/pdf.js#19978, where pdf.js had the identical regression. That test
//! was right and this one had over-read the clause by starting at the sentence
//! the issue analysis quoted. `test_downscale_still_smooths_without_interpolate`
//! now pins the boundary from this side, so the two files state one rule
//! between them.
//!
//! Every fixture below that asserts hard edges is therefore an **upscale**: a
//! 2×2 image over a 200×200 page.
//!
//! ## The whole-page mean is not admissible here
//!
//! Smoothing conserves it: blurring a black/white checker leaves the mean at
//! 127.5. Every assertion below samples the **quadrant centres**, where a hard
//! edge and a gradient differ by construction.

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

/// A page whose whole 200×200 media box is covered by one 2×2 greyscale image:
/// black, white / white, black. `extra` goes into the image dictionary.
///
/// The checker matters: a uniform image is unaffected by any filter, so it would
/// pass every assertion here on the unfixed build.
fn checker_page(extra: &str, trailing_objects: &str) -> Vec<u8> {
    let content = "q 200 0 0 200 0 0 cm /Im0 Do Q\n";
    // Row 0 is the TOP row of image space (§8.9.5.2), which lands at the top of
    // the page under the unit-square mapping.
    let pixels = [0u8, 255, 255, 0];
    let mut objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
           /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        {
            let mut o = format!(
                "<< /Type /XObject /Subtype /Image /Width 2 /Height 2 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 {extra} /Length 4 >>\nstream\n"
            )
            .into_bytes();
            o.extend_from_slice(&pixels);
            o.extend_from_slice(b"\nendstream");
            o
        },
    ];
    if !trailing_objects.is_empty() {
        objs.push(trailing_objects.as_bytes().to_vec());
    }
    build(&objs)
}

struct Rendered {
    data: Vec<u8>,
    width: u32,
    height: u32,
}

fn render(pdf: Vec<u8>) -> Rendered {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    let img = PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render");
    Rendered {
        data: img.data,
        width: img.width,
        height: img.height,
    }
}

impl Rendered {
    /// The red channel at a fractional position on the page.
    fn at(&self, fx: f64, fy: f64) -> u8 {
        let x = ((self.width as f64 * fx) as usize).min(self.width as usize - 1);
        let y = ((self.height as f64 * fy) as usize).min(self.height as usize - 1);
        self.data[(y * self.width as usize + x) * 4]
    }

    /// The four quadrant centres, reading order.
    fn quadrants(&self) -> [u8; 4] {
        [
            self.at(0.25, 0.25),
            self.at(0.75, 0.25),
            self.at(0.25, 0.75),
            self.at(0.75, 0.75),
        ]
    }

    /// How far the midpoint of the top edge is from either extreme. A hard edge
    /// puts it at 0 or 255; a smoothed one lands in between.
    fn top_edge_midpoint(&self) -> u8 {
        self.at(0.5, 0.25)
    }
}

#[test]
fn test_image_without_interpolate_has_hard_quadrant_edges() {
    let r = render(checker_page("", ""));
    assert_eq!(
        r.quadrants(),
        [0, 255, 255, 0],
        "Table 89 gives /Interpolate the default value false and §8.9.5.3 says \
         interpolation shall be disabled by default; the renderer never read \
         the key and smoothed every image"
    );
}

#[test]
fn test_interpolate_true_still_smooths() {
    // The control. A build that simply hard-coded nearest-neighbour would pass
    // every other test in this file — this is the one that fails it.
    let r = render(checker_page("/Interpolate true", ""));
    let mid = r.top_edge_midpoint();
    assert!(
        mid > 20 && mid < 235,
        "with /Interpolate true the boundary must be a gradient, not a step; \
         the midpoint of the top edge read {mid}"
    );
}

#[test]
fn test_indirect_interpolate_is_resolved() {
    // §7.3.10 lets any value be an indirect reference. A resolver that only
    // accepts a direct boolean reads `/Interpolate 6 0 R` as absent — which
    // happens to give the *correct* answer for false, so the only way to test
    // resolution is through a `true` that must be honoured. An earlier report in this same
    // release was this mistake on /Group.
    let r = render(checker_page("/Interpolate 6 0 R", "true"));
    let mid = r.top_edge_midpoint();
    assert!(
        mid > 20 && mid < 235,
        "/Interpolate 6 0 R resolves to true and must smooth exactly as the \
         direct boolean does; the midpoint read {mid}"
    );
}

#[test]
fn test_downscale_still_smooths_without_interpolate() {
    // The boundary, from this side. §8.9.5.3 (`pdf.md:14716`) scopes
    // /Interpolate to "when the resolution of a source image is significantly
    // lower than that of the output device" — an upscale. A downscale averages
    // samples rather than interpolating between them, and must keep doing so
    // whatever /Interpolate says: `test_scanned_page_multiply_overlay.rs`
    // measures what happens to a bilevel scan when it does not.
    //
    // **The scale arithmetic matters and a first version got it wrong.**
    // `RenderOptions::default()` is 150 dpi, so a user unit is 150/72 ≈ 2.08
    // device pixels and a 32-unit box is ~67 px wide. A 64-wide image over it
    // is a 1.04x *upscale*, not a downscale — that fixture took the Nearest
    // branch and the test failed for the opposite of the reason it was written
    // for.
    //
    // 512 source pixels into ~67 device pixels is 0.13x, comfortably inside
    // both the downscale branch and the SIMD `resize_rgba` fast path
    // (`sx < 0.9`).
    const SRC: usize = 512;
    let content = "q 32 0 0 32 0 0 cm /Im0 Do Q\n";
    let mut pixels = Vec::with_capacity(SRC * SRC);
    for _y in 0..SRC {
        for x in 0..SRC {
            // Two halves, not a fine checker: a fine checker aliases under any
            // sampler, so only a coarse edge separates the two filters.
            pixels.push(if x < SRC / 2 { 0u8 } else { 255 });
        }
    }
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 32 32] \
           /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        {
            let mut o = format!(
                "<< /Type /XObject /Subtype /Image /Width {SRC} /Height {SRC} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>\nstream\n",
                pixels.len()
            )
            .into_bytes();
            o.extend_from_slice(&pixels);
            o.extend_from_slice(b"\nendstream");
            o
        },
    ]);
    let r = render(pdf);
    // The edge between the two halves must carry at least one intermediate
    // value: that is the averaging a legible downscale depends on.
    let y = r.height as usize / 2;
    let intermediates = (0..r.width as usize)
        .filter(|x| {
            let v = r.data[(y * r.width as usize + x) * 4];
            v > 8 && v < 247
        })
        .count();
    assert!(
        intermediates > 0,
        "a downscale produced no intermediate samples across the row, so it was \
         point-sampled; §8.9.5.3 does not scope /Interpolate to downsampling, \
         and a bilevel scan treated this way stops being readable"
    );
}

#[test]
fn test_stencil_mask_without_interpolate_is_not_smoothed() {
    // The ImageMask arm, which builds its own stencil and blits it through the
    // same helper. /Decode [0 1]: a 1 bit is masked out, a 0 bit paints.
    let content = "q 0 0 0 rg 200 0 0 200 0 0 cm /Im0 Do Q\n";
    // 2x2, one bit per sample, each row padded to a byte: 0b01 / 0b10.
    let pixels = [0b0100_0000u8, 0b1000_0000];
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
           /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        {
            let mut o = b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 \
                          /ImageMask true /Decode [0 1] /Length 2 >>\nstream\n"
                .to_vec();
            o.extend_from_slice(&pixels);
            o.extend_from_slice(b"\nendstream");
            o
        },
    ]);
    let r = render(pdf);
    for (name, v) in [
        ("top-left", r.at(0.25, 0.25)),
        ("top-right", r.at(0.75, 0.25)),
        ("bottom-left", r.at(0.25, 0.75)),
        ("bottom-right", r.at(0.75, 0.75)),
    ] {
        assert!(
            !(8..=247).contains(&v),
            "{name} quadrant read {v}: a stencil mask with no /Interpolate must \
             be hard-edged, so every quadrant centre is fully painted or fully \
             clear"
        );
    }
}
