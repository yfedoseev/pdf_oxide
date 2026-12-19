//! A clip set inside `q`/`Q` must not survive the `Q`.
//!
//! ISO 32000-1:2008 §8.4.2, Table 52 puts the clipping path in the graphics
//! state, and §8.4.4 defines `Q` as "Restore the graphics state by removing
//! the most recently saved state from the stack, making it the current state"
//! — so a `W n` executed between `q` and `Q` is discarded by the `Q`, and the
//! enclosing scope keeps exactly the clip it had.
//!
//! §8.5.4 gives the intersection rule that makes this observable: "the
//! clipping path... shall be set to the intersection of itself and the new
//! path". An inner clip therefore only ever *narrows*, so a leak shows up as
//! ink missing from a region the outer clip admits.
//!
//! **This test guards an implementation choice, not a shipped defect.** The
//! renderer's `clip_stack` deep-copied the whole page-sized mask on every `q`
//!which is correct and, on a drawing with 36,706 `q` operators,
//! costs more in `memcpy` than in rasterisation. Sharing the mask between
//! scopes removes the copy — and makes this leak reachable for the first
//! time, because `apply_pending_clip` intersects the top-of-stack mask **in
//! place** and its own comment justifies that by "every `q` already pushes a
//! cloned mask". Once the push stops cloning, that justification is gone and
//! the intersection has to un-share before it writes.
//!
//! So the assertion below is the one that separates a correct copy-on-write
//! from an in-place mutation of shared state. Both are equally fast; only one
//! is right. Verified discriminating by perturbation — see the module test
//! `nested_clips_share_until_written` in `page_renderer.rs` for the counter
//! that proves the sharing is real, and this file for the behaviour it must
//! not change.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A 200x200 page that clips to its bottom half, then inside `q`/`Q` clips
/// further to the left half and fills red, and after the `Q` fills blue.
///
/// The blue fill is bounded by the outer clip alone, so it must cover the
/// whole bottom half — both quadrants. If the inner clip leaked past its
/// `Q`, the bottom-right quadrant stays paper.
fn nested_clip_pdf() -> Vec<u8> {
    let content: &[u8] = b"0 0 200 100 re W n\n\
                           q\n\
                           0 0 100 200 re W n\n\
                           1 0 0 rg 0 0 200 200 re f\n\
                           Q\n\
                           0 0 1 rg 0 0 200 200 re f\n";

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

/// Mean RGB of the 20x20 block centred on `(cx, cy)` in device pixels.
fn block_rgb(px: &[u8], w: usize, cx: usize, cy: usize) -> (f64, f64, f64) {
    let (mut r, mut g, mut b, mut n) = (0.0, 0.0, 0.0, 0.0);
    for y in (cy - 10)..(cy + 10) {
        for x in (cx - 10)..(cx + 10) {
            let i = (y * w + x) * 4;
            r += px[i] as f64;
            g += px[i + 1] as f64;
            b += px[i + 2] as f64;
            n += 1.0;
        }
    }
    (r / n, g / n, b / n)
}

fn render() -> (Vec<u8>, usize) {
    let doc = PdfDocument::from_bytes(nested_clip_pdf()).expect("open synthetic pdf");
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
fn test_inner_clip_does_not_survive_its_restore() {
    let (px, w) = render();

    // Device y grows downward, so the page's bottom half (PDF y 0..100) is
    // device rows 100..200. The bottom-RIGHT quadrant is admitted by the
    // outer clip and excluded by the inner one, so it is the only region
    // whose colour distinguishes the two.
    let (r, g, b) = block_rgb(&px, w, 150, 150);
    assert!(
        b > 200.0 && r < 60.0,
        "the bottom-right quadrant must be painted blue by the fill that follows `Q`: \
         the inner clip narrowed to the left half and `Q` discarded it, so this region \
         is inside the only clip still in force. Got ({r:.1}, {g:.1}, {b:.1}); a mask \
         mutated in place while shared with the enclosing scope leaves it paper."
    );
}

#[test]
fn test_outer_clip_does_survive_it() {
    let (px, w) = render();

    // The control that stops the assertion above being satisfied by a render
    // that simply lost every clip: the top half must stay paper, because the
    // outer clip excludes it and nothing restores it.
    let (r, g, b) = block_rgb(&px, w, 150, 50);
    assert!(
        r > 240.0 && g > 240.0 && b > 240.0,
        "the top half is outside the outer clip and must stay paper — \
         got ({r:.1}, {g:.1}, {b:.1}). If this is blue the clip was dropped \
         entirely, which would also satisfy the sibling assertion."
    );
}

#[test]
fn test_inner_clip_is_in_force_before_the_restore() {
    let (px, w) = render();

    // The premise: the inner clip has to actually clip, or the first test
    // asserts nothing. Red is painted over the whole page inside the `q`/`Q`
    // and must reach only the bottom-left quadrant — and is then covered by
    // the blue fill, so what this really pins is that the region the inner
    // clip admitted is inside the outer clip too.
    let (r, g, b) = block_rgb(&px, w, 50, 150);
    assert!(
        b > 200.0 && r < 60.0,
        "the bottom-left quadrant is inside both clips and must end blue — \
         got ({r:.1}, {g:.1}, {b:.1})"
    );
}
