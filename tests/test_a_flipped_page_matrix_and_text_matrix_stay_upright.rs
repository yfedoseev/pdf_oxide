//! A page flipped by `cm` and a text matrix flipped the same way stay upright.
//!
//! §9.4.4 (`docs/spec/pdf.md`:17396) makes the rendering matrix the product of
//! the font-size scale, the text matrix and the CTM. Two negative vertical
//! scales cancel: `1 0 0 -1 0 792 cm` then `0.05 0 0 -0.05 … Tm` with a
//! large `Tf` is the same orientation as an unflipped `Tm`. A reader that
//! applies only one of the two flips paints the glyph upside down.
//!
//! `T` is top-heavy, so the top quarter of its ink holds the crossbar and the
//! bottom quarter holds only the stem.

#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn ink_quarters(content: &str) -> (u32, u32) {
    let doc = PdfDocument::from_bytes(common::one_page(content)).expect("parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_luma8();
    let (w, h) = (px.width(), px.height());
    let mut ys = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if px.get_pixel(x, y).0[0] < 128 {
                ys.push(y);
            }
        }
    }
    assert!(!ys.is_empty(), "the page painted nothing");
    let top_y = *ys.iter().min().unwrap();
    let bot_y = *ys.iter().max().unwrap();
    let span = (bot_y - top_y).max(1);
    let q = (span / 4).max(1);
    let mut top = 0u32;
    let mut bottom = 0u32;
    for y in ys {
        if y <= top_y + q {
            top += 1;
        }
        if y + q >= bot_y {
            bottom += 1;
        }
    }
    (top, bottom)
}

#[test]
fn test_an_unflipped_t_is_top_heavy() {
    let (top, bottom) = ink_quarters("BT /F1 72 Tf 1 0 0 1 72 200 Tm (T) Tj ET\n");
    assert!(
        top > bottom,
        "the crossbar is the top of an upright T; top={top} bottom={bottom}"
    );
}

#[test]
fn test_two_vertical_flips_leave_the_t_upright() {
    // The size lives in `Tf` and the text matrix scales it back down, with
    // the flip in both matrices: 1000 × 0.05 = 50 pt, and (−0.05) × (−1)
    // is upright.
    let (top, bottom) = ink_quarters(
        "1 0 0 -1 0 792 cm\n\
         BT /F1 1000 Tf 0.05 0 0 -0.05 80 120 Tm (T) Tj ET\n",
    );
    assert!(
        top > bottom,
        "cm and Tm both flip y, so they cancel and the crossbar stays on top; \
         top={top} bottom={bottom}"
    );
}
