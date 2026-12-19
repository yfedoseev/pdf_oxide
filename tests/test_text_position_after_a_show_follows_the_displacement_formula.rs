//! After a string is shown, the text position has moved by the displacement
//! ISO 32000-1:2008 §9.4.4 defines, on the page and on every separation plate.
//!
//! `tx = ((w0 − Tj/1000) × Tfs + Tc + Tw) × Th`: `w0` is the glyph's width in
//! text space — for a Type 3 font its glyph-space width mapped through its own
//! `/FontMatrix` (§9.6.5) — and `Th`, the horizontal scaling, multiplies all
//! of it, the `TJ` adjustment included. The renderer returned unscaled
//! advances from three glyph paths, left `Th` off every `TJ` adjustment,
//! divided Type 3 widths by 1000, and measured unpainted text on the plates
//! with a formula of its own; the next string in the same text object was
//! drawn short of its place. Render mode 3 — an OCR text layer — advances
//! exactly like painted text.
//!
//! Each case shows a run, then an `X` in black; the `X` must start where the
//! formula puts it. At 72 dpi one pixel is one point.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::rendering::{render_page, render_separation, RenderOptions};
use pdf_oxide::PdfDocument;

/// `run` (with its own render mode and colour) from (10, 20), then `X`.
fn page(run: &str) -> Vec<u8> {
    let content = format!("BT {run} 0 Tr /F1 14 Tf 0 0 0 1 k (X) Tj ET");
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] \
         /Resources << /Font << /F1 5 0 R /F3 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type3 /FontMatrix [1 0 0 1 0 0] \
         /FontBBox [0 0 1 1] /FirstChar 97 /LastChar 97 /Widths [.6] \
         /Encoding << /Type /Encoding /Differences [97 /sq] >> \
         /CharProcs << /sq 7 0 R >> /Resources << >> >>",
    );
    stream(&mut buf, &mut off, 7, b".6 0 0 0 .5 .5 d1 0 0 .5 .5 re f");
    write_xref(&mut buf, &off);
    buf
}

/// Left edge of the black `X` on the composite page and on the Black plate.
/// The run itself is red (no black), so only the `X` is found.
fn x_positions(run: &str) -> (u32, u32) {
    let doc = PdfDocument::from_bytes(page(run)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8();
    let page_x = (0..px.width())
        .find(|&x| {
            (0..px.height()).any(|y| {
                let p = px.get_pixel(x, y);
                p[0] < 100 && p[1] < 100 && p[2] < 100
            })
        })
        .expect("the X is on the page");
    let plate = render_separation(&doc, 0, "Black", 72).expect("plate");
    let plate_x = (0..plate.width)
        .find(|&x| (0..plate.height).any(|y| plate.data[(y * plate.width + x) as usize] > 128))
        .expect("the X is on the Black plate");
    (page_x, plate_x)
}

fn assert_x_at(run: &str, expected: f32) {
    for mode in [0, 3] {
        let (page_x, plate_x) = x_positions(&format!("{mode} Tr 1 0 0 rg {run}"));
        for (surface, x) in [("page", page_x), ("Black plate", plate_x)] {
            assert!(
                (x as f32 - expected).abs() <= 1.0,
                "render mode {mode}, {surface}: X at {x}, §9.4.4 puts it at {expected} ({run})"
            );
        }
    }
}

#[test]
fn test_type3_run_advances_through_its_font_matrix() {
    // Four glyphs of width .6 under an identity FontMatrix at 14 pt: 33.6.
    assert_x_at("/F3 14 Tf 10 20 Td (aaaa) Tj", 43.6);
}

#[test]
fn test_run_advance_is_horizontally_scaled() {
    // Helvetica a = 556: 2 × 0.556 × 14 × 1.5 = 23.35.
    assert_x_at("/F1 14 Tf 150 Tz 10 20 Td (aa) Tj 100 Tz", 33.4);
}

#[test]
fn test_word_spacing_is_horizontally_scaled() {
    // (0.556 + 0.278 + 0.556) × 14 = 19.46, + 10 Tw, all × 1.5 = 44.19.
    assert_x_at("/F1 14 Tf 10 Tw 150 Tz 10 20 Td (a a) Tj 100 Tz 0 Tw", 54.2);
}

#[test]
fn test_tj_adjustment_is_horizontally_scaled() {
    // (0.556 + 1 + 0.556) × 14 × 1.5 = 44.35.
    assert_x_at("/F1 14 Tf 150 Tz 10 20 Td [(a) -1000 (a)] TJ 100 Tz", 54.4);
}
