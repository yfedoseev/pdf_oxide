//! A ZapfDingbats font that is not embedded draws its marks — the check mark
//! (`4`), the ballot x (`8`) — through its stand-in. The URW stand-in keys its
//! glyphs by the font's built-in codes (ISO 32000-1:2008 §9.6.2.2, Annex
//! D.6), not by the characters the codes stand for: looked up by character,
//! the check mark and the x found no glyph and drew nothing.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 260 160] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 48 Tf 20 80 Td (4) Tj ET\nBT /F1 48 Tf 100 80 Td (8) Tj ET\n",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /ZapfDingbats >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_non_embedded_dingbats_font_draws_its_marks() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    let img = image::load_from_memory(&png).expect("png").to_luma8();
    let s = img.width() as f32 / 260.0;
    let ink = |x0: f32, x1: f32| {
        let mut n = 0;
        for x in (x0 * s) as u32..(x1 * s) as u32 {
            for y in (40.0 * s) as u32..(140.0 * s) as u32 {
                if img.get_pixel(x, y).0[0] < 128 {
                    n += 1;
                }
            }
        }
        n
    };
    assert!(ink(15.0, 85.0) > 100, "the check mark is drawn");
    assert!(ink(95.0, 165.0) > 100, "the ballot x is drawn");
}
