//! Type 3 text paints in the clip-only rendering mode.
//!
//! §9.3.6: "Only a value of 3 for text rendering mode shall have any effect on
//! text displayed in a Type 3 font." The renderer suppressed Type 3 glyphs in
//! mode 7 (clip) as well as mode 3 (invisible), so such text vanished.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, write_xref};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(mode: u8) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    let content = format!("BT /F1 60 Tf {mode} Tr 20 20 Td (A) Tj ET");
    off[4] = buf.len();
    buf.extend_from_slice(
        format!(
            "4 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n",
            content.len()
        )
        .as_bytes(),
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
         /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 65 /LastChar 65 /Widths [1000] \
         /Encoding << /Type /Encoding /Differences [65 /A] >> /CharProcs << /A 6 0 R >> >>",
    );
    let glyph = b"1000 0 0 0 1000 1000 d1 0 0 1000 1000 re f";
    off[6] = buf.len();
    buf.extend_from_slice(format!("6 0 obj\n<< /Length {} >>\nstream\n", glyph.len()).as_bytes());
    buf.extend_from_slice(glyph);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

fn centre_value(mode: u8) -> u8 {
    let doc = PdfDocument::from_bytes(page(mode)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    // The glyph box spans (20,20)-(80,80) in PDF space; sample its centre.
    let (x, y) = (50u32, img.height - 50);
    img.data[((y * img.width + x) * 4) as usize]
}

#[test]
fn test_clip_mode_type3_text_paints() {
    assert!(centre_value(0) < 64, "control: mode 0 paints the glyph");
    assert!(centre_value(7) < 64, "mode 7 left the Type 3 glyph unpainted");
    assert!(centre_value(3) > 192, "control: mode 3 is invisible");
}
