//! A Type 3 `d1` glyph is a mask painted in the colour of the text-showing
//! operation: the fill colour when the text is filled, the stroke colour
//! when it is stroked.
//!
//! ISO 32000-1:2008 §9.6.5, Table 113: after `d1` the glyph description is
//! a shape, not a coloured drawing; it marks where the text's paint goes.
//! The glyph's own strokes were painted in the text's stroke colour even
//! when the text was filled, so a filled run whose glyphs are outlined came
//! out in the stroke colour where poppler and MuPDF paint the fill colour.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page showing glyph `a` of a Type 3 font whose procedure is `proc`,
/// with fill colour blue, stroke colour red and text render mode
/// `render_mode`.
fn page(proc: &str, render_mode: u8) -> Vec<u8> {
    let content = format!("0 0 1 rg 1 0 0 RG BT {render_mode} Tr /T3 1 Tf 0 0 Td (a) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Font << /T3 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] /FontMatrix [1 0 0 1 0 0] \
         /CharProcs << /a 6 0 R >> /Encoding << /Type /Encoding /Differences [97 /a] >> \
         /FirstChar 97 /LastChar 97 /Widths [100] /Resources << >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{proc}\nendstream", proc.len()),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn centre(pdf: Vec<u8>) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h / 2) * w + w / 2) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

fn blue((r, g, b): (u8, u8, u8)) -> bool {
    b > 200 && r < 60 && g < 60
}

fn red((r, g, b): (u8, u8, u8)) -> bool {
    r > 200 && g < 60 && b < 60
}

const STROKED_GLYPH: &str = "100 0 0 0 100 100 d1 10 w 0 0 m 100 100 l S";
const FILLED_GLYPH: &str = "100 0 0 0 100 100 d1 0 0 100 100 re f";

#[test]
fn test_filled_text_paints_a_stroked_glyph_in_the_fill_colour() {
    let p = centre(page(STROKED_GLYPH, 0));
    assert!(blue(p), "{p:?}");
}

#[test]
fn test_stroked_text_paints_a_filled_glyph_in_the_stroke_colour() {
    let p = centre(page(FILLED_GLYPH, 1));
    assert!(red(p), "{p:?}");
}

#[test]
fn test_filled_text_paints_a_filled_glyph_in_the_fill_colour() {
    let p = centre(page(FILLED_GLYPH, 0));
    assert!(blue(p), "{p:?}");
}
