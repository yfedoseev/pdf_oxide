//! A Type 3 glyph declared with `d1` is painted in the text's colours; the
//! colour operators inside it are ignored.
//!
//! ISO 32000-1:2008 §9.6.5, Table 113: after `d1` the glyph description
//! "shall not" set colours or other colour-related parameters; the glyph is a
//! shape painted with the graphics state's colours. The renderer held the
//! fill colour but let a stroke colour set inside the glyph through, so a
//! stroked `d1` glyph came out in its own colour.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page showing glyph `a` of a Type 3 font whose procedure is `proc`, with
/// fill and stroke colour blue.
fn page(proc: &str) -> Vec<u8> {
    let content = "0 0 1 rg 0 0 1 RG BT /T3 1 Tf 0 0 Td (a) Tj ET";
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

#[test]
fn test_d1_glyph_stroke_colour_is_the_texts() {
    // The glyph sets red with RG and strokes a diagonal through the centre.
    let p = centre(page("100 0 0 0 100 100 d1 1 0 0 RG 10 w 0 0 m 100 100 l S"));
    assert!(blue(p), "the d1 glyph's own stroke colour was used: {p:?}");
}

#[test]
fn test_d1_glyph_stroke_colour_set_through_a_colour_space_is_ignored() {
    let p = centre(page("100 0 0 0 100 100 d1 /DeviceRGB CS 1 0 0 SC 10 w 0 0 m 100 100 l S"));
    assert!(blue(p), "the d1 glyph's own stroke colour was used: {p:?}");
}

#[test]
fn test_d1_glyph_fill_colour_is_the_texts() {
    // The control: the fill colour was already held.
    let p = centre(page("100 0 0 0 100 100 d1 1 0 0 rg 0 0 100 100 re f"));
    assert!(blue(p), "{p:?}");
}

#[test]
fn test_d0_glyph_keeps_its_own_stroke_colour() {
    // A coloured (d0) glyph sets its own colours.
    let p = centre(page("100 0 d0 1 0 0 RG 10 w 0 0 m 100 100 l S"));
    assert!(p.0 > 200 && p.2 < 60, "a d0 glyph paints in its own colour: {p:?}");
}
