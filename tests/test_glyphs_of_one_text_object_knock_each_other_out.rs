//! The glyphs of one text object knock each other out under the initial
//! text knockout parameter.
//!
//! ISO 32000-1:2008 §9.3.8: `Tk` "may be set only through the TK entry" of
//! an ExtGState and "its initial value shall be true"; then "all glyphs in the
//! text object shall be treated together as a single elementary object; when
//! glyphs overlap, later glyphs shall overwrite (knock out) earlier ones" —
//! a non-isolated knockout group (§11.4.6). Each glyph composited with the one
//! before it, so a half-transparent glyph drawn over another of the same text
//! object darkened where they overlap, as if `TK` were false.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100 × 200 page showing one 200 pt `I` twice at the same place in red
/// under `gs` (an ExtGState body), with `between` between the two shows.
fn page(gs: &str, between: &str) -> Vec<u8> {
    let content = format!(
        "/G gs 1 0 0 rg BT /F1 200 Tf 1 0 0 1 20 20 Tm (I) Tj {between} \
         1 0 0 1 20 20 Tm (I) Tj ET"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /ExtGState << /G 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Type /ExtGState {gs} >>"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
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

/// The green channel inside the glyph's stem: 255 is no red, 128 one
/// half-alpha red layer, 64 two.
fn stem_green(gs: &str, between: &str) -> u8 {
    let doc = PdfDocument::from_bytes(page(gs, between)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    // The I's stem runs about 19 to 37 units right of its origin at 200 pt.
    let (x, y) = (47usize, 100usize);
    img.data[(y * img.width as usize + x) * 4 + 1]
}

#[test]
fn test_overlapping_glyphs_of_one_text_object_show_one_layer() {
    let g = stem_green("/ca 0.5", "");
    assert!((120..=136).contains(&g), "{g}");
}

#[test]
fn test_tk_false_lets_overlapping_glyphs_accumulate() {
    let g = stem_green("/ca 0.5 /TK false", "");
    assert!((56..=72).contains(&g), "{g}");
}

#[test]
fn test_glyphs_of_two_text_objects_accumulate() {
    let g = stem_green("/ca 0.5", "ET BT /F1 200 Tf");
    assert!((56..=72).contains(&g), "{g}");
}

#[test]
fn test_opaque_overlapping_glyphs_are_unchanged() {
    assert_eq!(stem_green("/ca 1", ""), 0);
}

/// Table 58 `/AIS true`: the alpha constant is shape, so a half-alpha glyph
/// knocks out half of the one beneath it, and the overlap keeps a share of
/// both layers rather than showing one.
#[test]
fn test_alpha_as_shape_knocks_out_in_proportion_to_the_alpha() {
    let shape = stem_green("/ca 0.5 /AIS true", "");
    let opacity = stem_green("/ca 0.5 /AIS false", "");
    assert!((120..=136).contains(&opacity), "{opacity}");
    assert!((56..=72).contains(&shape), "{shape}");
}
