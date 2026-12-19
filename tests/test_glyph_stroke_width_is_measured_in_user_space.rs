//! A stroked glyph's line width is measured in USER space, so reaching a given
//! glyph size through the font size or through the text matrix must stroke the
//! same.
//!
//! ISO 32000-1:2008 §8.4.3.2: line width "shall be measured in user space
//! units". The glyph outline is in glyph space, and the transform that carries
//! it to the device is `base_transform . CTM . text_matrix . font_scale`. Only
//! the CTM sits between user space and the device — the text matrix and the
//! font scale both sit BELOW user space — so a width converted into glyph space
//! has to divide out the text matrix as well as the font scale. Dividing out
//! only the font scale leaves the text matrix's scale in the stroke.
//!
//! This test needs no external oracle: it draws the same letter at the same
//! visible size twice, once with a large font size and an identity text matrix
//! and once with a unit font size and a scaling text matrix, both under the
//! same `w`. Whatever the correct width is, the two must agree.
//!
//! Observed on a CJK page that sets a unit font size under a scaling text
//! matrix: a thin stroke painted a third of an em wide, and the page carried
//! far more ink than MuPDF and pdfium paint.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

fn ink_pixels(content: &str) -> usize {
    let doc = PdfDocument::from_bytes(build_pdf(content.as_bytes())).expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8()
        .pixels()
        .filter(|p| p[0] < 200 || p[1] < 200 || p[2] < 200)
        .count()
}

/// `1 Tr` is stroke-only (Table 106), so the ink measured is the stroke alone.
const VIA_FONT_SIZE: &str = "0 0 0 RG 2 w BT 1 0 0 1 20 40 Tm /F1 36 Tf 1 Tr (H) Tj ET";
const VIA_TEXT_MATRIX: &str = "0 0 0 RG 2 w BT 36 0 0 36 20 40 Tm /F1 1 Tf 1 Tr (H) Tj ET";

#[test]
fn test_same_glyph_size_strokes_the_same_either_way() {
    let a = ink_pixels(VIA_FONT_SIZE);
    let b = ink_pixels(VIA_TEXT_MATRIX);
    assert!(a > 50, "the font-size form must paint a stroke, got {a} px");
    assert!(b > 50, "the text-matrix form must paint a stroke, got {b} px");
    let (lo, hi) = (a.min(b) as f32, a.max(b) as f32);
    assert!(
        hi / lo < 1.25,
        "the same glyph at the same size must stroke the same width whether the \
         size comes from the font or the text matrix: {a} px vs {b} px \
         (ratio {:.2}) — a large ratio means the text matrix's scale is still \
         inside the stroke width",
        hi / lo
    );
}

#[test]
fn test_wider_w_strokes_more() {
    // Guards the fix from collapsing the width to nothing: `w` must still do
    // something, and more of it must paint more.
    let thin = ink_pixels("0 0 0 RG 1 w BT 36 0 0 36 20 40 Tm /F1 1 Tf 1 Tr (H) Tj ET");
    let thick = ink_pixels("0 0 0 RG 6 w BT 36 0 0 36 20 40 Tm /F1 1 Tf 1 Tr (H) Tj ET");
    assert!(
        thick > thin,
        "a wider line width must paint more ink: 1 w gave {thin} px, 6 w gave {thick} px"
    );
}

fn build_pdf(content: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offs: Vec<usize> = Vec::new();
    let obj = |pdf: &mut Vec<u8>, offs: &mut Vec<usize>, body: &[u8]| {
        offs.push(pdf.len());
        pdf.extend_from_slice(body);
    };
    obj(&mut pdf, &mut offs, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    obj(
        &mut pdf,
        &mut offs,
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
    );
    let mut o4 = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o4);
    obj(
        &mut pdf,
        &mut offs,
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    );
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offs.len() + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f\r\n");
    for off in &offs {
        pdf.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offs.len() + 1
        )
        .as_bytes(),
    );
    pdf
}
