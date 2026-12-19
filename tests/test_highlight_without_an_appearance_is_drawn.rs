//! A Highlight annotation with no `/AP` is drawn from its `/QuadPoints` and
//! `/C`, and it does not hide the text it marks.
//!
//! ISO 32000-1:2008 §12.5.6.10 defines a text markup annotation's appearance
//! from `/QuadPoints` — "an array of 8 x n numbers specifying the coordinates
//! of n quadrilaterals ... the text shall be highlighted" — with `/C` (Table
//! 164) giving the colour. `/AP` is optional (Table 164), so a file may supply
//! the geometry and leave the appearance to the reader, and both MuPDF and
//! pdfium draw one when it does.
//!
//! Observed on a file whose single annotation is `/Subtype /Highlight`,
//! `/C [1 1 0]`, `/QuadPoints [...]`, and **no `/AP`**. MuPDF draws a yellow
//! fill over the quadrilaterals; we left it white.
//!
//! Highlighting has to multiply rather than cover: the marked text must stay
//! readable through it, which is the whole point of the annotation type.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// 200x200 page: a black bar of text-like ink at y 100..120, and a yellow
/// Highlight over y 90..130 with no appearance stream.
fn highlight_pdf() -> Vec<u8> {
    let content = b"0 g 40 100 120 20 re f";
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << >> /Annots [5 0 R] >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    // QuadPoints order is upper-left, upper-right, lower-left, lower-right.
    objs.push(
        b"<< /Type /Annot /Subtype /Highlight /Rect [30 90 170 130] \
          /QuadPoints [30 130 170 130 30 90 170 90] /C [1 1 0] /CA 1 /F 4 >>"
            .to_vec(),
    );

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
    for o in &offs {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn render() -> image::RgbImage {
    let doc = PdfDocument::from_bytes(highlight_pdf()).expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8()
}

#[test]
fn test_highlight_is_painted_in_its_colour() {
    // Page y 90..130 is device rows 70..110; the black bar is page y 100..120,
    // i.e. device rows 80..100. Row 74 is inside the quad and clear of the ink.
    let px = render();
    let p = px.get_pixel(100, 74);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        r > 180 && g > 180 && b < 120,
        "a Highlight with /QuadPoints and /C but no /AP must still be drawn in \
         its colour; got ({r},{g},{b}) where yellow is expected"
    );
}

#[test]
fn test_highlighted_ink_stays_dark() {
    // Guards the other direction: a highlight multiplies, it does not cover.
    // The black bar under it must still read as ink.
    let px = render();
    let p = px.get_pixel(100, 90);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        r < 100 && g < 100 && b < 100,
        "the marked ink must stay visible through the highlight; got ({r},{g},{b})"
    );
}
