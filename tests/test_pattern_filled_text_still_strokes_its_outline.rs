//! Text render mode 2 strokes the glyph outline even when the FILL is a
//! pattern.
//!
//! ISO 32000-1:2008 Table 106 gives mode 2 as "Fill, then stroke text". The two
//! sides are independent: the fill colour may come from a pattern (§8.7.3)
//! while the stroke is an ordinary colour, and nothing in Table 106 makes the
//! stroke conditional on how the fill was resolved.
//!
//! Observed on a test file whose content is a large `X` under `2 Tr` with a
//! tiling-pattern fill and a blue stroke colour. Our render had only red ink
//! from the pattern, no blue anywhere, while both MuPDF and pdfium carry blue
//! through the whole page.
//! With a SOLID fill the stroke is painted correctly, so the pattern fill is
//! what suppresses it.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// 130x130 page. A tiling pattern whose cell is a solid red square, used as the
/// fill for a large `X` under `2 Tr`, with a blue stroke.
fn pattern_filled_stroked_text_pdf() -> Vec<u8> {
    let page = b"/Pattern cs /P1 scn 2 w 0 0 1 RG BT 2 Tr /F1 150 Tf (X) Tj ET";
    let cell = b"1 0 0 rg 0 0 10 10 re f";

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
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 130 130] \
          /Resources << /Font << /F1 5 0 R >> /Pattern << /P1 6 0 R >> >> \
          /Contents 4 0 R >>\nendobj\n",
    );
    let mut o4 = format!("4 0 obj\n<< /Length {} >>\nstream\n", page.len()).into_bytes();
    o4.extend_from_slice(page);
    o4.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o4);
    obj(
        &mut pdf,
        &mut offs,
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    );
    let mut o6 = format!(
        "6 0 obj\n<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 \
         /Matrix [1 0 0 1 0 0] /XStep 10 /YStep 10 /BBox [0 0 10 10] \
         /Resources << >> /Length {} >>\nstream\n",
        cell.len()
    )
    .into_bytes();
    o6.extend_from_slice(cell);
    o6.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o6);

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

fn render_rgb() -> image::RgbImage {
    let doc = PdfDocument::from_bytes(pattern_filled_stroked_text_pdf()).expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    image::load_from_memory(&img.data)
        .expect("decode render")
        .to_rgb8()
}

#[test]
fn test_blue_stroke_is_painted() {
    // Any pixel where blue clearly dominates is the stroke: the pattern paints
    // pure red, and paper is white, so neither can produce one.
    let px = render_rgb();
    let blue = px
        .pixels()
        .filter(|p| p[2] as i32 > p[0] as i32 + 40 && p[2] as i32 > p[1] as i32 + 40)
        .count();
    assert!(
        blue > 20,
        "mode 2 must stroke the glyph outline even when the fill is a pattern; \
         found {blue} blue pixels"
    );
}

#[test]
fn test_pattern_fill_is_still_painted() {
    // Guards the other direction: the fix must not trade the fill for the
    // stroke. The pattern's red must still be there.
    let px = render_rgb();
    let red = px
        .pixels()
        .filter(|p| p[0] as i32 > p[1] as i32 + 40 && p[0] as i32 > p[2] as i32 + 40)
        .count();
    assert!(red > 20, "the pattern fill must still paint; found {red} red pixels");
}
