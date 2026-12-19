//! A Type 3 glyph's advance is its width mapped through `/FontMatrix`, not
//! divided by 1000.
//!
//! ISO 32000-1:2008 §9.2.4 puts glyph widths in GLYPH space, and §9.6.5 makes
//! `/FontMatrix` the map from glyph space to text space. For Type 1 and
//! TrueType that matrix is fixed at 1/1000, which is why dividing works there;
//! a Type 3 font may declare any matrix. Hard-coding the divide collapses the
//! advance of every Type 3 font that sets its own, and the glyphs pile up on
//! the first one.
//!
//! Observed on a test file whose page is one line in a Type 3 font declaring
//! `/FontMatrix [1 0 0 1 0 0]` with widths of `.6`. Dividing by 1000 turns
//! that into an advance of a hundredth of a point per glyph, and the line
//! collapsed into a few pixels where MuPDF spreads it across the page.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// Painted bounding box (x range) of everything that is not paper-white.
fn painted_x_span() -> (u32, u32, usize) {
    let doc = PdfDocument::from_bytes(type3_identity_matrix_pdf()).expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8();
    let (mut lo, mut hi, mut n) = (u32::MAX, 0u32, 0usize);
    for (x, _y, p) in px.enumerate_pixels() {
        if p[0] < 200 {
            lo = lo.min(x);
            hi = hi.max(x);
            n += 1;
        }
    }
    (lo, hi, n)
}

/// A Type 3 font with `/FontMatrix [1 0 0 1 0 0]`, one glyph description that
/// paints a 0.5x0.5 square in glyph space, and a width of 0.6. Four glyphs are
/// shown at 14 pt, so correct advances put them 8.4 pt apart.
fn type3_identity_matrix_pdf() -> Vec<u8> {
    // `d1` declares wx=0.6 and the glyph bbox, then a filled square.
    let charproc = b".6 0 0 0 .6 .6 d1 0 0 .5 .5 re f";
    let content = b"BT /F1 14 Tf 10 20 Td (aaaa) Tj ET";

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
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 50] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
    );
    let mut o4 = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o4);
    obj(
        &mut pdf,
        &mut offs,
        b"5 0 obj\n<< /Type /Font /Subtype /Type3 /FontMatrix [1 0 0 1 0 0] \
          /FontBBox [0 0 1 1] /FirstChar 97 /LastChar 97 /Widths [.6] \
          /Encoding << /Type /Encoding /Differences [97 /sq] >> \
          /CharProcs << /sq 6 0 R >> /Resources << >> >>\nendobj\n",
    );
    let mut o6 = format!("6 0 obj\n<< /Length {} >>\nstream\n", charproc.len()).into_bytes();
    o6.extend_from_slice(charproc);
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

#[test]
fn test_four_glyphs_do_not_pile_up_on_the_first() {
    // Advance is 0.6 glyph units through an identity FontMatrix at 14 pt =
    // 8.4 pt. Four glyphs therefore start at 10, 18.4, 26.8 and 35.2, and each
    // paints a 7 pt square, so the ink spans roughly x 10..42. With the advance
    // divided by 1000 they all sit at x 10 and span one square, about 7 px.
    let (lo, hi, n) = painted_x_span();
    assert!(n > 20, "the glyphs must paint at all; got {n} inked pixels");
    let span = hi - lo;
    assert!(
        span > 25,
        "four Type 3 glyphs at a 0.6 advance under an identity FontMatrix must \
         span about 32 px, got {span} (x {lo}..{hi}) — a span near one glyph's \
         width means the advance was divided by 1000 instead of mapped through \
         the font matrix"
    );
}

#[test]
fn test_glyphs_start_where_the_text_is_positioned() {
    // Guards against "fix" by simply inflating the advance: the run must still
    // begin at the Td position, x = 10.
    let (lo, _hi, _n) = painted_x_span();
    assert!(
        (9..=12).contains(&lo),
        "the first glyph must paint at the text position x=10, got x={lo}"
    );
}
