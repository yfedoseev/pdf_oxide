//! A Standard-14 font without `/Widths` takes each glyph's metric from the
//! glyph `/Differences` selects, not from the character code.
//!
//! ISO 32000-1:2008 §9.6.2.2 has the reader supply the metrics when a
//! Standard-14 dictionary omits `/Widths`, and §9.6.6.1 makes `/Differences`
//! replace the glyph a code selects. The metric belongs to the glyph, so the
//! two clauses compose: code 65 mapped to `/space` advances by Helvetica's
//! space (278), not by its `A` (667).
//!
//! Looking the width up by code instead makes the error cumulative — every
//! remapped glyph on a line shifts everything after it. On a multi-column
//! page whose Standard-14 fonts carry a long `/Differences` and no `/Widths`
//! at all, our ink ran well past the right margin where MuPDF stops at it,
//! because the text had been stretched off its measure.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// 200x160 page. Helvetica, no `/Widths`, `/Differences [65 /space]`, showing
/// `AB` at 100 pt: code 65 is a space, code 66 is an ordinary `B`.
fn remapped_std14_pdf() -> Vec<u8> {
    let content = b"BT /F1 100 Tf 10 40 Td (AB) Tj ET";
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 160] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding 6 0 R >>".to_vec());
    objs.push(b"<< /Type /Encoding /Differences [65 /space] >>".to_vec());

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

/// Leftmost inked column.
fn first_ink_x() -> u32 {
    let doc = PdfDocument::from_bytes(remapped_std14_pdf()).expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8();
    px.enumerate_pixels()
        .filter(|(_, _, p)| p[0] < 128)
        .map(|(x, _, _)| x)
        .min()
        .expect("the B must paint")
}

#[test]
fn test_remapped_code_advances_by_its_own_glyph() {
    // Helvetica space is 278/1000 em, so at 100 pt the `B` starts at
    // 10 + 27.8 = 37.8. Taking the width from code 65 instead gives Helvetica's
    // `A` at 667/1000 and puts it at 10 + 66.7 = 76.7 — nearly 40 pt out.
    let x = first_ink_x();
    assert!(
        (34..=46).contains(&x),
        "code 65 is mapped to /space, so the following glyph must start near \
         x=38 (10 + 278/1000 * 100); it started at x={x}. A value near 77 means \
         the width was taken from the character code instead of the glyph \
         /Differences selects"
    );
}
