//! Horizontal scaling compresses each glyph, not only the spacing.
//!
//! ISO 32000-1:2008 §9.3.4: `Tz` "adjusts the width of glyphs by stretching
//! or compressing them in the horizontal direction". The renderer moved
//! each glyph by the scaled advance but drew TrueType, CID and substituted
//! glyph outlines at full width, so one glyph under `50 Tz` was as wide as
//! under `100 Tz`.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page showing one `M` at 60 pt and `tz` % horizontal scaling in a
/// TrueType font with no embedded program (a substitute is drawn).
fn page(tz: u32) -> Vec<u8> {
    let content = format!("BT 0 g /F1 60 Tf {tz} Tz 20 20 Td (M) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /TrueType /BaseFont /Arial-BoldMT /Encoding /WinAnsiEncoding \
         /FirstChar 77 /LastChar 77 /Widths [833] >>"
            .to_string(),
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

/// The width of the inked columns.
fn ink_width(tz: u32) -> usize {
    let doc = PdfDocument::from_bytes(page(tz)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let cols: Vec<usize> = (0..w)
        .filter(|&x| (0..h).any(|y| img.data[(y * w + x) * 4] < 128))
        .collect();
    cols.last().unwrap() - cols.first().unwrap() + 1
}

#[test]
fn test_half_horizontal_scaling_halves_the_glyph() {
    let (full, half) = (ink_width(100), ink_width(50));
    assert!(full > 30, "the glyph paints: {full}");
    let ratio = half as f32 / full as f32;
    assert!((0.4..0.6).contains(&ratio), "100 Tz {full} px, 50 Tz {half} px");
}
