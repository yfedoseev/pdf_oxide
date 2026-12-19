//! A stroke under one device pixel wide is drawn as a single full pixel under
//! `/SA true` (ISO 32000-1:2008 §10.6.5: the thickness is the requested width
//! rounded to whole pixels, one at least). Without it a sub-pixel stroke is
//! a full pixel too under `RenderOptions::thin_lines_at_least_one_pixel` (the
//! default, §10.6.4), matching the adjusted line; with that option unset it
//! is drawn at its width, lighter. (What `/SA true` adds for wider strokes, a whole number of
//! pixels and a place on the pixel grid, is in
//! `test_stroke_adjustment_gives_strokes_a_uniform_thickness.rs`.)
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 20 x 20 page with a 0.2 pt horizontal line along the middle of a pixel
/// row, drawn under a state with `entries`.
fn page(entries: &str) -> Vec<u8> {
    let content = "/G gs 0.2 w 0 0 0 RG 2 10.5 m 18 10.5 l S";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
             /Resources << /ExtGState << /G << {entries} >> >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

/// Grey level at the middle of the line, at 72 dpi, with the one-pixel floor
/// for thin strokes set or not.
fn line_grey(entries: &str, floor: bool) -> u8 {
    let doc = PdfDocument::from_bytes(page(entries)).unwrap();
    let mut opts = RenderOptions::with_dpi(72).as_raw();
    opts.thin_lines_at_least_one_pixel = floor;
    let img = render_page(&doc, 0, &opts).unwrap();
    let (w, row, x) = (img.width as usize, 9usize, 10usize);
    img.data[(row * w + x) * 4]
}

#[test]
fn test_a_thin_line_is_one_full_pixel_under_stroke_adjustment() {
    let adjusted = line_grey("/SA true /SM 0.1", false);
    let plain = line_grey("/LW 0.2", false);
    assert!(adjusted < 80, "a single-pixel line is dark: {adjusted}");
    assert!(
        plain > adjusted + 60,
        "without stroke adjustment a fifth of a pixel is drawn at its width, lighter: \
         {plain} vs {adjusted}"
    );
    assert_eq!(
        line_grey("/LW 0.2", true),
        adjusted,
        "with the one-pixel floor the plain line is the adjusted one"
    );
}
