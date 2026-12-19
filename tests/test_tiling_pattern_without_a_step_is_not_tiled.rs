//! A tiling pattern without a usable `/XStep` or `/YStep` is not tiled.
//!
//! ISO 32000-1:2008 Table 75: `/XStep` and `/YStep` are required, non-zero
//! numbers. A missing step was replaced by the cell's width, so the cell
//! repeated at a pitch the file never gave; poppler rejects the pattern
//! ("Invalid or missing XStep") and fills the shape solid, as the renderer
//! does for any pattern it cannot use.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200x20 page filled with a coloured tiling pattern whose cell is black in
/// `[0 0 10 20]` of a `[0 0 100 20]` box, with `xstep` (empty to omit it).
fn page(xstep: &str) -> Vec<u8> {
    let cell = "0 0 10 20 re f";
    let content = "/Pattern cs /P0 scn 0 0 200 20 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 20] /Contents 4 0 R \
         /Resources << /Pattern << /P0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 100 20] \
             {xstep} /YStep 20 /Resources << >> /Length {} >>\nstream\n{cell}\nendstream",
            cell.len()
        ),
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

/// Grey levels at x 5, 50, 105, 150 on the middle row.
fn row(xstep: &str) -> [u8; 4] {
    let doc = PdfDocument::from_bytes(page(xstep)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    [5, 50, 105, 150].map(|x| img.data[(10 * w + x) * 4])
}

#[test]
fn test_a_valid_step_tiles_the_cell() {
    let r = row("/XStep 100");
    assert!(r[0] < 50 && r[1] > 200 && r[2] < 50 && r[3] > 200, "{r:?}");
}

#[test]
fn test_a_missing_step_is_not_tiled_at_the_cell_width() {
    let r = row("");
    assert!(r[0].abs_diff(r[1]) < 10 && r[1].abs_diff(r[3]) < 10, "one solid colour: {r:?}");
}

#[test]
fn test_a_zero_step_is_not_tiled() {
    let r = row("/XStep 0");
    assert!(r[0].abs_diff(r[1]) < 10 && r[1].abs_diff(r[3]) < 10, "one solid colour: {r:?}");
}
