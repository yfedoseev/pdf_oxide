//! A tiling pattern whose `/Matrix` rotates the cell is tiled, not flooded
//! with the cell's average colour.
//!
//! ISO 32000-1:2008 §8.7.3.1: the pattern cell is replicated at multiples of
//! `/XStep` and `/YStep` in pattern space, whatever the pattern matrix does
//! to that space. A pdfium fixture fills three circles with a coloured
//! pattern rotated 30°; pdfium tiles the rotated suits and we painted the
//! circles a flat translucent grey.
//!
//! The fixture is built in code: a 40 × 40 cell whose left half is a solid
//! red square, under a 45° matrix, filling a 200 × 200 page. Tiled, the page
//! shows solid red stripes with white between them; flooded, it is one
//! uniform pink.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(matrix: &str) -> Vec<u8> {
    let cell = "1 0 0 rg 0 0 20 40 re f\n";
    let content = "/Pattern cs /P1 scn 0 0 200 200 re f\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Pattern << /P1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 40 40] \
             /XStep 40 /YStep 40 /Resources << >> /Matrix {matrix} /Length {} >>\nstream\n{cell}\nendstream",
            cell.len()
        ),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// (solid red pixels, white pixels, total) over the page interior.
fn census(matrix: &str) -> (usize, usize, usize) {
    let doc = PdfDocument::from_bytes(page(matrix)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    let img = image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8();
    let mut red = 0;
    let mut white = 0;
    let mut total = 0;
    for (x, y, p) in img.enumerate_pixels() {
        if !(20..180).contains(&x) || !(20..180).contains(&y) {
            continue;
        }
        total += 1;
        if p[0] > 220 && p[1] < 50 && p[2] < 50 {
            red += 1;
        } else if p.0.iter().all(|&c| c > 240) {
            white += 1;
        }
    }
    (red, white, total)
}

#[test]
fn test_rotated_cells_are_tiled_as_stripes() {
    // cos 45° = sin 45° ≈ 0.7071: a pure rotation, so the red half-cells
    // become diagonal stripes covering half the area.
    let (red, white, total) = census("[0.7071 0.7071 -0.7071 0.7071 0 0]");
    let (fr, fw) = (red as f64 / total as f64, white as f64 / total as f64);
    assert!((0.35..0.65).contains(&fr), "half the area is solid red: {fr:.3}");
    assert!((0.35..0.65).contains(&fw), "and half stays white: {fw:.3}");
}

#[test]
fn test_axis_aligned_cells_still_tile() {
    let (red, white, total) = census("[1 0 0 1 0 0]");
    let (fr, fw) = (red as f64 / total as f64, white as f64 / total as f64);
    assert!((0.45..0.55).contains(&fr), "{fr:.3}");
    assert!((0.45..0.55).contains(&fw), "{fw:.3}");
}
