//! Separation rendering is held to the same raster budget as page
//! rendering.
//!
//! `render_page` scales a page down to fit `RenderOptions::max_output_pixels`,
//! because nothing in a file bounds `page size × resolution`. The separation
//! renderer allocated one full-size plate per ink, and the CMYK sidecar one
//! full-size lane per spot ink, with no budget: a large `/MediaBox`, or a page
//! naming thousands of inks, asked for gigabytes. Plates and lanes now share
//! the budget — the raster is scaled down so that all of them together fit.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_separations, DEFAULT_MAX_OUTPUT_PIXELS};
use pdf_oxide::PdfDocument;

/// A page of `width` × `height` points painting a square in each of `inks`
/// separation inks; `transparent` adds an ExtGState with a blend mode, which
/// routes the plates through the composite renderer and its sidecar.
fn page(width: u32, height: u32, inks: usize, transparent: bool) -> Vec<u8> {
    let tint = "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>";
    let spaces: String = (0..inks)
        .map(|i| format!("/CS{i} [/Separation /Ink{i} /DeviceCMYK {tint}] "))
        .collect();
    let paint: String = (0..inks)
        .map(|i| format!("/CS{i} cs 1 scn 0 0 10 10 re f\n"))
        .collect();
    let gs = if transparent {
        "/ExtGState << /GS0 << /BM /Multiply >> >>"
    } else {
        ""
    };
    let content = if transparent {
        format!("/GS0 gs\n{paint}")
    } else {
        paint
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Contents 4 0 R \
             /Resources << /ColorSpace << {spaces}>> {gs} >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

/// Pixels across every plate `render_separations` returns.
fn plate_pixels(pdf: Vec<u8>) -> u64 {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    render_separations(&doc, 0, 72)
        .expect("render")
        .iter()
        .map(|p| u64::from(p.width) * u64::from(p.height))
        .sum()
}

#[test]
fn test_a_large_page_of_several_inks_fits_the_budget() {
    // 20000 × 20000 pt at 72 dpi is 400 Mpx a plate.
    let pixels = plate_pixels(page(20_000, 20_000, 4, false));
    assert!(pixels <= DEFAULT_MAX_OUTPUT_PIXELS, "{pixels} plate pixels");
}

#[test]
fn test_many_inks_through_the_composite_fit_the_budget() {
    let pixels = plate_pixels(page(4_000, 4_000, 200, true));
    assert!(pixels <= DEFAULT_MAX_OUTPUT_PIXELS, "{pixels} plate pixels");
}
