//! A soft mask's group is placed under the CTM in force at `gs`, whether the
//! mask is limited to the masked shape by the group's `/BBox` or by what the
//! group paints.
//!
//! ISO 32000-1:2008 §11.6.5.2 defines the mask in the coordinate system in
//! effect when the ExtGState sets it. A page that opens with a y-flip
//! (`1 0 0 -1 0 792 cm`) or a shift lost every soft-masked fill when the group
//! and its `/BBox` were placed as if the CTM were the identity.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A dark box under an `/SMask` whose group has `bbox` and paints `paint`,
/// all drawn after `cm`.
fn page(cm: &str, rect: &str, bbox: &str, paint: &str) -> Vec<u8> {
    let content = format!("q {cm} cm /S gs 0.2 0.3 0.4 rg {rect} re f Q");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /ExtGState << /S 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /ExtGState /SMask << /Type /Mask /S /Alpha /G 6 0 R >> >>".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox {bbox} /Group << /S /Transparency >> \
             /Length {} >>\nstream\n{paint}\nendstream",
            paint.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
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

/// Each CTM puts the box at (100,600)-(500,650) on the page; returns the
/// colour at the box centre for the mask limited by `/BBox` and by paint.
fn box_centres(cm: &str, (x, y, w, h): (i32, i32, i32, i32)) -> [[u8; 3]; 2] {
    let rect = format!("{x} {y} {w} {h}");
    let variants = [
        (
            format!("[{x} {y} {} {}]", x + w, y + h),
            "0 g -1000 -1000 3000 3000 re f".to_string(),
        ),
        ("[-1000 -1000 3000 3000]".to_string(), format!("0 g {rect} re f")),
    ];
    variants.map(|(bbox, paint)| {
        let doc = PdfDocument::from_bytes(page(cm, &rect, &bbox, &paint)).unwrap();
        let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let i = ((792 - 625) * img.width as usize + 300) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    })
}

fn is_box_colour(c: [u8; 3]) -> bool {
    c.iter()
        .zip([51u8, 77, 102])
        .all(|(a, b)| a.abs_diff(b) <= 1)
}

#[test]
fn test_the_identity_ctm_shows_the_masked_box() {
    let got = box_centres("1 0 0 1 0 0", (100, 600, 400, 50));
    assert!(got.iter().all(|&c| is_box_colour(c)), "{got:?}");
}

#[test]
fn test_a_y_flipped_ctm_shows_the_masked_box() {
    let got = box_centres("1 0 0 -1 0 792", (100, 142, 400, 50));
    assert!(got.iter().all(|&c| is_box_colour(c)), "{got:?}");
}

#[test]
fn test_a_shifted_ctm_shows_the_masked_box() {
    let got = box_centres("1 0 0 1 50 100", (50, 500, 400, 50));
    assert!(got.iter().all(|&c| is_box_colour(c)), "{got:?}");
}
