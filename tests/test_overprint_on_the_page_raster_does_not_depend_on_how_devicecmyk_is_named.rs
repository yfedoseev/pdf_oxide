//! Overprinting a DeviceCMYK colour paints the same pixels whether the space
//! is selected by the `k` operator or by a resource name that resolves to
//! DeviceCMYK.
//!
//! Page: 100 x 100 pt, white. The whole page is filled cyan with
//! `1 0 0 0 k`. Then, under an ExtGState with `/OP true /op true /OPM 1`, the
//! square 25..75 is filled with black-only CMYK `0 0 0 0.3` (a 30% tint, so
//! the overprinted and plainly painted results differ widely):
//!
//! - page A selects it with `0 0 0 0.3 k`;
//! - page B with `/CS0 cs 0 0 0 0.3 sc`, where `/CS0` is `/DeviceCMYK`.
//!
//! The centre pixel (50, 50) of page A equals that of page B (±12 per channel),
//! and so does the cyan backdrop at (10, 10).
//!
//! ISO 32000-1:2008 §8.6.7 and §11.7.4.5: overprint mode 1 applies "when the
//! current colour space is DeviceCMYK"; a colour space resource whose value is
//! the name DeviceCMYK (§8.6.3) selects that same space, so the two pages
//! describe the same paint and must give the same composite colour whatever
//! policy the renderer adopts for overprint on an RGB raster.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const TOL: i32 = 12;

fn build(objects: &[String]) -> Vec<u8> {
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

/// A cyan page overprinted with black in the square 25..75, the black chosen
/// by `select`.
fn overprint_page(select: &str) -> Vec<u8> {
    let content = format!("1 0 0 0 k 0 0 100 100 re f /OP1 gs {select} 25 25 50 50 re f");
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << /CS0 /DeviceCMYK >> \
         /ExtGState << /OP1 << /Type /ExtGState /OP true /op true /OPM 1 >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ])
}

fn rgb_at(img: &pdf_oxide::rendering::RenderedImage, x: usize, y: usize) -> [i32; 3] {
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    [
        i32::from(img.data[i]),
        i32::from(img.data[i + 1]),
        i32::from(img.data[i + 2]),
    ]
}

fn render(pdf: Vec<u8>) -> pdf_oxide::rendering::RenderedImage {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap()
}

#[test]
fn test_overprinted_black_is_the_same_by_operator_or_by_named_space() {
    let by_operator = render(overprint_page("0 0 0 0.3 k"));
    let by_name = render(overprint_page("/CS0 cs 0 0 0 0.3 sc"));
    for (x, y, what) in [(50, 50, "overprinted square"), (10, 10, "cyan backdrop")] {
        let (a, b) = (rgb_at(&by_operator, x, y), rgb_at(&by_name, x, y));
        assert!(
            a.iter().zip(b).all(|(p, q)| (p - q).abs() <= TOL),
            "{what}: `k` gives {a:?}, a DeviceCMYK resource gives {b:?} (±{TOL})"
        );
    }
}
