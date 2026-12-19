//! A page's /UserUnit scales its default user space.
//!
//! §8.3.2.3 and Table 30 (PDF 1.6): /UserUnit is "a positive number that
//! shall give the size of default user space units, in multiples of 1/72
//! inch". A large-format page (CAD, maps) states a small MediaBox and a large
//! unit. It was never read, so such a page rendered at 1/UserUnit of its
//! size. pdf.js and MuPDF scale the page by it.
#![cfg(feature = "rendering")]

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(user_unit: &str) -> Vec<u8> {
    let content = "0 0 1 rg 0 0 50 25 re f\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] {user_unit} /Contents 4 0 R >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn render(doc: &PdfDocument) -> (u32, u32, Vec<u8>) {
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(doc, 0, &opts).expect("render");
    (img.width, img.height, img.data)
}

#[test]
fn test_a_page_user_unit_scales_the_render() {
    let doc = PdfDocument::from_bytes(page("/UserUnit 2")).unwrap();
    assert_eq!(doc.page_user_unit(0).unwrap(), 2.0);
    let (w, h, data) = render(&doc);
    assert_eq!((w, h), (200, 100), "a 100x50 page in 2/72-inch units is 200x100 px at 72 dpi");
    // The content scales with it: the quarter-page rectangle's centre,
    // (25, 12.5) in user space, is pixel (50, 75) from the top.
    let at = ((75 * w + 50) * 4) as usize;
    assert_eq!(&data[at..at + 3], &[0, 0, 255]);
    let at = ((25 * w + 150) * 4) as usize;
    assert_eq!(&data[at..at + 3], &[255, 255, 255], "outside the rectangle");
}

#[test]
fn test_an_invalid_user_unit_is_one_and_is_reported() {
    let doc = PdfDocument::from_bytes(page("/UserUnit 0")).unwrap();
    assert_eq!(doc.page_user_unit(0).unwrap(), 1.0);
    assert!(doc
        .structured_warnings()
        .iter()
        .any(|w| w.category == WarningCategory::SpecViolation && w.message.contains("UserUnit")));
    assert_eq!(render(&doc).0, 100);

    let doc = PdfDocument::from_bytes(page("")).unwrap();
    assert_eq!(doc.page_user_unit(0).unwrap(), 1.0);
}
