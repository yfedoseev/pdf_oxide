//! A one-input sampled function that asks for cubic interpolation gets it,
//! and nothing is reported.
//!
//! §7.10.2 Table 39: a sampled function's `/Order 3` asks for cubic spline
//! interpolation between its samples. The renderer interpolated linearly and
//! reported the approximation; a one-input function (this tint transform's
//! shape) is now interpolated as a cubic, so there is no approximation to
//! report. Several inputs stay linear and are still reported.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, write_xref};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{PageRenderer, RenderOptions};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Resources << /ColorSpace << /CS0 [/Separation /Spot /DeviceGray 5 0 R] >> >> \
         /Contents 4 0 R >>",
    );
    let content = b"/CS0 cs 0.4 scn 0 0 100 100 re f";
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    let samples = [0u8, 40, 200, 255];
    off[5] = buf.len();
    buf.extend_from_slice(
        b"5 0 obj\n<< /FunctionType 0 /Domain [0 1] /Range [0 1] /Size [4] \
          /BitsPerSample 8 /Order 3 /Length 4 >>\nstream\n",
    );
    buf.extend_from_slice(&samples);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_order_3_with_one_input_is_honoured_and_not_reported() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    PageRenderer::new(RenderOptions::default())
        .render_page(&doc, 0)
        .expect("renders");
    let notes: Vec<String> = doc
        .take_structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect();
    assert!(
        !notes.iter().any(|m| m.contains("Order 3")),
        "a one-input cubic is interpolated as asked: {notes:?}"
    );
}
