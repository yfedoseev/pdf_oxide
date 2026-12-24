//! The soft mask of the graphics state applies to every object painted under
//! it (ISO 32000-1:2008 §11.6.4.3), an inline image like an image XObject.
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// The gray of a page's left and right half, black drawn through a mask that
/// lets the left half through, and half of the right.
fn halves(paint: &str) -> [u8; 2] {
    let state = "/Masked gs 20 0 0 20 0 0 cm";
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
              /Resources << /XObject << /X 6 0 R >> /ExtGState << /Masked << /SMask << \
              /Type /Mask /S /Luminosity /G 5 0 R >> >> >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", format!("{state} {paint}").as_bytes())),
        (
            5,
            0,
            stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 20 20] \
                 /Group << /S /Transparency /CS /DeviceGray >>",
                b"1 g 0 0 10 20 re f 0.5 g 10 0 10 20 re f",
            ),
        ),
        (
            6,
            0,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                 /ColorSpace /DeviceGray",
                &[0],
            ),
        ),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    [5, 15].map(|x| page.data[(10 * page.width as usize + x) * 4])
}

#[test]
fn test_an_inline_image_is_masked_as_every_paint_is() {
    for paint in [
        "0 0 1 1 re f",
        "/X Do",
        "BI /W 1 /H 1 /BPC 8 /CS /G ID \0 EI",
        "BI /W 1 /H 1 /IM true ID \0 EI",
    ] {
        let [left, right] = halves(paint);
        assert_eq!(left, 0, "`{paint}`");
        // Two roundings, of the mask's gray and of the paint, may each add one.
        assert!((126..=129).contains(&right), "`{paint}`: {right}");
    }
}
