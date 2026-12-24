//! An image mask says how large it is (ISO 32000-1:2008 §8.9.5.1), and a few
//! bytes can say anything. A size over the limit of any image that the stream
//! does not back is not allocated: the image is painted without the mask, and
//! the page says so.
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, render_separations, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page `points` wide and high that a black image covers, its `/Mask` four
/// bytes long and `side` samples wide and high.
fn masked_by(side: u32, points: u32) -> PdfDocument {
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {points} {points}] /Contents 4 0 R \
                 /Resources << /XObject << /X 5 0 R >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", format!("{points} 0 0 {points} 0 0 cm /X Do").as_bytes())),
        (
            5,
            0,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                 /ColorSpace /DeviceGray /Mask 6 0 R",
                &[0],
            ),
        ),
        (
            6,
            0,
            stream_body(
                &format!(
                    "/Type /XObject /Subtype /Image /ImageMask true /BitsPerComponent 1 \
                     /Width {side} /Height {side}"
                ),
                &[0xFF; 4],
            ),
        ),
    ]);
    PdfDocument::from_bytes(pdf).unwrap()
}

const TOO_LARGE: &str = "an image is drawn without its /Mask: Image error: an image mask: a \
                         4294967295x4294967295 image of 1-byte samples is over the \
                         268435456-byte decode limit";

fn messages(doc: &PdfDocument) -> Vec<String> {
    let warnings = doc.structured_warnings().into_iter();
    warnings.map(|warning| warning.message).collect()
}

#[test]
fn test_a_mask_larger_than_its_data_can_be_is_left_out() {
    let doc = masked_by(u32::MAX, 20);
    let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert_eq!(page.data, [0, 0, 0, 255].repeat(400));
    assert_eq!(messages(&doc), [TOO_LARGE]);
}

#[test]
fn test_the_plates_leave_it_out_too() {
    let doc = masked_by(u32::MAX, 20);
    let plates = render_separations(&doc, 0, 72).unwrap();
    let black = plates
        .iter()
        .find(|plate| plate.ink_name == "Black")
        .unwrap();
    assert_eq!(black.data, [255; 400]);
}

/// The four bytes of this one hold all its samples: each is 1, which hides.
#[test]
fn test_a_mask_its_data_fills_is_applied() {
    let doc = masked_by(4, 20);
    let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert_eq!(messages(&doc), [""; 0]);
    assert_eq!(page.data, [255; 1600]);
}

/// One pixel of the page covers all 25 million samples of this mask. All but
/// 32 are past the end of its data and hide nothing.
#[test]
fn test_a_pixel_may_cover_any_number_of_mask_samples() {
    let doc = masked_by(5000, 1);
    let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let [red, green, blue, alpha] = page.data[..] else {
        panic!("one pixel is four samples, not {}", page.data.len());
    };
    assert_eq!([red, green, blue, alpha], [1, 1, 1, 255]);
}
