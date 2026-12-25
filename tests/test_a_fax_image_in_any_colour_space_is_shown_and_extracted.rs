//! A fax-coded image holds samples of its own colour space (ISO 32000-1:2008
//! §7.4.6, §8.9.5.1), whatever that is. One in a spot colour, or in a gray
//! that comes with a profile, is shown and extracted in the colours its
//! samples have there.
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const WHITE: [u8; 3] = [255; 3];
const BLACK: [u8; 3] = [0; 3];
const RED: [u8; 3] = [255, 0, 0];

/// A page filled by an image of four columns of white pixels and four of black.
fn page(space: &str, entries: &str) -> PdfDocument {
    let image = format!(
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 \
         /ColorSpace {space} {entries}"
    );
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 80] /Contents 4 0 R \
              /Resources << /XObject << /X 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"80 0 0 80 0 0 cm /X Do")),
        // T.4: `1011` is four of white, `011` four of black.
        (5, 0, stream_body(&image, &[0b1011_0110; 8])),
        // No profile that can be read: the colours are those of /DeviceGray.
        (6, 0, stream_body("/N 1", b"")),
    ]);
    PdfDocument::from_bytes(pdf).unwrap()
}

#[test]
fn test_a_fax_image_has_the_colours_of_its_space() {
    // A spot tint of 1, all its ink, is red.
    let spot = "[/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] \
                /C0 [1 1 1] /C1 [1 0 0] /N 1 >>]";
    // §7.4.6, Table 11: white is a sample of 1 unless /BlackIs1.
    for (space, of_zero, of_one) in [
        ("/DeviceGray", BLACK, WHITE),
        ("[/ICCBased 6 0 R]", BLACK, WHITE),
        (spot, WHITE, RED),
    ] {
        for (parms, entries, is_swapped) in [
            ("", "", false),
            // Table 89: the filter "shall always deliver 1-bit samples".
            ("", "/BitsPerComponent 1", false),
            ("/BlackIs1 true", "", true),
            ("", "/BitsPerComponent 1 /Decode [1 0]", true),
            ("/BlackIs1 true", "/Decode [1 0]", false),
        ] {
            let doc = page(
                space,
                &format!(
                    "/Filter /CCITTFaxDecode {entries} \
                     /DecodeParms << /K 0 /Columns 8 /Rows 8 /EncodedByteAlign true {parms} >>"
                ),
            );
            let expected = if is_swapped {
                [of_zero, of_one]
            } else {
                [of_one, of_zero]
            };
            let shown = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
            let pixel = |x: usize| {
                let at = (40 * shown.width as usize + x) * 4;
                [0, 1, 2].map(|c| shown.data[at + c])
            };
            assert_eq!([pixel(20), pixel(60)], expected, "shown: {space} {parms} {entries}");
            let images = doc.extract_images(0).unwrap();
            let [image] = &images[..] else {
                panic!("{} images: {space} {parms} {entries}", images.len());
            };
            let extracted = image.to_dynamic_image().unwrap().to_rgb8();
            let found = [2, 6].map(|x| extracted.get_pixel(x, 4).0);
            assert_eq!(found, expected, "extracted: {space} {parms} {entries}");
        }
    }
}
