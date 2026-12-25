//! A JPEG in a `/Separation` or `/DeviceN` space holds ink tints (ISO
//! 32000-1:2008 §8.6.6.4, §8.6.6.5): it is shown and extracted in the colour
//! its tint transform gives, as the same samples under any other filter are.
//! They were shown as gray, a photograph in black ink as its negative.
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use jpeg_encoder::{ColorType, Encoder};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const SIDE: u16 = 16;

/// A page filled by an image of one colour, `sample`, in `space`.
fn page(space: &str, sample: &[u8], entries: &str, filter: &str) -> PdfDocument {
    let samples = sample.repeat(usize::from(SIDE) * usize::from(SIDE));
    let data = if filter.is_empty() {
        samples
    } else {
        // The encoder writes the complement of CMYK samples.
        let (kind, samples) = match sample.len() {
            1 => (ColorType::Luma, samples),
            3 => (ColorType::Rgb, samples),
            _ => (ColorType::Cmyk, samples.iter().map(|v| 255 - v).collect()),
        };
        let mut jpeg = Vec::new();
        Encoder::new(&mut jpeg, 100)
            .encode(&samples, SIDE, SIDE, kind)
            .unwrap();
        jpeg
    };
    let image = format!(
        "/Type /XObject /Subtype /Image /Width {SIDE} /Height {SIDE} /BitsPerComponent 8 \
         /ColorSpace {space} {entries} {filter}"
    );
    let swap = "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1]";
    let first = "/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1]";
    let mask = "/Type /XObject /Subtype /Image /Width 16 /Height 16 /BitsPerComponent 8 \
                /ColorSpace /DeviceGray /Matte [0]";
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
              /Resources << /XObject << /X 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"20 0 0 20 0 0 cm /X Do")),
        (5, 0, stream_body(&image, &data)),
        (6, 0, stream_body(swap, b"{ 3 1 roll }")),
        (7, 0, stream_body(first, b"{ pop pop pop 1 exch sub }")),
        (8, 0, stream_body(mask, &[128; 256])),
    ]);
    PdfDocument::from_bytes(pdf).unwrap()
}

/// The colour of the middle of the page, and of the image as extracted.
fn colours(doc: &PdfDocument) -> [[u8; 3]; 2] {
    let page = render_page(doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let middle = (10 * page.width as usize + 10) * 4;
    let shown = [0, 1, 2].map(|c| page.data[middle + c]);
    let images = doc.extract_images(0).unwrap();
    let [image] = &images[..] else {
        panic!("{} images", images.len());
    };
    let extracted = image.to_dynamic_image().unwrap().to_rgb8();
    [shown, extracted.get_pixel(8, 8).0]
}

#[test]
fn test_a_jpeg_of_ink_tints_goes_through_the_tint_transform() {
    let black = "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>";
    let red = "<< /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>";
    let separation = format!("[/Separation /Black /DeviceGray {black}]");
    let one_ink = format!("[/DeviceN [/Black] /DeviceGray {black}]");
    let spot = format!("[/Separation /Spot /DeviceRGB {red}]");
    let three = "[/DeviceN [/A /B /C] /DeviceRGB 6 0 R]";
    let four = "[/DeviceN [/A /B /C /D] /DeviceGray 7 0 R]";
    for (space, sample, entries, expected) in [
        (separation.as_str(), &[255][..], "", [0, 0, 0]),
        (&separation, &[0], "", [255, 255, 255]),
        (&separation, &[55], "", [200, 200, 200]),
        (&separation, &[55], "/Decode [1 0]", [55, 55, 55]),
        (&one_ink, &[255], "", [0, 0, 0]),
        (&spot, &[255], "", [255, 0, 0]),
        (&spot, &[55], "", [255, 200, 200]),
        (three, &[200, 100, 50], "", [50, 200, 100]),
        (four, &[55, 0, 0, 0], "", [200, 200, 200]),
    ] {
        for filter in ["", "/Filter /DCTDecode"] {
            let found = colours(&page(space, sample, entries, filter));
            for (what, found) in ["shown", "extracted"].into_iter().zip(found) {
                let near = (0..3).all(|c| found[c].abs_diff(expected[c]) <= 3);
                assert!(near, "{space} {entries} {filter} {what}: {found:?}, not {expected:?}");
            }
        }
    }
}

/// Table 146: `/Matte` is a tint of the image's ink, undone before the tint
/// transform. Half shown, a stored tint of 64 is one of 128: with white under
/// it, a quarter of the ink.
#[test]
fn test_the_matte_of_a_spot_colour_jpeg_is_undone_on_its_tints() {
    let black = "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>";
    let space = format!("[/Separation /Black /DeviceGray {black}]");
    let flate = page(&space, &[64], "/SMask 8 0 R", "");
    let jpeg = page(&space, &[64], "/SMask 8 0 R", "/Filter /DCTDecode");
    let ([plain, _], [coded, _]) = (colours(&flate), colours(&jpeg));
    for shown in [plain, coded] {
        assert!((0..3).all(|c| shown[c].abs_diff(191) <= 3), "{shown:?}");
    }
}

/// A JPEG with another number of components than the space has inks holds no
/// tints of them; what it shows is unchanged, and nothing fails.
#[test]
fn test_a_jpeg_that_does_not_match_its_inks_is_not_read_as_tints() {
    let red = "<< /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>";
    let space = format!("[/Separation /Spot /DeviceRGB {red}]");
    let doc = page(&space, &[10, 200, 30], "", "/Filter /DCTDecode");
    let shown = colours(&doc)[0];
    assert!((0..3).all(|c| shown[c].abs_diff([10, 200, 30][c]) <= 3), "{shown:?}");
}
