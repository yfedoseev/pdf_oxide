//! Image sample rules: `/Decode`, colour-key masking, `/Matte`, and data
//! shorter than the image.
//!
//! ISO 32000-1:2008:
//! - §8.9.5.2 and Table 89: `/Decode` maps every image's samples, JPX
//!   excepted; it was skipped for Indexed and DCT images.
//! - §8.9.6.4: a colour-key `/Mask` array masks the samples whose values fall
//!   in its ranges, compared before decoding; it was skipped for Indexed,
//!   16-bit and DCT images, which painted opaque.
//! - Table 146: `/Matte` on a soft mask says the image's colours were
//!   premultiplied by the mask over the matte colour; they are to be
//!   un-premultiplied before compositing. It was ignored.
//! - Data shorter than the image is padded, as readers do; plain 8-bit and
//!   Indexed images were dropped instead.
#![cfg(feature = "rendering")]

use jpeg_encoder::{ColorType, Encoder};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100×100 page: a red backdrop, then the image XObject 5 (`image_dict`,
/// `data`) over the whole page; `extra` objects follow from object 6.
fn page(image_dict: &str, data: &[u8], extra: &[Vec<u8>]) -> Vec<u8> {
    let content = b"1 0 0 rg 0 0 100 100 re f q 100 0 0 100 0 0 cm /Im0 Do Q";
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image {image_dict} /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    image.extend_from_slice(data);
    image.extend_from_slice(b"\nendstream");
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        stream,
        image,
    ];
    objects.extend_from_slice(extra);
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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

/// The RGB pixel at PDF point (x, y), y up, at 72 dpi.
fn pixel(pdf: Vec<u8>, x: usize, y: usize) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

fn is_red((r, g, b): (u8, u8, u8)) -> bool {
    r > 200 && g < 60 && b < 60
}

fn grey_jpeg(value: u8) -> Vec<u8> {
    let mut jpeg = Vec::new();
    Encoder::new(&mut jpeg, 100)
        .encode(&[value; 16 * 16], 16, 16, ColorType::Luma)
        .unwrap();
    jpeg
}

#[test]
fn test_decode_inverts_an_indexed_image() {
    // Index 0 is black, 1 white; every sample is 0, and /Decode [1 0] turns
    // it into 1.
    let p = pixel(
        page(
            "/Width 8 /Height 1 /ColorSpace [/Indexed /DeviceRGB 1 <000000FFFFFF>] \
             /BitsPerComponent 1 /Decode [1 0]",
            &[0x00],
            &[],
        ),
        50,
        50,
    );
    assert!(p.0 > 200 && p.1 > 200 && p.2 > 200, "index 0 decoded to 1 is white: {p:?}");
}

#[test]
fn test_decode_inverts_a_dct_image() {
    let p = pixel(
        page(
            "/Width 16 /Height 16 /ColorSpace /DeviceGray /BitsPerComponent 8 \
             /Filter /DCTDecode /Decode [1 0]",
            &grey_jpeg(30),
            &[],
        ),
        50,
        50,
    );
    assert!(p.0 > 200, "a dark JPEG under /Decode [1 0] paints light: {p:?}");
}

#[test]
fn test_colour_key_mask_on_an_indexed_image() {
    // Every sample is index 0, which /Mask [0 0] masks: the backdrop shows.
    let p = pixel(
        page(
            "/Width 8 /Height 1 /ColorSpace [/Indexed /DeviceRGB 1 <000000FFFFFF>] \
             /BitsPerComponent 1 /Mask [0 0]",
            &[0x00],
            &[],
        ),
        50,
        50,
    );
    assert!(is_red(p), "the masked index painted opaque: {p:?}");
}

#[test]
fn test_colour_key_mask_on_a_16_bit_image() {
    let p = pixel(
        page(
            "/Width 2 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 16 \
             /Mask [0 255]",
            &[0x00, 0x10, 0x00, 0x20],
            &[],
        ),
        50,
        50,
    );
    assert!(is_red(p), "16-bit samples inside the key range painted opaque: {p:?}");
}

#[test]
fn test_colour_key_mask_on_a_dct_image() {
    let p = pixel(
        page(
            "/Width 16 /Height 16 /ColorSpace /DeviceGray /BitsPerComponent 8 \
             /Filter /DCTDecode /Mask [20 40]",
            &grey_jpeg(30),
            &[],
        ),
        50,
        50,
    );
    assert!(is_red(p), "JPEG samples inside the key range painted opaque: {p:?}");
}

#[test]
fn test_matte_unpremultiplies_the_image() {
    // True colour 0.5 grey at alpha 0.5, premultiplied over a white matte:
    // stored 1 + 0.5·(0.5 − 1) = 0.75. Over the red backdrop the result is
    // 0.5·0.5 + 0.5·red: green 0.25 (64). Without un-premultiplying, the
    // stored 0.75 composites to green 0.375 (96).
    let mask = {
        let mut m = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
            /ColorSpace /DeviceGray /BitsPerComponent 8 /Matte [1] /Length 1 >>\nstream\n"
            .to_vec();
        m.push(128);
        m.extend_from_slice(b"\nendstream");
        m
    };
    let p = pixel(
        page(
            "/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /SMask 6 0 R",
            &[191],
            &[mask],
        ),
        50,
        50,
    );
    assert!(p.1.abs_diff(64) <= 8, "green should be about 64 after un-premultiplying: {p:?}");
}

#[test]
fn test_short_8_bit_image_is_padded_not_dropped() {
    // 4×4 grey, black samples, but only the first two rows are present.
    let p = pixel(
        page("/Width 4 /Height 4 /ColorSpace /DeviceGray /BitsPerComponent 8", &[0u8; 8], &[]),
        50,
        90,
    );
    assert!(!is_red(p), "the short image was dropped and the backdrop shows: {p:?}");
}

#[test]
fn test_short_indexed_image_is_padded_not_dropped() {
    let p = pixel(
        page(
            "/Width 4 /Height 4 /ColorSpace [/Indexed /DeviceRGB 1 <000000FFFFFF>] \
             /BitsPerComponent 8",
            &[0u8; 8],
            &[],
        ),
        50,
        90,
    );
    assert!(!is_red(p), "the short image was dropped and the backdrop shows: {p:?}");
}
