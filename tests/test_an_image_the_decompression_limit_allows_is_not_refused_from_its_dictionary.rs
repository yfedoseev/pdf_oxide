//! The ceiling that refuses an image from its dictionary is the decompression limit the
//! inflater itself applies (`PDF_OXIDE_MAX_DECOMPRESS_MB`, 256 MiB by default), not a
//! fixed 256 MiB: an image that limit allows decoded in the previous release.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::PdfDocument;
use std::io::Write;

/// A gray 8-bit square of zeros, with its stream flate-compressed or not.
fn page(side: u32, flate: bool) -> Vec<u8> {
    let n = u64::from(side) * u64::from(side);
    let (data, filter) = if flate {
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        let zeros = vec![0u8; 1 << 20];
        let mut left = n;
        while left > 0 {
            let k = left.min(zeros.len() as u64) as usize;
            enc.write_all(&zeros[..k]).unwrap();
            left -= k as u64;
        }
        (enc.finish().unwrap(), "/Filter /FlateDecode ")
    } else {
        (vec![0u8; n as usize], "")
    };
    let content = "q 100 0 0 100 0 0 cm /Im1 Do Q";
    let contents =
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes();
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} /ColorSpace /DeviceGray \
         /BitsPerComponent 8 {filter}/Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    image.extend_from_slice(&data);
    image.extend_from_slice(b"\nendstream");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /XObject << /Im1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, contents),
        (5, 0, image),
    ])
}

/// One at a time: each holds a few hundred megabytes, and the limit is process-wide.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// 17,000 x 17,000 gray is 289 MB of samples, over the default 256 MiB.
const SIDE: u32 = 17_000;

#[test]
fn test_a_flate_image_over_the_default_is_decoded_when_the_limit_is_raised() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("PDF_OXIDE_MAX_DECOMPRESS_MB", "1024");
    let doc = PdfDocument::from_bytes(page(SIDE, true)).unwrap();
    let images = doc
        .extract_images(0)
        .expect("the raised limit allows the image");
    assert_eq!(images.len(), 1);
    assert_eq!((images[0].width(), images[0].height()), (SIDE, SIDE));
}
