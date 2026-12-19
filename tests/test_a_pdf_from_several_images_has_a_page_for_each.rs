//! A PDF built from several images through the C interface has one page per
//! image, in order; a set with an image that cannot be read is refused, not
//! turned into a PDF of the readable ones.

use pdf_oxide::ffi;
use pdf_oxide::PdfDocument;

/// A `width` x `height` RGB PNG of one colour.
fn png(width: u32, height: u32) -> Vec<u8> {
    let mut row = vec![0u8];
    row.extend(std::iter::repeat_n([200u8, 30, 30], width as usize).flatten());
    let raw: Vec<u8> = std::iter::repeat_n(row, height as usize)
        .flatten()
        .collect();
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut encoder, &raw).unwrap();
    let idat = encoder.finish().unwrap();
    let chunk = |kind: &[u8], data: &[u8]| {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut crc = crc32fast::Hasher::new();
        crc.update(kind);
        crc.update(data);
        out.extend_from_slice(&crc.finalize().to_be_bytes());
        out
    };
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    out.extend(chunk(b"IHDR", &ihdr));
    out.extend(chunk(b"IDAT", &idat));
    out.extend(chunk(b"IEND", &[]));
    out
}

fn from_images(images: &[Vec<u8>]) -> (*mut pdf_oxide::api::Pdf, i32) {
    let pointers: Vec<*const u8> = images.iter().map(|i| i.as_ptr()).collect();
    let lengths: Vec<usize> = images.iter().map(Vec::len).collect();
    let mut code = 0;
    let pdf =
        ffi::pdf_from_images_bytes(pointers.as_ptr(), lengths.as_ptr(), images.len(), &mut code);
    (pdf, code)
}

#[test]
fn test_a_pdf_from_two_images_has_two_pages() {
    let (pdf, code) = from_images(&[png(4, 3), png(3, 4)]);
    assert_eq!(code, 0);
    assert!(!pdf.is_null());
    let mut len = 0;
    let mut code = 0;
    let bytes = ffi::pdf_save_to_bytes(pdf, &mut len, &mut code);
    assert_eq!(code, 0);
    let saved = unsafe { std::slice::from_raw_parts(bytes, len as usize) }.to_vec();
    ffi::free_bytes(bytes);
    ffi::pdf_free(pdf);
    assert_eq!(
        PdfDocument::from_bytes(saved)
            .unwrap()
            .page_count()
            .unwrap(),
        2
    );
}

#[test]
fn test_a_set_with_an_unreadable_image_is_refused() {
    let (pdf, code) = from_images(&[png(2, 2), b"not an image".to_vec()]);
    assert!(pdf.is_null(), "a PDF of the readable images came back");
    assert_ne!(code, 0);
}

#[test]
fn test_no_images_is_refused() {
    let mut code = 0;
    let pdf = ffi::pdf_from_images_bytes(std::ptr::null(), std::ptr::null(), 0, &mut code);
    assert!(pdf.is_null());
    assert_eq!(code, 1);
}
