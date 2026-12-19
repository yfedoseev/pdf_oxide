//! The C ABI's image format names how the image's bytes are encoded.
//!
//! `pdf_oxide_image_get_data` returns an image's bytes as the core holds them:
//! the JPEG stream of a `/DCTDecode` image (ISO 32000-1:2008 §7.4.8), or the
//! raw samples of any other. The format is the only thing that tells a caller
//! which of the two it received. `pdf_oxide_image_get_format` returned the
//! color space instead — the same string `pdf_oxide_image_get_colorspace`
//! returns — so no binding could tell JPEG bytes from raw pixels.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::ffi::*;
use std::ffi::CStr;

/// An 8 × 8 grey JPEG, encoded here.
fn jpeg() -> Vec<u8> {
    let img = image::GrayImage::from_fn(8, 8, |x, _| image::Luma([(x * 32) as u8]));
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode_image(&img)
        .expect("encode");
    out
}

fn image_object(buf: &mut Vec<u8>, off: &mut [usize], id: usize, filter: &str, data: &[u8]) {
    off[id] = buf.len();
    buf.extend_from_slice(
        format!(
            "{id} 0 obj\n<< /Type /XObject /Subtype /Image /Width 8 /Height 8 \
             /ColorSpace /DeviceGray /BitsPerComponent 8{filter} /Length {} >>\nstream\n",
            data.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
}

/// A raw grey image, then a JPEG one.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /XObject << /Raw 5 0 R /Dct 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"q 100 0 0 100 50 600 cm /Raw Do Q q 100 0 0 100 200 600 cm /Dct Do Q",
    );
    image_object(&mut buf, &mut off, 5, "", &[128u8; 64]);
    image_object(&mut buf, &mut off, 6, " /Filter /DCTDecode", &jpeg());
    write_xref(&mut buf, &off);
    buf
}

fn format_of(list: *const FfiImageList, index: i32) -> String {
    let mut err = -1;
    let s = pdf_oxide_image_get_format(list, index, &mut err);
    assert_eq!(err, 0, "format({index})");
    assert!(!s.is_null());
    let out = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
    free_string(s);
    out
}

#[test]
fn test_image_format_names_the_data_encoding() {
    let bytes = page();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    let list = pdf_document_get_embedded_images(doc, 0, &mut err);
    assert!(!list.is_null(), "images: {err}");
    assert_eq!(pdf_oxide_image_count(list), 2);
    let formats = [format_of(list, 0), format_of(list, 1)];
    pdf_oxide_image_list_free(list);
    pdf_document_free(doc);
    assert_eq!(formats, ["raw".to_string(), "jpeg".to_string()]);
}
