//! The C ABI reports where each image is placed on the page: its bounding box,
//! its rotation and the transformation matrix that places it.
//!
//! ISO 32000-1:2008 §8.9.4: an image occupies the unit square of image space,
//! mapped onto the page by the current transformation matrix when `Do` paints
//! it. The core records that placement for every image it extracts, and the
//! Python binding exposes it; the C ABI stopped at the image's own properties,
//! so every binding over it could not say where an image sits or how large it
//! is drawn.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::ffi::*;

/// One 8 × 8 grey image — the smallest `extract_images` keeps — drawn twice: upright at 200 × 150 from (36, 361), and
/// turned a quarter turn counter-clockwise.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"q 200 0 0 150 36 361 cm /Im0 Do Q q 0 150 -200 0 500 100 cm /Im0 Do Q",
    );
    let at = buf.len();
    off[5] = at;
    buf.extend_from_slice(
        b"5 0 obj\n<< /Type /XObject /Subtype /Image /Width 8 /Height 8 \
          /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 64 >>\nstream\n",
    );
    buf.extend_from_slice(&[128u8; 64]);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

struct Images {
    doc: *mut pdf_oxide::PdfDocument,
    list: *mut FfiImageList,
}

impl Images {
    fn open() -> Self {
        let bytes = page();
        let mut err = -1;
        let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
        assert!(!doc.is_null(), "open: {err}");
        let list = pdf_document_get_embedded_images(doc, 0, &mut err);
        assert!(!list.is_null(), "images: {err}");
        assert_eq!(pdf_oxide_image_count(list), 2);
        Images { doc, list }
    }
}

impl Drop for Images {
    fn drop(&mut self) {
        pdf_oxide_image_list_free(self.list);
        pdf_document_free(self.doc);
    }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
fn test_image_bbox_is_where_it_is_drawn() {
    let im = Images::open();
    let (mut x, mut y, mut w, mut h, mut err) = (0.0, 0.0, 0.0, 0.0, -1);
    let placed = pdf_oxide_image_get_bbox(im.list, 0, &mut x, &mut y, &mut w, &mut h, &mut err);
    assert_eq!(err, 0);
    assert!(placed, "an image painted by Do has a placement");
    assert!(
        close(x, 36.0) && close(y, 361.0) && close(w, 200.0) && close(h, 150.0),
        "bbox ({x}, {y}, {w}, {h})"
    );
}

#[test]
fn test_image_matrix_is_the_ctm_at_do() {
    let im = Images::open();
    let (mut m, mut err) = ([0.0f32; 6], -1);
    pdf_oxide_image_get_matrix(im.list, 1, m.as_mut_ptr(), &mut err);
    assert_eq!(err, 0);
    let want = [0.0, 150.0, -200.0, 0.0, 500.0, 100.0];
    assert!(m.iter().zip(want).all(|(a, b)| close(*a, b)), "matrix {m:?}");
}

#[test]
fn test_image_rotation_follows_its_matrix() {
    let im = Images::open();
    let mut err = -1;
    assert_eq!(pdf_oxide_image_get_rotation(im.list, 0, &mut err), 0);
    assert_eq!(err, 0);
    assert_eq!(pdf_oxide_image_get_rotation(im.list, 1, &mut err), 90);
    assert_eq!(err, 0);
}

#[test]
fn test_image_placement_refuses_a_bad_index() {
    let im = Images::open();
    let (mut x, mut y, mut w, mut h, mut err) = (0.0, 0.0, 0.0, 0.0, -1);
    assert!(!pdf_oxide_image_get_bbox(im.list, 2, &mut x, &mut y, &mut w, &mut h, &mut err));
    assert_ne!(err, 0);
    let mut m = [0.0f32; 6];
    err = -1;
    pdf_oxide_image_get_matrix(im.list, -1, m.as_mut_ptr(), &mut err);
    assert_ne!(err, 0);
    err = -1;
    pdf_oxide_image_get_matrix(im.list, 0, std::ptr::null_mut(), &mut err);
    assert_ne!(err, 0, "a null matrix buffer is refused");
}
