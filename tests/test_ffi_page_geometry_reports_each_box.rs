//! The C ABI reports each page boundary box, sizes and rotation as the page
//! defines them.
//!
//! ISO 32000-1:2008 Table 30: `/CropBox` defaults to the media box and
//! `/BleedBox`, `/TrimBox`, `/ArtBox` to the crop box; `/MediaBox`, `/CropBox`
//! and `/Rotate` are inheritable. §14.11.2 reduces a box to its intersection
//! with the media box. The five box calls were one macro body that returned the
//! media box whatever its name, wrote the box's upper-right corner where its
//! width and height belong (as did `pdf_page_get_width`/`height`), and
//! `pdf_page_get_rotation` returned 0 for every page.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::ffi::*;

/// `/MediaBox [36 36 648 828]` (612 × 792 from an offset origin), a crop box,
/// a trim box, and `/Rotate 90` inherited from the page tree.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 5];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 /Rotate 90 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [36 36 648 828] /CropBox [50 50 600 800] \
         /TrimBox [60 60 590 790] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    write_xref(&mut buf, &off);
    buf
}

type BoxFn = extern "C" fn(
    *mut pdf_oxide::PdfDocument,
    i32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut i32,
);

fn read_box(doc: *mut pdf_oxide::PdfDocument, f: BoxFn, page: i32) -> ([f32; 4], i32) {
    let (mut x, mut y, mut w, mut h, mut err) = (0.0, 0.0, 0.0, 0.0, -1);
    f(doc, page, &mut x, &mut y, &mut w, &mut h, &mut err);
    ([x, y, w, h], err)
}

fn open() -> *mut pdf_oxide::PdfDocument {
    let bytes = page();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    doc
}

#[test]
fn test_each_box_call_reports_its_own_box_as_origin_and_size() {
    let doc = open();
    assert_eq!(read_box(doc, pdf_page_get_media_box, 0), ([36.0, 36.0, 612.0, 792.0], 0));
    assert_eq!(read_box(doc, pdf_page_get_crop_box, 0), ([50.0, 50.0, 550.0, 750.0], 0));
    assert_eq!(read_box(doc, pdf_page_get_trim_box, 0), ([60.0, 60.0, 530.0, 730.0], 0));
    // No /BleedBox or /ArtBox: both default to the crop box.
    assert_eq!(read_box(doc, pdf_page_get_bleed_box, 0), ([50.0, 50.0, 550.0, 750.0], 0));
    assert_eq!(read_box(doc, pdf_page_get_art_box, 0), ([50.0, 50.0, 550.0, 750.0], 0));
    pdf_document_free(doc);
}

#[test]
fn test_page_size_and_inherited_rotation() {
    let doc = open();
    let mut err = -1;
    assert_eq!(pdf_page_get_width(doc, 0, &mut err), 612.0);
    assert_eq!(pdf_page_get_height(doc, 0, &mut err), 792.0);
    assert_eq!(pdf_page_get_rotation(doc, 0, &mut err), 90);
    assert_eq!(err, 0);
    pdf_document_free(doc);
}

/// Error code the C ABI reports for a page that does not exist.
const ERR_INVALID_PAGE: i32 = 6;

#[test]
fn test_a_negative_page_index_is_refused() {
    let doc = open();
    assert_eq!(read_box(doc, pdf_page_get_crop_box, -1).1, ERR_INVALID_PAGE);
    let mut err = -1;
    pdf_page_get_rotation(doc, -1, &mut err);
    assert_eq!(err, ERR_INVALID_PAGE);
    pdf_document_free(doc);
}
