//! The images a page paints can be listed with their size, colour space and
//! placement without decoding a sample of any of them.
//!
//! `extract_images` decodes every image before it reports where the image is
//! drawn, so measuring how much of a page images cover cost a full decode of
//! each one: a Flate image of a scanned page inflates to tens of megabytes
//! only to be dropped once its box is read. `page_image_handles` reads the
//! same facts from the image dictionary (§8.9.5) and the content stream's
//! matrix (§8.9.4), and the C ABI the bindings sit on reaches it.

mod common;

use common::build_pdf_from_objects;
use common::stream_body;
use pdf_oxide::ffi::*;
use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Peak;
static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Peak {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = HELD.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        HELD.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Peak = Peak;

/// How far above the memory held at the start `f` took the heap.
fn peak_growth<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = HELD.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let out = f();
    (out, PEAK.load(Ordering::Relaxed).saturating_sub(base))
}

fn deflate(data: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// A page painting three images: a large Flate RGB image upright, a small
/// grey image a quarter turn round, and the grey image again inside a form
/// whose `/Matrix` scales and moves it.
fn page(side: u32) -> Vec<u8> {
    let content = b"q 300 0 0 200 50 400 cm /Big Do Q \
                    q 0 120 -80 0 500 100 cm /Small Do Q \
                    q 1 0 0 1 20 30 cm /Frame Do Q";
    let big = deflate(&vec![200u8; (side * side * 3) as usize]);
    let small = vec![90u8; 16 * 16];
    let form = b"q 40 0 0 30 0 0 cm /Small Do Q";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /XObject << /Big 5 0 R /Small 6 0 R /Frame 7 0 R >> >> \
              /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content)),
        (
            5,
            0,
            stream_body(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {side} /Height {side} \
                     /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode"
                ),
                &big,
            ),
        ),
        (
            6,
            0,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 16 /Height 16 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &small,
            ),
        ),
        (
            7,
            0,
            stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Matrix [2 0 0 2 100 50] \
                 /Resources << /XObject << /Small 6 0 R >> >>",
                form,
            ),
        ),
    ])
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
fn test_image_handles_report_what_extracted_images_report() {
    let doc = PdfDocument::from_bytes(page(64)).unwrap();
    let handles = doc.page_image_handles(0).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(handles.len(), 3, "{handles:?}");
    assert_eq!(images.len(), handles.len());
    for (h, img) in handles.iter().zip(&images) {
        assert_eq!((h.width, h.height), (img.width(), img.height()));
        assert_eq!(h.bits_per_component, img.bits_per_component());
        assert_eq!(format!("{:?}", h.color_space), format!("{:?}", img.color_space()));
        assert_eq!(h.matrix(), img.matrix());
        assert_eq!(h.rotation_degrees as i32, img.rotation_degrees());
        let b = img.bbox().expect("an extracted image has a box");
        assert!(
            close(h.bbox.x, b.x)
                && close(h.bbox.y, b.y)
                && close(h.bbox.width, b.width)
                && close(h.bbox.height, b.height),
            "{:?} vs {b:?}",
            h.bbox
        );
    }
    // The form's matrix and the CTM at its `Do` both place the inner image.
    assert_eq!(handles[2].matrix(), [80.0, 0.0, 0.0, 60.0, 120.0, 80.0]);
}

#[test]
fn test_listing_image_handles_decodes_no_image() {
    // A 1500 × 1500 RGB image inflates to 6.75 MB; its stream is a few kB.
    let doc = PdfDocument::from_bytes(page(1500)).unwrap();
    let (handles, listed) = peak_growth(|| doc.page_image_handles(0).unwrap());
    assert_eq!(handles[0].width, 1500);
    drop(handles);
    let (images, decoded) = peak_growth(|| doc.extract_images(0).unwrap());
    assert_eq!(images[0].width(), 1500);
    assert!(decoded > 6_000_000, "the decode this test guards against took {decoded} bytes");
    assert!(listed < 1_000_000, "listing the images took {listed} bytes of heap");
}

#[test]
fn test_image_handles_read_an_image_whose_data_cannot_be_decoded() {
    let bytes = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /XObject << /Im 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"q 100 0 0 50 10 20 cm /Im Do Q")),
        (
            5,
            0,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 400 /Height 300 \
                 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode",
                b"these bytes are not a zlib stream",
            ),
        ),
    ]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let handles = doc.page_image_handles(0).unwrap();
    assert_eq!(handles.len(), 1);
    assert_eq!((handles[0].width, handles[0].height), (400, 300));
    assert_eq!(handles[0].matrix(), [100.0, 0.0, 0.0, 50.0, 10.0, 20.0]);
}

struct HandleList {
    doc: *mut PdfDocument,
    list: *mut FfiImageHandleList,
}

impl HandleList {
    fn open(bytes: &[u8]) -> Self {
        let mut err = -1;
        let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
        assert!(!doc.is_null(), "open: {err}");
        let list = pdf_document_get_image_handles(doc, 0, &mut err);
        assert!(!list.is_null(), "handles: {err}");
        assert_eq!(err, 0);
        HandleList { doc, list }
    }
}

impl Drop for HandleList {
    fn drop(&mut self) {
        pdf_oxide_image_handle_list_free(self.list);
        pdf_document_free(self.doc);
    }
}

#[test]
fn test_c_abi_image_handles_answer_what_the_image_getters_answer() {
    let bytes = page(64);
    let hl = HandleList::open(&bytes);
    let mut err = -1;
    let images = pdf_document_get_embedded_images(hl.doc, 0, &mut err);
    assert!(!images.is_null(), "images: {err}");
    let n = pdf_oxide_image_handle_count(hl.list);
    assert_eq!(n, 3);
    assert_eq!(pdf_oxide_image_count(images), n);
    for i in 0..n {
        let mut e = -1;
        assert_eq!(
            pdf_oxide_image_handle_get_width(hl.list, i, &mut e),
            pdf_oxide_image_get_width(images, i, &mut e)
        );
        assert_eq!(
            pdf_oxide_image_handle_get_height(hl.list, i, &mut e),
            pdf_oxide_image_get_height(images, i, &mut e)
        );
        assert_eq!(
            pdf_oxide_image_handle_get_bits_per_component(hl.list, i, &mut e),
            pdf_oxide_image_get_bits_per_component(images, i, &mut e)
        );
        assert_eq!(
            pdf_oxide_image_handle_get_rotation(hl.list, i, &mut e),
            pdf_oxide_image_get_rotation(images, i, &mut e)
        );
        let (a, b) = (
            pdf_oxide_image_handle_get_colorspace(hl.list, i, &mut e),
            pdf_oxide_image_get_colorspace(images, i, &mut e),
        );
        // SAFETY: both are library strings, freed below.
        let (sa, sb) = unsafe {
            (
                std::ffi::CStr::from_ptr(a).to_str().unwrap().to_string(),
                std::ffi::CStr::from_ptr(b).to_str().unwrap().to_string(),
            )
        };
        free_string(a);
        free_string(b);
        assert_eq!(sa, sb);
        let (mut m1, mut m2) = ([0f32; 6], [0f32; 6]);
        pdf_oxide_image_handle_get_matrix(hl.list, i, m1.as_mut_ptr(), &mut e);
        assert_eq!(e, 0);
        pdf_oxide_image_get_matrix(images, i, m2.as_mut_ptr(), &mut e);
        assert_eq!(m1, m2);
        let (mut x, mut y, mut w, mut h) = (0f32, 0f32, 0f32, 0f32);
        assert!(pdf_oxide_image_handle_get_bbox(
            hl.list, i, &mut x, &mut y, &mut w, &mut h, &mut e
        ));
        let (mut x2, mut y2, mut w2, mut h2) = (0f32, 0f32, 0f32, 0f32);
        assert!(pdf_oxide_image_get_bbox(images, i, &mut x2, &mut y2, &mut w2, &mut h2, &mut e));
        assert!(close(x, x2) && close(y, y2) && close(w, w2) && close(h, h2));
        assert!(!pdf_oxide_image_handle_is_inline(hl.list, i, &mut e));
        assert_eq!(e, 0);
    }
    pdf_oxide_image_list_free(images);
}

#[test]
fn test_c_abi_image_handles_refuse_a_bad_index() {
    let bytes = page(64);
    let hl = HandleList::open(&bytes);
    let mut err = -1;
    assert_eq!(pdf_oxide_image_handle_get_width(hl.list, 3, &mut err), 0);
    assert_ne!(err, 0);
    err = -1;
    let mut m = [7f32; 6];
    pdf_oxide_image_handle_get_matrix(hl.list, -1, m.as_mut_ptr(), &mut err);
    assert_ne!(err, 0);
    err = -1;
    assert!(pdf_document_get_image_handles(hl.doc, 9, &mut err).is_null());
    assert_ne!(err, 0);
    assert_eq!(pdf_oxide_image_handle_count(std::ptr::null()), 0);
}
