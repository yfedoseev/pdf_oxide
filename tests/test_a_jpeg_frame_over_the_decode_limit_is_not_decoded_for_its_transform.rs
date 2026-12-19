//! A `/DCTDecode` image is handed back as its compressed bytes; the few paths that
//! decode it to samples first (the `/ColorTransform` parameter, CMYK) must not do so
//! for a frame whose header declares more samples than the decode ceiling (256 MiB):
//! a 20,000 x 20,000 RGB frame is 1.2 GB however small the stream is. The peak
//! allocation of the call shows whether the frame was decoded.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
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

/// A small RGB JPEG whose frame header (SOF0) is rewritten to `side` x `side`.
fn jpeg_declaring(side: u16) -> Vec<u8> {
    let img =
        image::RgbImage::from_fn(8, 8, |x, y| image::Rgb([(x * 30) as u8, (y * 30) as u8, 90]));
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode_image(&img)
        .expect("encode");
    let sof = out
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("baseline SOF0");
    // marker (2), length (2), precision (1), height (2), width (2)
    out[sof + 5..sof + 7].copy_from_slice(&side.to_be_bytes());
    out[sof + 7..sof + 9].copy_from_slice(&side.to_be_bytes());
    out
}

fn page(jpeg: &[u8], side: u16) -> Vec<u8> {
    let content = "q 100 0 0 100 0 0 cm /Im1 Do Q";
    let contents =
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes();
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} /ColorSpace /DeviceRGB \
         /BitsPerComponent 8 /Filter /DCTDecode /DecodeParms << /ColorTransform 0 >> /Length {} >>\nstream\n",
        jpeg.len()
    )
    .into_bytes();
    image.extend_from_slice(jpeg);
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

#[test]
fn test_a_jpeg_frame_over_the_ceiling_is_not_decoded_for_its_color_transform() {
    let doc = PdfDocument::from_bytes(page(&jpeg_declaring(20_000), 20_000)).unwrap();
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let images = doc.extract_images(0).expect("the JPEG is still returned");
    let grew = PEAK.load(Ordering::Relaxed) - before;
    assert_eq!(images.len(), 1);
    assert!(
        grew < 64 * 1024 * 1024,
        "the call held {grew} bytes at once: the frame was decoded"
    );
}
