//! An image whose declared size needs more samples than the decode ceiling is
//! refused from its dictionary, before its stream is inflated.
//!
//! A Flate stream of zeros is a few hundred kilobytes however many samples it
//! expands to, so its length says nothing of what decoding it takes. The decoder
//! stops at its own output limit (256 MiB), but only after producing that much;
//! the peak allocation of the call shows whether the image was inflated, which the
//! process's size after the call cannot.

mod common;

use common::build_pdf_from_objects;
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

/// The counters are process-wide: each test holds this for its whole body.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A page showing one `side` x `side` DeviceGray 8-bit Flate image of zeros, its
/// data compressed in chunks so the test never holds more than a megabyte of it.
fn document(side: u32) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    let zeros = vec![0u8; 1 << 20];
    let mut remaining = u64::from(side) * u64::from(side);
    while remaining > 0 {
        let n = remaining.min(zeros.len() as u64) as usize;
        enc.write_all(&zeros[..n]).unwrap();
        remaining -= n as u64;
    }
    let data = enc.finish().unwrap();
    let content = "q 200 0 0 200 20 20 cm /Im0 Do Q";
    let contents =
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes();
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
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
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 240] /Contents 4 0 R \
              /Resources << /XObject << /Im0 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, contents),
        (5, 0, image),
    ])
}

#[test]
fn test_an_image_over_the_ceiling_is_refused_without_being_inflated() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // 20000 x 20000 gray is 400 MB of samples, over the 256 MiB ceiling.
    let doc = PdfDocument::from_bytes(document(20_000)).unwrap();
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let outcome = doc.extract_images(0);
    let grew = PEAK.load(Ordering::Relaxed) - before;
    match outcome {
        Err(e) => assert!(e.to_string().contains("limit"), "{e}"),
        Ok(images) => assert!(images.is_empty(), "{} image(s) came back", images.len()),
    }
    assert!(
        grew < 64 * 1024 * 1024,
        "the call held {grew} bytes at once: the image was inflated"
    );
}

#[test]
fn test_an_image_under_the_ceiling_is_still_decoded() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let doc = PdfDocument::from_bytes(document(2_000)).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1);
    assert_eq!((images[0].width(), images[0].height()), (2_000, 2_000));
}
