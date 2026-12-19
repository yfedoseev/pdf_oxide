//! Text extraction reads a page's decoded content stream from the cache; no
//! interpretation pass copies it.
//!
//! The internal passes over a page — spans, characters, paths, the running
//! artifact pass — each fetched the content through the public accessor,
//! which returns an owned copy of the cached stream, so every pass copied the
//! whole decoded stream: about 5 % of `extract_text` time on long datasheets.
//! The stream here has a length no other buffer has, so a copy of it is an
//! allocation of exactly that size.

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The content stream's length: unfiltered, so decoding it allocates a
/// buffer of exactly this many bytes once.
const LEN: usize = 777_777;

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static OF_LEN: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == LEN && WATCHING.load(Ordering::Relaxed) {
            OF_LEN.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn page() -> Vec<u8> {
    let mut content = b"BT /F1 12 Tf 72 700 Td (Hello) Tj ET\n".to_vec();
    content.resize(LEN, b' ');
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {LEN} >>\nstream\n").into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Stream-sized allocations made while `f` runs.
fn counted(f: impl FnOnce()) -> usize {
    OF_LEN.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    f();
    WATCHING.store(false, Ordering::Relaxed);
    OF_LEN.load(Ordering::Relaxed)
}

#[test]
fn test_extraction_passes_share_the_cached_content_stream() {
    // What loading and decoding the stream once costs: the public accessor
    // does that and then returns one owned copy.
    let probe = PdfDocument::from_bytes(page()).unwrap();
    let decode = counted(|| drop(probe.get_page_content_data(0).unwrap())) - 1;
    // Every pass of a full extraction reads the cached stream, so all of it
    // allocates no more stream-sized buffers than the one decode.
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let mut text = String::new();
    let passes = counted(|| {
        text = doc.extract_text(0).unwrap();
        let _ = doc.extract_chars(0).unwrap();
    });
    assert!(text.contains("Hello"), "{text:?}");
    assert_eq!(passes, decode, "decode alone: {decode}");
}
