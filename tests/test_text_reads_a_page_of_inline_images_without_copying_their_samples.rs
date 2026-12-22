//! Reading a page's text skips each inline image (ISO 32000-1:2008 §8.9.7)
//! without copying its samples: the text, the rule paths and the image
//! placements need where the image ends and where it is drawn, not its
//! bytes.
//!
//! One page draws `IMAGES` small inline images whose samples are
//! 61 × 53 × 8-bit gray = 3,233 bytes, a length nothing else in the file
//! has, then a line of text and a rule, as a page of figures and a caption
//! is: the text and rule passes read past every image to reach them. Each
//! copy of an image's samples allocates a block of exactly that length. The
//! image API still returns every image, with its samples.
//!
//! The allocator below counts the whole process, so this file's tests take
//! turns (`ONE_AT_A_TIME`). The same page is classified (text, scan,
//! figures) without copying the samples, and a page of eight times the
//! images costs about eight times the time, not sixty-four.

mod common;

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);
const SAMPLES: usize = 61 * 53;
const IMAGES: usize = 200;

/// The tests of this file run one at a time: the allocator counts the
/// blocks of every thread.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn note(size: usize) {
    if size == SAMPLES && WATCHING.load(Ordering::Relaxed) {
        COPIES.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        note(size);
        unsafe { System.realloc(p, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn pdf() -> Vec<u8> {
    let mut content = Vec::new();
    for i in 0..IMAGES {
        let (x, y) = (20 + (i % 20) * 28, 40 + (i / 20) * 60);
        content.extend_from_slice(
            format!("q 24 0 0 21 {x} {y} cm BI /W 61 /H 53 /BPC 8 /CS /G ID ").as_bytes(),
        );
        // Sample bytes that hold no `EI` and no white space, so the image
        // ends where its length says.
        content.extend(std::iter::repeat_n(b'a' + (i % 20) as u8, SAMPLES));
        content.extend_from_slice(b"\nEI Q\n");
    }
    content.extend_from_slice(b"BT /F1 12 Tf 72 760 Td (Text beside the images) Tj ET\n");
    content.extend_from_slice(b"0.5 w 72 750 m 540 750 l S\n");
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", &content)),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ])
}

#[test]
fn test_a_page_of_inline_images_is_read_as_text_without_copying_their_samples() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pdf = pdf();
    let doc = PdfDocument::from_bytes(pdf.clone()).unwrap();
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let text = doc.extract_text(0).unwrap();
    WATCHING.store(false, Ordering::Relaxed);
    let copies = COPIES.load(Ordering::Relaxed);
    assert!(text.contains("Text beside the images"), "{text:?}");
    // Guard: the image API still reads every inline image whole.
    let images = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_images(0)
        .unwrap();
    assert_eq!(images.len(), IMAGES);
    assert!(images
        .iter()
        .all(|im| im.width() == 61 && im.height() == 53));
    assert_eq!(
        copies, 0,
        "reading the text of a page of {IMAGES} inline images copied their samples {copies} times"
    );
}

/// A page of `images` small inline images (16 samples each, not the counted
/// length) and a line of text after them.
fn page_of(images: usize) -> Vec<u8> {
    let mut content = Vec::new();
    for i in 0..images {
        let (x, y) = ((i % 100) * 6, (i / 100) % 120 * 6);
        content.extend_from_slice(
            format!("q 4 0 0 4 {x} {y} cm BI /W 4 /H 4 /BPC 8 /CS /G ID ").as_bytes(),
        );
        content.extend(std::iter::repeat_n(b'a' + (i % 20) as u8, 16));
        content.extend_from_slice(b"\nEI Q\n");
    }
    content.extend_from_slice(b"BT /F1 12 Tf 72 760 Td (Text after the images) Tj ET\n");
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", &content)),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ])
}

/// Reading the text of a page of inline images costs in proportion to the
/// images: eight times the images cost about eight times the CPU time, not
/// sixty-four times (the best of three reads of each, on this thread).
#[test]
fn test_the_text_of_a_page_of_inline_images_costs_in_proportion_to_the_images() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cost = |images: usize| {
        let pdf = page_of(images);
        (0..3)
            .map(|_| {
                let doc = PdfDocument::from_bytes(pdf.clone()).unwrap();
                let started = common::cost::thread_cpu();
                let text = doc.extract_text(0).unwrap();
                let spent = common::cost::thread_cpu().saturating_sub(started);
                assert!(text.contains("Text after the images"), "{text:?}");
                spent
            })
            .min()
            .unwrap()
    };
    // Both content streams are longer than the 256 KiB past which text
    // regions are found by a prescan: the two sizes take the same path.
    common::cost::assert_linear(8, || cost(4_000), || cost(32_000));
}

/// Telling what kind of page it is (text, scan, figures) reads the render
/// mode and the shown strings, not the images' samples: classifying a page
/// of inline images copies none of them.
#[test]
fn test_classifying_a_page_of_inline_images_does_not_copy_their_samples() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let kind = doc.classify_page(0);
    WATCHING.store(false, Ordering::Relaxed);
    let copies = COPIES.load(Ordering::Relaxed);
    assert!(kind.is_ok(), "{kind:?}");
    assert_eq!(
        copies, 0,
        "classifying a page of {IMAGES} inline images copied their samples {copies} times"
    );
}
