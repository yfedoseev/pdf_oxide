//! The cap on the clip masks a separation plate keeps counts every way a clip
//! is made and every frame of the walk:
//!
//! * a text clip (`Tr` 4-7) makes a mask at `ET` like a clipping path does, so
//!   many nested `q` levels each ending a text object in a clipping mode must not
//!   hold one page-sized mask each;
//! * a Form XObject runs on a clip stack of its own, so nesting forms must not
//!   give each form a fresh allowance (the cap is over the whole render).
//!   A form that invokes itself is in its own file: it can abort the process.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::render_separation;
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

/// The counters are process-wide: each test holds this for its whole body.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// One page whose content is `content`; `/F1` is Helvetica and `/Fm0`, `/Fm1`
/// are the forms given (object 6 and 7), each able to see both.
fn page(content: &str, form0: &str, form1: &str) -> Vec<u8> {
    let res = "/Resources << /Font << /F1 5 0 R >> /XObject << /Fm0 6 0 R /Fm1 7 0 R >> >>";
    let form =
        |c: &str| stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 612 792] {res}"), c);
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R {res} >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", content)),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (6, 0, form(form0)),
        (7, 0, form(form1)),
    ])
}

fn skipped(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect()
}

fn peak_while_rendering(doc: &PdfDocument) -> usize {
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    render_separation(doc, 0, "Black", 72).expect("renders");
    PEAK.load(Ordering::Relaxed) - before
}

const BOUND: usize = 160 * 1024 * 1024;

#[test]
fn test_nested_text_clips_hold_bounded_memory_and_are_reported() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Each level ends a text object in clip mode 7, so each makes a mask.
    let depth = 600;
    let levels: String = (0..depth)
        .map(|i| format!("q BT /F1 300 Tf 7 Tr {} {} Td (A) Tj ET\n", 10 + i % 7, 10 + i % 5))
        .collect();
    let content = format!("{levels}0 0 0 1 k 0 0 612 792 re f\n{}", "Q\n".repeat(depth));
    let doc = PdfDocument::from_bytes(page(&content, "", "")).expect("open");
    let grew = peak_while_rendering(&doc);
    assert!(grew < BOUND, "text clips held {grew} bytes at once");
    assert!(
        skipped(&doc)
            .iter()
            .any(|m| m.contains("clipping path nested")),
        "the clips past the cap are reported: {:?}",
        skipped(&doc)
    );
}

#[test]
fn test_nested_forms_share_one_cap_over_the_whole_render() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Form 0 nests 200 clips and calls form 1, which nests 200 more and calls
    // the page's third form... three frames of 200 levels: 600 in all, each
    // frame under the cap on its own.
    let nest = |n: usize, tail: &str| {
        let levels: String = (0..n)
            .map(|i| format!("q {} {} 400 400 re W n\n", i % 100, i % 100))
            .collect();
        format!("{levels}{tail}\n{}", "Q\n".repeat(n))
    };
    let form1 = nest(200, "0 0 0 1 k 0 0 612 792 re f");
    let form0 = nest(200, "/Fm1 Do");
    let content = nest(200, "/Fm0 Do");
    let doc = PdfDocument::from_bytes(page(&content, &form0, &form1)).expect("open");
    let grew = peak_while_rendering(&doc);
    assert!(grew < BOUND, "three frames of clips held {grew} bytes at once");
}
