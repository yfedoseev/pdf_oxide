//! A long content stream whose lines run off the page is read in memory near
//! its own size.
//!
//! One content stream that sets a line and moves down with `T*` (ISO
//! 32000-1:2008 §9.4.2) for tens of thousands of lines draws almost all of
//! them below the page. Their glyphs were all kept through the walk: the
//! reported file, a 15.6 MB stream of such lines, peaked at 2.19 GB, about
//! 140 times the stream. The work is measured, not timed: the peak heap,
//! with a counting allocator. This file is its own test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use pdf_oxide::PdfDocument;

/// One page of `content` in Helvetica (F1), built here so the test runs on
/// any release.
fn one_page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = pdf.len();
    pdf.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
    for o in offsets {
        pdf.extend(format!("{o:010} 00000 n \n").bytes());
    }
    pdf.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .bytes(),
    );
    pdf
}

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const LINES: usize = 20_000;

#[test]
fn test_twenty_thousand_lines_mostly_below_the_page_are_read_in_memory_near_the_stream_s_size() {
    let mut content = String::from("BT /F1 8 Tf 20 180 Td 9 TL\n");
    for _ in 0..LINES {
        content.push_str("(the quick brown fox jumps over the lazy dog) Tj T*\n");
    }
    content.push_str("ET\n");
    let stream_bytes = content.len();
    let bytes = one_page(&content);
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let text = doc.extract_text(0).expect("text");
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(base);
    assert!(text.contains("the quick brown fox"), "the lines on the page are read");
    // The budget the defect was reported against: 9 MB, plus 25 times the
    // stream (a page holds the runs it draws, each larger than its bytes).
    let bound = 9 * 1024 * 1024 + 25 * stream_bytes;
    assert!(
        peak <= bound,
        "{peak} bytes at peak for a {stream_bytes}-byte stream (bound {bound})"
    );
}
