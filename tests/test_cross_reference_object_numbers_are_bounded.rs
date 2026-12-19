//! A cross-reference stream that indexes object numbers past the indirect
//! object limit is refused, loudly, before its entries are held in memory.
//!
//! Input: a three-object document whose only cross-reference section is a
//! Flate-compressed cross-reference stream (`/W [1 4 0]`). Its `/Index` lists
//! the five real objects and then a subsection of 1.8 million entries starting
//! at object 8,388,000, so most of them are numbered past 8,388,607. The
//! compressed stream is a few kilobytes; the decoded entries are 9 MB.
//!
//! Expected: opening the file either fails with an error or opens it by
//! another route (reconstruction) and reports a structured warning — and in
//! either case the 1.8 million out-of-range entries are not inserted into the
//! table. Holding them takes tens of megabytes here, and since the entry
//! count is bounded only by the decoded size, a 256 MiB decode of one-byte
//! entries reaches gigabytes.
//!
//! ISO 32000-1:2008 Annex C.2, Table C.1: 8,388,607 indirect objects is the
//! architectural limit, and Annex C.1: "If a conforming reader encounters a
//! PDF construct that exceeds one of these limits … an error occurs."
//! §7.5.8.2 (Table 17, `/Index`, `/Size`) defines the subsections.

mod common;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// The system allocator, recording the most bytes held at once.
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

/// First object number of the oversized subsection, just under the limit.
const FIRST: u32 = 8_388_000;
/// Entries in the oversized subsection, all free.
const COUNT: u32 = 1_800_000;

/// One `/W [1 4 0]` entry: the type, then a four-byte offset.
fn entry(kind: u8, offset: usize) -> [u8; 5] {
    let o = u32::try_from(offset).expect("small file").to_be_bytes();
    [kind, o[0], o[1], o[2], o[3]]
}

fn file() -> Vec<u8> {
    let mut out = b"%PDF-1.5\n".to_vec();
    let mut offsets = Vec::new();
    for body in [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
    ] {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", offsets.len()).as_bytes());
    }
    let xref_at = out.len();

    let mut entries = Vec::with_capacity((5 + COUNT as usize) * 5);
    entries.extend_from_slice(&entry(0, 0));
    for off in &offsets {
        entries.extend_from_slice(&entry(1, *off));
    }
    entries.extend_from_slice(&entry(1, xref_at));
    entries.resize(entries.len() + COUNT as usize * 5, 0);
    let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
    z.write_all(&entries).expect("compress");
    drop(entries);
    let data = z.finish().expect("compress");

    out.extend_from_slice(
        format!(
            "4 0 obj\n<< /Type /XRef /Size {} /W [1 4 0] /Index [0 5 {FIRST} {COUNT}] \
             /Root 1 0 R /Filter /FlateDecode /Length {} >>\nstream\n",
            FIRST + COUNT,
            data.len()
        )
        .as_bytes(),
    );
    out.extend_from_slice(&data);
    out.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{xref_at}\n%%EOF\n").as_bytes());
    out
}

#[test]
fn test_a_cross_reference_section_past_the_object_number_limit_is_refused() {
    let bytes = file();
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let start = common::cost::thread_cpu();
    let opened = PdfDocument::from_bytes(bytes);
    let took = common::cost::thread_cpu().saturating_sub(start);
    let grew = PEAK.load(Ordering::Relaxed).saturating_sub(before);

    assert!(
        grew < 32 * 1024 * 1024,
        "opening held {grew} bytes at once: the {COUNT} entries numbered up to {} \
         were built although the limit is 8,388,607",
        FIRST + COUNT - 1
    );
    assert!(took < Duration::from_secs(10), "opening took {took:?}");

    if let Ok(doc) = opened {
        let warnings = doc.structured_warnings();
        assert!(
            warnings.iter().any(|w| {
                matches!(w.category, WarningCategory::XrefRecovery | WarningCategory::SpecViolation)
                    || w.message.contains("object number")
                    || w.message.contains("8388607")
                    || w.message.contains("8,388,607")
            }),
            "object numbers past the limit were accepted without a report: {warnings:?}"
        );
    }
}
