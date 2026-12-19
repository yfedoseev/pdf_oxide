//! A classic cross-reference table is read from its own bytes: opening a
//! document whose table holds a million entries takes about the table's
//! bytes plus the parsed entries, not a copy of the table as characters and
//! a string per line.
//!
//! ISO 32000-1:2008 §7.5.4: every entry of a cross-reference section is
//! exactly 20 bytes, its offset, generation and `n`/`f` keyword, so each can
//! be read where it lies. The document here has three objects and a single
//! subsection of 1,000,000 entries, the rest free: a 20 MB table. The most
//! bytes held while the document is opened are recorded, over what was held
//! before, and may be the table's bytes twice over (its text and its lines)
//! plus the parsed entries; a copy of the section as `char`s alone is four
//! times its size.
//!
//! One test in this file: the allocator below counts the whole process.

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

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
    /// A block grown or shrunk in place counts as its new size only: the
    /// system allocator moves a large block's pages rather than holding the
    /// old block and the new one at once.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, size) };
        if !p.is_null() {
            if size >= layout.size() {
                let now =
                    HELD.fetch_add(size - layout.size(), Ordering::Relaxed) + size - layout.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                HELD.fetch_sub(layout.size() - size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: Peak = Peak;

const ENTRIES: usize = 1_000_000;

/// A three-object document whose one cross-reference subsection lists
/// `ENTRIES` objects, all but the first four free.
fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.reserve(ENTRIES * 20 + 200);
    out.extend_from_slice(format!("xref\n0 {ENTRIES}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    for _ in 4..ENTRIES {
        out.extend_from_slice(b"0000000000 00001 f \n");
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {ENTRIES} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

#[test]
fn test_a_million_entry_xref_table_opens_in_about_its_own_size() {
    let bytes = pdf();
    let section = ENTRIES * 20;
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    let grown = PEAK.load(Ordering::Relaxed) - before;
    // The parsed entries: a hash map of a million (number, entry) pairs, its
    // buckets rounded up to a power of two past 8/7 of the count, a control
    // byte each.
    let pair = std::mem::size_of::<(u32, pdf_oxide::xref::XRefEntry)>();
    let entries = (ENTRIES * 8 / 7).next_power_of_two() * (pair + 1);
    eprintln!(
        "open grew the heap by {} MB for a {} MB table and {} MB of parsed entries",
        grown >> 20,
        section >> 20,
        entries >> 20
    );
    // Reading the table may hold its bytes, a list of its lines (smaller
    // than the bytes) and the entries, not a copy of it as characters (four
    // bytes each) and a string per line.
    assert!(
        grown <= 2 * section + entries,
        "opening grew the heap by {} MB for a {} MB cross-reference table and {} MB of \
         entries: the table is copied as characters and lines before it is read",
        grown >> 20,
        section >> 20,
        entries >> 20
    );
}
