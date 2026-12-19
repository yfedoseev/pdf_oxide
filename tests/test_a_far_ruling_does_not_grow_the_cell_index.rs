//! A ruled table whose one ruling is drawn far from the rest costs no more
//! memory to read than the same table drawn compactly.
//!
//! The text assembly finds the table cells near each span through an index of
//! the cells by band of height. A cell was listed in every band its box
//! crosses, so a ruling at y = 1e8, which still joins the table's grid,
//! stretched a cell across millions of bands and the index across hundreds of
//! megabytes, however little the page drew. Coordinates are only bounded by
//! the implementation limits of ISO 32000-1:2008 Annex C, so a small file can
//! place a ruling there.
//!
//! One test in this file: the allocator below counts the whole process.

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// An untagged page with a ruled table of `columns` columns and two rows:
/// rules at y = 100, 200 and `top`, a word in each cell, and `extra` words
/// drawn at given heights.
fn ruled_table(columns: usize, top: f64, extra: &[(f64, &str)]) -> Vec<u8> {
    let xs: Vec<f64> = (0..=columns).map(|c| 72.0 + 120.0 * c as f64).collect();
    let mut content = String::from("0.5 w\n");
    for y in [100.0, 200.0, top] {
        content.push_str(&format!("{} {y} m {} {y} l S\n", xs[0], xs[columns]));
    }
    for x in &xs {
        content.push_str(&format!("{x} 100 m {x} {top} l S\n"));
    }
    for c in 0..columns {
        for (row, y) in [(0, 150.0), (1, 250.0)] {
            content
                .push_str(&format!("BT /F1 10 Tf {} {y} Td (cell{row}{c}) Tj ET\n", xs[c] + 10.0));
        }
    }
    for (y, word) in extra {
        content.push_str(&format!("BT /F1 10 Tf {} {y} Td ({word}) Tj ET\n", xs[0] + 10.0));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
            xs[columns] + 72.0,
            top + 100.0
        ),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(b"xref\n0 6\n0000000000 65535 f \n");
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").bytes());
    out
}

/// The page's text and the peak memory, above what was live before, of
/// reading it.
fn read(bytes: Vec<u8>) -> (String, usize) {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let text = doc.extract_text(0).expect("text");
    (text, PEAK.load(Ordering::Relaxed) - base)
}

fn words(text: &str) -> Vec<String> {
    let mut w: Vec<String> = text.split_whitespace().map(str::to_string).collect();
    w.sort();
    w
}

#[test]
fn test_a_ruling_far_from_its_table_costs_no_more_than_a_near_one() {
    const LIMIT: usize = 32 << 20;
    for columns in [2, 4] {
        let (near, near_peak) = read(ruled_table(columns, 300.0, &[]));
        // A ruling at 1e8: the same cells and words, read in the same order.
        let (far, far_peak) = read(ruled_table(columns, 1.0e8, &[]));
        assert_eq!(far, near, "{columns} columns: the far table reads as the near one");
        assert!(
            far_peak < LIMIT,
            "{columns} columns: {far_peak} B for one far ruling, {near_peak} B for a near one"
        );
    }
    // Four columns, a ruling at 2e8 and a word beside it, so a span's own
    // band window reaches the far cell.
    let (beside, beside_peak) = read(ruled_table(4, 2.0e8, &[(2.0e8 - 50.0, "beside")]));
    assert!(beside_peak < LIMIT, "{beside_peak} B with a word beside a far ruling");
    assert!(words(&beside).contains(&"beside".to_string()), "{beside:?}");
}
