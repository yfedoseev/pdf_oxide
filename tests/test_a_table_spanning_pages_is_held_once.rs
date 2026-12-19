//! A tagged table with content on many pages is held once, not once per
//! page: converting every page of a document twice as long costs about twice
//! the memory, not four times.
//!
//! ISO 32000-1:2008 §14.7.2: a structure element's `/Pg` names the page its
//! content is on, so one `Table` element whose rows carry `/Pg` of different
//! pages has content on all of them. The per-page index of tables kept a
//! deep copy of the whole table under every one of those pages.
//!
//! One test in this file: the allocator below counts the whole process.

use pdf_oxide::converters::ConversionOptions;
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

/// A tagged document of `pages` pages and one table whose row on each page
/// holds `cells` marked cells.
fn long_table(pages: usize, cells: usize) -> Vec<u8> {
    // Objects: 1 catalog, 2 pages, 3 font, 4 tree root, 5 table; then per
    // page its page, content, row and cells.
    let per_page = 3 + cells;
    let page_obj = |p: usize| 6 + p * per_page;
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 4 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {pages} >>",
            (0..pages)
                .map(|p| format!("{} 0 R", page_obj(p)))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /StructTreeRoot /K 5 0 R >>".to_string(),
        format!(
            "<< /Type /StructElem /S /Table /P 4 0 R /K [{}] >>",
            (0..pages)
                .map(|p| format!("{} 0 R", page_obj(p) + 2))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    ];
    for p in 0..pages {
        let content: String = (0..cells)
            .map(|c| {
                format!(
                    "/TD << /MCID {c} >> BDC BT /F1 10 Tf {} 700 Td (r{p}c{c}) Tj ET EMC\n",
                    72 + 90 * c
                )
            })
            .collect();
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R /StructParents {p} >>",
            page_obj(p) + 1
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}endstream", content.len()));
        objects.push(format!(
            "<< /Type /StructElem /S /TR /P 5 0 R /Pg {} 0 R /K [{}] >>",
            page_obj(p),
            (0..cells)
                .map(|c| format!("{} 0 R", page_obj(p) + 3 + c))
                .collect::<Vec<_>>()
                .join(" ")
        ));
        for c in 0..cells {
            objects.push(format!(
                "<< /Type /StructElem /S /TD /P {} 0 R /Pg {} 0 R /K {c} >>",
                page_obj(p) + 2,
                page_obj(p)
            ));
        }
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend(format!("xref\n0 {n}\n0000000000 65535 f \n").bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").bytes());
    out
}

/// The peak memory, above what was live before, of converting every page
/// to Markdown: the structured converters look up each page's tables in the
/// document's index of `Table` elements.
fn peak_reading_every_page(pages: usize) -> (usize, String) {
    let doc = PdfDocument::from_bytes(long_table(pages, 4)).expect("open");
    let options = ConversionOptions::default();
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let mut last = String::new();
    for i in 0..pages {
        last = doc.to_markdown(i, &options).expect("markdown");
    }
    (PEAK.load(Ordering::Relaxed) - base, last)
}

#[test]
fn test_reading_a_long_table_costs_memory_in_proportion_to_its_length() {
    let (small, last_small) = peak_reading_every_page(200);
    let (large, last_large) = peak_reading_every_page(400);
    // The text is read as before: the last page's row, its four cells.
    for c in 0..4 {
        assert!(last_small.contains(&format!("r199c{c}")), "{last_small}");
        assert!(last_large.contains(&format!("r399c{c}")), "{last_large}");
    }
    // Twice the pages: about twice the memory when each table is held once,
    // about four times when it is copied under every page.
    let ratio = large as f64 / small.max(1) as f64;
    assert!(
        ratio < 2.8,
        "peak {small} B at 200 pages, {large} B at 400: {ratio:.2}x for twice the pages"
    );
    // Held once, 400 pages of four cells take a few MiB; copied under every
    // page, the table alone takes well over a hundred.
    assert!(large < 40 << 20, "peak {large} B at 400 pages");
}
