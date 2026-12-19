//! A page index names one page, however it is asked for.
//!
//! `get_page` answers from two page-tree walks: a per-page descent that skips
//! a `/Pages` subtree by its `/Count`, and a bulk walk run once enough pages
//! have been asked for, which counted only the leaves it reached. Where a kid
//! does not load, the two disagreed — the per-page descent duplicated the next
//! subtree's first pages into the gap and the bulk walk shifted every later
//! page down — and the bulk walk overwrote what the other had already served.
//! So page 5 depended on whether page 70 had been read first, and on threads,
//! on which walk finished last.
//!
//! One numbering answers both: a subtree occupies the `/Count` indices it
//! claims (§7.7.3.2 Table 29, `/Count`: "The number of leaf nodes (page
//! objects) that are descendants of this node within the page tree"), and a
//! kid that does not load leaves its slot empty rather than shifting its
//! neighbours.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pages in the second, well-formed subtree — enough that reading them all
/// runs the bulk walk.
const SECOND: usize = 100;
/// `/Count` of the first subtree, which holds one fewer page than it claims.
const FIRST: usize = 4;
const TOTAL: usize = FIRST + SECOND;

/// Root → [A, B]. A claims `/Count 4` over kids `[P0, P1, <missing>, P2]`; B
/// holds `SECOND` pages. Every page shows `Page <label>`.
fn document() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let first_page = 6;
    let page_ids: Vec<usize> = (0..(FIRST - 1 + SECOND))
        .map(|k| first_page + 2 * k)
        .collect();
    let mut off = vec![0usize; first_page + 2 * page_ids.len() + 1];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(
        &mut buf,
        &mut off,
        2,
        &format!("<< /Type /Pages /Kids [3 0 R 4 0 R] /Count {TOTAL} >>"),
    );
    let a_kids = format!("{} 0 R {} 0 R 9999 0 R {} 0 R", page_ids[0], page_ids[1], page_ids[2]);
    obj(
        &mut buf,
        &mut off,
        3,
        &format!("<< /Type /Pages /Parent 2 0 R /Kids [{a_kids}] /Count {FIRST} >>"),
    );
    let b_kids: Vec<String> = page_ids[3..].iter().map(|id| format!("{id} 0 R")).collect();
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Type /Pages /Parent 2 0 R /Kids [{}] /Count {SECOND} >>", b_kids.join(" ")),
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    for (k, &id) in page_ids.iter().enumerate() {
        let parent = if k < FIRST - 1 { 3 } else { 4 };
        obj(
            &mut buf,
            &mut off,
            id,
            &format!(
                "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 300 300] \
                 /Resources << /Font << /F1 5 0 R >> >> /Contents {} 0 R >>",
                id + 1
            ),
        );
        stream(
            &mut buf,
            &mut off,
            id + 1,
            format!("BT /F1 12 Tf 20 150 Td (Page L{k}) Tj ET").as_bytes(),
        );
    }
    write_xref(&mut buf, &off);
    buf
}

/// What each index resolves to, identified by its `/Contents` reference.
fn contents_of(doc: &PdfDocument, i: usize) -> String {
    match doc.get_page(i) {
        Ok(page) => format!("{:?}", page.as_dict().and_then(|d| d.get("Contents"))),
        Err(e) => format!("error: {e}"),
    }
}

fn in_order() -> Vec<String> {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    (0..TOTAL).map(|i| contents_of(&doc, i)).collect()
}

#[test]
fn test_page_index_does_not_depend_on_what_was_read_first() {
    let forward = in_order();
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let mut backward = vec![String::new(); TOTAL];
    for i in (0..TOTAL).rev() {
        backward[i] = contents_of(&doc, i);
    }
    let differ: Vec<usize> = (0..TOTAL).filter(|&i| forward[i] != backward[i]).collect();
    assert!(differ.is_empty(), "indices answered differently: {differ:?}");
}

#[test]
fn test_page_index_does_not_depend_on_threads() {
    let serial = in_order();
    for round in 0..8 {
        let doc = PdfDocument::from_bytes(document()).expect("open");
        let next = AtomicUsize::new(0);
        let read: Vec<(usize, String)> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= TOTAL {
                                break out;
                            }
                            out.push((i, contents_of(&doc, i)));
                        }
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("worker"))
                .collect()
        });
        let differ: Vec<usize> = read
            .iter()
            .filter(|(i, c)| *c != serial[*i])
            .map(|(i, _)| *i)
            .collect();
        assert!(differ.is_empty(), "round {round}: {differ:?}");
    }
}

#[test]
fn test_second_subtree_starts_where_the_first_subtree_says_it_ends() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    for i in [FIRST, FIRST + 1, TOTAL - 1] {
        let text = doc.extract_text(i).expect("page");
        let label = format!("Page L{}", i - 1);
        assert!(text.contains(&label), "index {i}: {text:?}, want {label}");
    }
}
