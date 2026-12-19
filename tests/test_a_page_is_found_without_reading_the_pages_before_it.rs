//! Finding a page, or counting a document's pages, does work that does not
//! grow with the number of pages before it or with how often it is asked.
//!
//! Looking up page i walked the root's `/Kids` from the first and loaded every
//! earlier page dictionary to read its type (§7.7.3.2), so reading each page's
//! rotation in turn loaded the first pages again and again; and the page
//! count was confirmed against the root's kids on every call. With large page
//! dictionaries stored in one object stream, the repeated loads went past the
//! object cache and the document took minutes to read. Counted with the
//! library's deterministic work counts, never with time.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

/// A document of `pages` pages under one flat root, each page dictionary
/// carrying `viewports` viewport dictionaries (`/VP`, Table 260), as CAD
/// exports write them.
fn document(pages: usize, viewports: usize) -> PdfDocument {
    let first = 10u32;
    let kids: Vec<String> = (0..pages)
        .map(|k| format!("{} 0 R", first + 2 * k as u32))
        .collect();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            format!("<< /Type /Pages /Kids [{}] /Count {pages} >>", kids.join(" ")).into_bytes(),
        ),
        (3, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    let vp: String = (0..viewports)
        .map(|k| {
            format!(
                "<< /Type /Viewport /BBox [{k} {k} {} {}] /Measure << /Type /Measure /Subtype /RL \
                 /R (1 in = 1 ft) >> >> ",
                k + 10,
                k + 10
            )
        })
        .collect();
    for k in 0..pages as u32 {
        let id = first + 2 * k;
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate {} \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R /VP [{vp}] >>",
                (k % 4) * 90,
                id + 1
            )
            .into_bytes(),
        ));
        objects.push((id + 1, 0, common::stream_body("", b"BT /F1 24 Tf 72 720 Td (Hello) Tj ET")));
    }
    PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
}

/// The page-tree node loads reading the rotation of every page in turn.
fn loads_reading_every_rotation(pages: usize) -> usize {
    let doc = document(pages, 20);
    let _ = doc.page_count().expect("count");
    work::reset();
    for i in 0..pages {
        let _ = doc.get_page_rotation(i).expect("rotation");
    }
    work::count(Work::PageTreeNodeLoads)
}

#[test]
fn test_reading_every_page_s_rotation_does_not_load_the_pages_before_each() {
    // Each page may cost its own load, its ancestors' and one walk of the
    // tree for the document; not a walk from the first page for every page.
    for pages in [16, 64] {
        let loads = loads_reading_every_rotation(pages);
        assert!(
            loads <= 3 * pages + 8,
            "the rotations of {pages} pages loaded {loads} page-tree nodes"
        );
    }
}

#[test]
fn test_counting_the_pages_reads_the_tree_once() {
    let doc = document(64, 20);
    work::reset();
    for _ in 0..10 {
        assert_eq!(doc.page_count().expect("count"), 64);
    }
    let loads = work::count(Work::PageTreeNodeLoads);
    assert!(loads <= 64 + 4, "ten page counts loaded {loads} page-tree nodes");
}

/// A page whose `/Parent` names a node that does not hold it (object 4,
/// with its own `/MediaBox`); the tree's root gives the page its media box.
fn document_with_a_wrong_parent() -> PdfDocument {
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 300 400] >>".to_vec(),
        ),
        (3, 0, b"<< /Type /Page /Parent 4 0 R >>".to_vec()),
        (4, 0, b"<< /Type /Pages /Kids [] /Count 0 /MediaBox [0 0 999 999] >>".to_vec()),
    ];
    PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
}

#[test]
fn test_a_page_inherits_from_the_tree_that_holds_it_not_from_a_parent_it_names_wrongly() {
    let doc = document_with_a_wrong_parent();
    let page = doc.get_page(0).expect("page");
    let media = page.as_dict().and_then(|d| d.get("MediaBox")).cloned();
    assert_eq!(
        format!("{media:?}"),
        format!(
            "{:?}",
            Some(pdf_oxide::object::Object::Array(vec![
                pdf_oxide::object::Object::Integer(0),
                pdf_oxide::object::Object::Integer(0),
                pdf_oxide::object::Object::Integer(300),
                pdf_oxide::object::Object::Integer(400),
            ]))
        ),
        "the page took its media box from a node that does not hold it"
    );
}

fn media_box(doc: &PdfDocument, page: usize) -> String {
    let page = doc.get_page(page).expect("page");
    format!("{:?}", page.as_dict().and_then(|d| d.get("MediaBox")).cloned())
}

/// Node 4 holds the page and names node 5 (not the root) as its parent.
#[test]
fn test_a_page_under_a_node_naming_a_wrong_parent_inherits_from_the_tree_that_holds_it() {
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 300 400] >>".to_vec(),
        ),
        (3, 0, b"<< /Type /Page /Parent 4 0 R >>".to_vec()),
        (4, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Parent 5 0 R >>".to_vec()),
        (
            5,
            0,
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 999 999] >>".to_vec(),
        ),
    ];
    let doc = PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open");
    assert!(media_box(&doc, 0).contains("300"), "{}", media_box(&doc, 0));
}

/// The page is listed under node 4 (its /Parent) and under node 5; at
/// index 1 it is the page under node 5 and takes node 5's media box.
#[test]
fn test_a_page_listed_twice_inherits_at_each_place_from_the_node_that_lists_it_there() {
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [4 0 R 5 0 R] /Count 2 >>".to_vec()),
        (3, 0, b"<< /Type /Page /Parent 4 0 R >>".to_vec()),
        (
            4,
            0,
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Parent 2 0 R /MediaBox [0 0 300 400] >>"
                .to_vec(),
        ),
        (
            5,
            0,
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Parent 2 0 R /MediaBox [0 0 500 600] >>"
                .to_vec(),
        ),
    ];
    let pdf = common::build_pdf_from_objects(&objects);
    let first = PdfDocument::from_bytes(pdf.clone()).expect("open");
    let walked = PdfDocument::from_bytes(pdf).expect("open");
    // One document reads index 1 first; the other after more than 64 reads
    // would have made it walk the tree: the answer is the same.
    let direct = media_box(&first, 1);
    let _ = walked.page_count();
    for _ in 0..70 {
        let _ = walked.get_page(0);
    }
    assert_eq!(direct, media_box(&walked, 1));
}

/// The page-tree node loads reading page `index` of a fresh document.
fn loads_reading_one_page(pages: usize, index: usize) -> usize {
    let doc = document(pages, 20);
    work::reset();
    let _ = doc.get_page_rotation(index).expect("rotation");
    work::count(Work::PageTreeNodeLoads)
}

#[test]
fn test_reading_the_first_page_loads_as_much_in_a_long_document_as_in_a_short_one() {
    let short = loads_reading_one_page(16, 0);
    let long = loads_reading_one_page(128, 0);
    assert_eq!(short, long, "the first page loaded {short} nodes of 16 pages, {long} of 128");
}

#[test]
fn test_reading_a_late_page_loads_the_pages_before_it_once() {
    for pages in [16, 128] {
        let loads = loads_reading_one_page(pages, pages - 1);
        assert!(loads <= pages + 4, "page {} of {pages} loaded {loads} nodes", pages - 1);
    }
}

/// Node 4 is listed by both 2's kids 5 and 6; it names 5 as its parent. At
/// index 1 the page is reached through 6 and takes 6's media box.
#[test]
fn test_a_node_listed_by_two_parents_inherits_at_each_place_through_the_one_that_lists_it() {
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [5 0 R 6 0 R] /Count 2 >>".to_vec()),
        (3, 0, b"<< /Type /Page /Parent 4 0 R >>".to_vec()),
        (4, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Parent 5 0 R >>".to_vec()),
        (
            5,
            0,
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 /Parent 2 0 R /MediaBox [0 0 300 400] >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 /Parent 2 0 R /MediaBox [0 0 500 600] >>"
                .to_vec(),
        ),
    ];
    let doc = PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open");
    let second = media_box(&doc, 1);
    assert!(
        second.contains("500"),
        "the page at index 1 inherited through the wrong node: {second}"
    );
}

#[test]
fn test_pages_read_from_several_threads_at_once_are_the_pages_read_one_by_one() {
    let pages = 64;
    let alone = document(pages, 2);
    let expected: Vec<i32> = (0..pages)
        .map(|i| alone.get_page_rotation(i).expect("rotation"))
        .collect();
    let shared = std::sync::Arc::new(document(pages, 2));
    let handles: Vec<_> = (0..8)
        .map(|t| {
            let doc = std::sync::Arc::clone(&shared);
            std::thread::spawn(move || {
                (0..pages)
                    .map(|k| {
                        let i = (k + t * 8) % pages;
                        (i, doc.get_page_rotation(i).expect("rotation"))
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    for h in handles {
        for (i, rotation) in h.join().expect("thread") {
            assert_eq!(rotation, expected[i], "page {i}");
        }
    }
}
