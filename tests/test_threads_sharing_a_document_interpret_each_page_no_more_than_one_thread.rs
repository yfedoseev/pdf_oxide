//! Threads sharing one document interpret its pages' content no more often
//! than one thread reading the same pages does.
//!
//! A page's runs, once read, are kept for the page's other readers; under
//! several threads the keep was charged to the document's cache budget and
//! the budget, permanently exceeded, evicted the kept runs, so a page asked
//! for by one thread after another had read it was interpreted again. Eight
//! threads then did more work in all than one, and ran slower than four.
//!
//! A count, not a time: the same pages read once serially and once by eight
//! threads over a shared document; the second may interpret no more content.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;
use std::sync::Arc;

const PAGES: usize = 16;
const THREADS: usize = 8;

/// `PAGES` pages of forty lines each.
fn document() -> Vec<u8> {
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    let mut kids = String::new();
    for p in 0..PAGES {
        let (page_id, content_id) = (4 + 2 * p as u32, 5 + 2 * p as u32);
        kids.push_str(&format!("{page_id} 0 R "));
        let content: String = (0..40)
            .map(|l| {
                format!(
                    "BT /F1 10 Tf 72 {} Td (page {p} line {l} of shared words) Tj ET\n",
                    740 - 16 * l
                )
            })
            .collect();
        objects.push((
            page_id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            )
            .into_bytes(),
        ));
        objects.push((content_id, 0, common::stream_body("", content.as_bytes())));
    }
    objects.push((2, 0, format!("<< /Type /Pages /Kids [{kids}] /Count {PAGES} >>").into_bytes()));
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_eight_threads_interpret_a_document_s_pages_no_more_than_one_thread() {
    let serial = PdfDocument::from_bytes(document()).expect("open");
    for p in 0..PAGES {
        serial.extract_text(p).expect("text");
    }
    let serial_count = serial.content_interpretation_count();

    let shared = Arc::new(PdfDocument::from_bytes(document()).expect("open"));
    let barrier = Arc::new(std::sync::Barrier::new(THREADS));
    let workers: Vec<_> = (0..THREADS)
        .map(|t| {
            let (doc, barrier) = (Arc::clone(&shared), Arc::clone(&barrier));
            std::thread::spawn(move || {
                barrier.wait();
                for p in (t..PAGES).step_by(THREADS) {
                    let text = doc.extract_text(p).expect("text");
                    assert!(text.contains(&format!("page {p} line 39")), "{text:.200}");
                }
            })
        })
        .collect();
    for w in workers {
        w.join().expect("worker");
    }
    let shared_count = shared.content_interpretation_count();
    assert!(
        shared_count <= serial_count,
        "{THREADS} threads interpreted page content {shared_count} times, one thread {serial_count}"
    );
}
