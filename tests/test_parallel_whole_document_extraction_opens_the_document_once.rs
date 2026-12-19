//! Parallel whole-document extraction opens the document once.
//!
//! `extract_all_text` reads the pages on a thread pool from one shared
//! document, so the document-wide work (the cross-reference table, the page
//! tree, the running-artifact pass) is done once. A version that opened the
//! file per worker or per batch would read the same text, so the opens are
//! counted, across every thread. This test is alone in its binary: the count
//! is the process's.

#![cfg(all(feature = "test-support", feature = "parallel"))]

mod common;

use pdf_oxide::parallel::ParallelExtractor;

#[test]
fn test_extracting_every_page_on_four_threads_opens_the_document_once() {
    let pages = 12;
    let first = 10u32;
    let kids: String = (0..pages as u32)
        .map(|p| format!("{} 0 R ", first + 2 * p))
        .collect();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>").into_bytes()),
        (3, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    for p in 0..pages as u32 {
        let id = first + 2 * p;
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 3 0 R >> >> >>",
                id + 1
            )
            .into_bytes(),
        ));
        let content = format!("BT /F1 12 Tf 72 700 Td (Page number {}) Tj ET", p + 1);
        objects.push((id + 1, 0, common::stream_body("", content.as_bytes())));
    }
    let bytes = common::build_pdf_from_objects(&objects);
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("pages.pdf");
    std::fs::write(&path, bytes).expect("write");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("pool");
    let options = pdf_oxide::converters::ConversionOptions::default();
    let reads: [(&str, &(dyn Fn() -> pdf_oxide::Result<Vec<String>> + Sync)); 4] = [
        ("ParallelExtractor::extract_all_text", &|| {
            ParallelExtractor::extract_all_text(&path)
        }),
        ("ParallelExtractor::extract_all_markdown", &|| {
            ParallelExtractor::extract_all_markdown(&path, &options)
        }),
        ("extract_all_text_parallel", &|| {
            pdf_oxide::parallel::extract_all_text_parallel(&path)
        }),
        ("extract_all_markdown_parallel", &|| {
            pdf_oxide::parallel::extract_all_markdown_parallel(&path, &options)
        }),
    ];
    for (name, read) in reads {
        let before = pdf_oxide::work::document_opens();
        let text = pool.install(read).expect("read");
        let opens = pdf_oxide::work::document_opens() - before;
        assert_eq!(text.len(), pages, "{name}");
        assert!(text[pages - 1].contains("Page number 12"), "{name}: {:?}", text[pages - 1]);
        assert_eq!(
            opens, 1,
            "{name}: the document was opened {opens} times for {pages} pages on 4 threads"
        );
    }
}
