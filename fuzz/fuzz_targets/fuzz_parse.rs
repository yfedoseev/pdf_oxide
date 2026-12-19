#![no_main]

mod provider;

use libfuzzer_sys::fuzz_target;
use pdf_oxide::extractors::page_labels::PageLabelExtractor;
use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::PdfDocument;

/// Pages walked per input. `/Count` is attacker-controlled, and each page is
/// decoded lazily, so a cap keeps one input from becoming a timeout.
const MAX_PAGES: usize = 16;

// Feed arbitrary bytes to the in-memory parse entry point, then walk what a
// reader of the parsed document reaches: every page's text, spans, images,
// paths and annotations — pages after the first are loaded lazily, so their
// streams, fonts and CMaps are decoded only when asked for — and the
// document-level trees: outline, structure tree, page labels, XMP, optional
// content, viewer settings. The contract under test is robustness: no input
// may panic, overflow, or hang — malformed PDFs must surface as `Err`.
fuzz_target!(init: provider::install(), |data: &[u8]| {
    let Ok(doc) = PdfDocument::from_bytes(data.to_vec()) else {
        return;
    };

    let pages = doc.page_count().unwrap_or(0).min(MAX_PAGES);
    for page in 0..pages {
        let first = doc.extract_text(page);

        // A second oracle beside the panic one: the same bytes must extract to
        // the same text. A panic-only oracle cannot see a plausible wrong
        // answer, and this cannot either — but it sees an *unstable* one, which
        // is how iteration over an unordered collection inside a single call
        // shows itself.
        let second = doc.extract_text(page);
        match (first, second) {
            (Ok(a), Ok(b)) => assert!(
                a == b,
                "the same document extracted different text on two calls"
            ),
            (Err(_), Err(_)) => {},
            (a, b) => panic!(
                "extraction succeeded once and failed once: {} then {}",
                if a.is_ok() { "ok" } else { "err" },
                if b.is_ok() { "ok" } else { "err" }
            ),
        }

        let _ = doc.extract_spans(page);
        let _ = doc.extract_images(page);
        let _ = doc.extract_paths(page);
        let _ = doc.get_annotations(page);
    }

    let _ = doc.get_outline();
    let _ = doc.structure_tree();
    let _ = PageLabelExtractor::extract(&doc);
    let _ = XmpExtractor::extract(&doc);
    let _ = doc.optional_content();
    let _ = doc.viewer_settings();
});
