//! Extracting page *n* costs the same whatever *n* is.
//!
//! `isartor-6-1-12-t01-fail-a.pdf` — veraPDF Isartor, PDF/A-1b clause 6.1.12
//! *Implementation Limits* — is one `/Pages` node with a **flat 10,000-entry
//! `/Kids` array** and no intermediate nodes. Extracting every page took
//! **4.15 s** on v0.3.78 and **62.45 s** on this release, for byte-identical
//! output. `pdftotext` does it in 0.76 s.
//!
//! Bisected to `d659f198`, with its parent measured in the same run:
//!
//! ```text
//! 0ba0b7d7      967 ms   GOOD   (the parent)
//! d659f198   53,139 ms   BAD    ← 55×, one commit later
//! ```
//!
//! That commit added, at the top of `coalesce_gutter_crossing_runs` — which
//! runs **once per page** —
//!
//! ```ignore
//! let annot_rects = self.annotation_rects_for_seams(page_index);
//! ```
//!
//! and `get_annotations(page_index)` resolves the page, which on a flat
//! `/Kids` array is O(pages). Once per page makes it **O(pages²)**. On an
//! ordinary document it is invisible, which is why the corpus as a whole got
//! *faster* in the same release.
//!
//! ## Why this test measures a ratio and not a duration
//!
//! A wall-clock ceiling is machine-dependent and flaky, and a fast machine
//! hides a quadratic. A ratio is neither: eight times the pages is eight times
//! linear work and **sixty-four** times quadratic work, so a threshold of 20
//! sits between them and needs no reference machine. Twice the pages left too
//! little room: linear work doubles and quadratic work quadruples, and a
//! machine that slows down for a few seconds makes up the difference.
//!
//! The fixture is synthetic (CONTRIBUTING §2) and is the shape that reproduces:
//! one `/Pages` node, a flat `/Kids`, one short text run per page.

mod common;

use pdf_oxide::PdfDocument;
use std::time::Duration;

/// `pages` pages under a single `/Pages` node with a flat `/Kids` array.
///
/// Object layout: 1 catalog, 2 pages node, 3 font, then `pages` pairs of
/// (page, contents). No intermediate page-tree nodes — that is the point.
fn flat_kids_document(pages: usize) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = Vec::with_capacity(3 + pages * 2);
    let kids: String = (0..pages).map(|i| format!("{} 0 R ", 4 + i * 2)).collect();
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    objects.push(
        format!("<< /Type /Pages /Count {pages} /Kids [{}] >>", kids.trim_end()).into_bytes(),
    );
    objects.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());
    for i in 0..pages {
        let content = format!("BT /F1 10 Tf 20 100 Td (page {i}) Tj ET");
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents {} 0 R \
                 /Resources << /Font << /F1 3 0 R >> >> >>",
                5 + i * 2
            )
            .into_bytes(),
        );
        objects.push(
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.into_bytes(),
                b"\nendstream".to_vec(),
            ]
            .concat(),
        );
    }

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Extract every page, returning the elapsed time and the total characters, so
/// a fix that got fast by producing nothing is visible.
fn extract_all(pages: usize) -> (Duration, usize) {
    let doc = PdfDocument::from_bytes(flat_kids_document(pages)).expect("fixture parses");
    // The page-reading pass runs on worker threads of its own, so the process's
    // CPU time is what the extraction cost, not the calling thread's.
    let t = common::cost::process_cpu();
    let mut chars = 0usize;
    for p in 0..pages {
        chars += doc.extract_text(p).map(|s| s.len()).unwrap_or(0);
    }
    (common::cost::process_cpu().saturating_sub(t), chars)
}

const SMALL: usize = 600;
const LARGE: usize = 4800;

/// **The gate.** Eight times the pages must not cost far more than eight times
/// the time.
#[test]
fn test_extraction_cost_is_linear_in_page_count() {
    // Warm the process: the first run pays for lazily initialised tables that
    // have nothing to do with page count, and charging them to the small arm
    // would inflate the ratio.
    let _ = extract_all(20);

    let (mut small_chars, mut large_chars) = (0, 0);
    let (small, large) = common::cost::least_costs(
        || {
            let (cost, chars) = extract_all(SMALL);
            small_chars = chars;
            cost
        },
        || {
            let (cost, chars) = extract_all(LARGE);
            large_chars = chars;
            cost
        },
    );

    assert!(
        small_chars > 0 && large_chars >= LARGE / SMALL * small_chars,
        "the fixture stopped producing text ({small_chars} then {large_chars}); \
         a cost test whose document extracts nothing measures nothing"
    );
    assert!(
        small >= Duration::from_millis(5),
        "the {SMALL}-page arm took {small:?}, too little to divide by. \
         Raise SMALL until it does not."
    );

    let ratio = large.as_secs_f64() / small.as_secs_f64();
    assert!(
        ratio < 20.0,
        "{} times the pages multiplied the cost by {ratio:.1} \
         ({small:?} for {SMALL} pages, {large:?} for {LARGE} pages). \
         Linear work grows by as much as the pages and quadratic work by its \
         square, so this is quadratic in the page count: something per page \
         is resolving the page tree, and this fixture's /Kids array is flat.",
        LARGE / SMALL
    );
}
