//! Reading grows with the words and the pages it reads, not faster.
//!
//! Two families of the same content at two sizes, the work counted, not
//! timed (a count is the same on any machine):
//!
//! - W: a page of words each drawn as its own text object, at a fixed pitch,
//!   2,000 and 16,000 words. Close to n log n: at most 11 × 1.3 times the
//!   work for eight times the words.
//! - P: a document of 64 and of 512 one-line pages read whole. Each page's
//!   content is interpreted once, and the work is at most 8 × 1.3 times for
//!   eight times the pages.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::work::Work;
use pdf_oxide::PdfDocument;

/// Every kind of work the reading of text counts.
fn work() -> usize {
    [
        Work::NameTreeEntries,
        Work::MergeChars,
        Work::RuleEdges,
        Work::TableMembers,
        Work::RegionTests,
        Work::FieldCandidates,
        Work::BlockPairs,
        Work::SnapMembers,
        Work::ParagraphChars,
    ]
    .into_iter()
    .map(pdf_oxide::work::count)
    .sum()
}

const WORDS_PER_LINE: usize = 15;

/// One page of `words` words, `WORDS_PER_LINE` to a line, each its own
/// `BT … Tj ET`, at a fixed pitch: a longer text is a taller page.
fn words_page(words: usize) -> Vec<u8> {
    let lines = words.div_ceil(WORDS_PER_LINE);
    let height = 80.0 + 12.0 * lines as f64;
    let mut content = String::new();
    for w in 0..words {
        let (line, col) = (w / WORDS_PER_LINE, w % WORDS_PER_LINE);
        let (x, y) = (40.0 + 34.0 * col as f64, height - 40.0 - 12.0 * line as f64);
        content.push_str(&format!("BT /F1 9 Tf {x} {y} Td (w{:04}) Tj ET\n", w % 10_000));
    }
    common::sized_page(&content, (600.0, height), "", "", &[])
}

fn words_cost(words: usize) -> usize {
    let doc = PdfDocument::from_bytes(words_page(words)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let spent = work();
    assert_eq!(
        text.split_whitespace()
            .filter(|t| t.starts_with('w'))
            .count(),
        words,
        "every word is read"
    );
    spent
}

#[test]
fn test_eight_times_the_words_drawn_one_per_text_object_cost_close_to_n_log_n() {
    let (small, large) = (words_cost(2_000), words_cost(16_000));
    assert!(small > 0, "the reading's work is counted");
    assert!(
        large as f64 <= 11.0 * 1.3 * small as f64,
        "2,000 words cost {small}, 16,000 cost {large}: {:.1}x",
        large as f64 / small as f64
    );
}

/// A document of `pages` pages, each one line of text.
fn pages_document(pages: usize) -> Vec<u8> {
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
    for p in 0..pages {
        let (page_id, content_id) = (4 + 2 * p as u32, 5 + 2 * p as u32);
        kids.push_str(&format!("{page_id} 0 R "));
        let content = format!("BT /F1 10 Tf 72 700 Td (page {p} has one line) Tj ET\n");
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
    objects.push((2, 0, format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>").into_bytes()));
    common::build_pdf_from_objects(&objects)
}

fn pages_cost(pages: usize) -> usize {
    let doc = PdfDocument::from_bytes(pages_document(pages)).expect("open");
    pdf_oxide::work::reset();
    let text = doc
        .to_plain_text_all(&ConversionOptions::default())
        .expect("document");
    let spent = work();
    assert_eq!(text.matches("has one line").count(), pages, "every page is read");
    assert_eq!(
        doc.content_interpretation_count(),
        pages,
        "each of {pages} pages' content is interpreted once"
    );
    spent
}

#[test]
fn test_eight_times_the_pages_cost_about_eight_times_the_work() {
    let (small, large) = (pages_cost(64), pages_cost(512));
    assert!(small > 0, "the reading's work is counted");
    assert!(
        large as f64 <= 8.0 * 1.3 * small as f64,
        "64 pages cost {small}, 512 cost {large}: {:.1}x",
        large as f64 / small as f64
    );
}
