//! A page read with the running artifacts off interprets that page alone; the
//! default looks at the document on the first page read, as it always has.
#![cfg(feature = "test-support")]

mod common;

use common::text_pages::{line, text_pdf, Line};
use pdf_oxide::page_read_options::{PageReadOptions, RunningArtifacts};
use pdf_oxide::PdfDocument;

fn pages_pdf(pages: usize) -> Vec<u8> {
    let pages: Vec<Vec<Line>> = (0..pages)
        .map(|page| {
            vec![
                line(72.0, 760.0, 9.0, "Running head of the volume"),
                line(72.0, 600.0, 11.0, &format!("Body text of page {page} with several words")),
                line(300.0, 40.0, 9.0, &format!("{}", page + 1)),
            ]
        })
        .collect();
    text_pdf(&pages, &[])
}

fn open(running_artifacts: RunningArtifacts) -> PdfDocument {
    PdfDocument::from_bytes(pages_pdf(10))
        .expect("open")
        .with_page_read_options(
            PageReadOptions::default().with_running_artifacts(running_artifacts),
        )
}

#[test]
fn test_a_page_read_with_running_artifacts_off_interprets_that_page_alone() {
    let doc = open(RunningArtifacts::Off);
    let text = doc.extract_text(4).expect("text");
    assert!(text.contains("Body text of page 4"), "{text}");
    assert_eq!(doc.content_interpretation_count(), 1);
}

#[test]
fn test_a_lazy_first_page_read_interprets_that_page_alone() {
    let doc = open(RunningArtifacts::Lazy);
    doc.extract_text(4).expect("text");
    assert_eq!(doc.content_interpretation_count(), 1);
    doc.extract_text(5).expect("text");
    assert!(
        doc.content_interpretation_count() > 2,
        "the second page read looks at the document"
    );
}

#[test]
fn test_the_default_first_page_read_looks_at_the_document() {
    let doc = PdfDocument::from_bytes(pages_pdf(10)).expect("open");
    doc.extract_text(4).expect("text");
    assert_eq!(doc.content_interpretation_count(), 10);
}
