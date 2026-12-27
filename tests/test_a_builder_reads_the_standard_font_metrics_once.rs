//! The metrics of the standard fonts are read once in a process.
//!
//! Each page added to a document made the width tables of all fourteen fonts
//! again, and each width in them set up a font of its own, so building a
//! document cost ten times what its content does.

#![cfg(feature = "test-support")]

use pdf_oxide::api::Pdf;
use pdf_oxide::work::{count, reset, Work};
use pdf_oxide::writer::DocumentBuilder;

fn build(pages: usize) -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    for n in 0..pages {
        builder
            .letter_page()
            .font("Helvetica", 12.0)
            .at(72.0, 720.0)
            .heading(1, "Report")
            .paragraph(&format!("What page {n} says, in a paragraph that is wrapped."))
            .done();
    }
    builder.build().expect("build")
}

#[test]
fn test_a_page_sets_up_no_font_the_process_has_metrics_for() {
    let sections = "# Title\n\nSome *text* with **bold** words.\n\n".repeat(60);
    let from_markdown = || Pdf::from_markdown(&sections).expect("markdown");
    // The first document of the process reads the metrics.
    build(1);
    from_markdown();

    reset();
    build(50);
    assert_eq!(count(Work::StandardFontSetups), 0, "built page by page");
    from_markdown();
    assert_eq!(count(Work::StandardFontSetups), 0, "built from Markdown");
}
