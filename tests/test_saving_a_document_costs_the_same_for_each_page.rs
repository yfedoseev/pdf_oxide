//! A full save costs time proportional to the pages of the document.
//!
//! Each font is written once, so every page asks which objects are written
//! already. Were their numbers gathered anew at each page, the cost would grow
//! with the square of the pages.

mod common;

use common::raw_pdf::{raw_pdf, HELVETICA};
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;
use std::time::Duration;

/// `pages` empty pages, all with one font.
fn document(pages: usize) -> Vec<u8> {
    let kids: String = (0..pages).map(|k| format!("{} 0 R ", 4 + k)).collect();
    let mut bodies = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!("<< /Type /Pages /Count {pages} /MediaBox [0 0 200 200] /Kids [{kids}] >>")
            .into_bytes(),
        HELVETICA.into(),
    ];
    let page = "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> >>";
    bodies.extend((0..pages).map(|_| page.into()));
    raw_pdf(&bodies, 0)
}

/// What the save of a document of `pages` pages costs, the first one turned.
fn cost_of_save(pages: usize) -> Duration {
    let mut editor = DocumentEditor::from_bytes(document(pages)).expect("open");
    editor.set_page_rotation(0, 90).expect("turn");
    let (saved, cost) = common::cost::cpu_timed(|| {
        editor
            .save_to_bytes_with_options(SaveOptions::full_rewrite())
            .expect("save")
    });
    let saved = PdfDocument::from_bytes(saved).expect("open the saved file");
    assert_eq!(saved.page_count().expect("count"), pages);
    cost
}

#[test]
fn test_a_full_save_costs_linear_time() {
    common::cost::assert_linear(8, || cost_of_save(1_000), || cost_of_save(8_000));
}
