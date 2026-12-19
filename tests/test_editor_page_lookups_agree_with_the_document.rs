//! The editor finds, counts and describes pages the way the document does.
//!
//! `DocumentEditor` kept its own page-tree walk and its own page getters:
//!
//! - `get_page_info` indexed the source's page list with the caller's index,
//!   never mapping it through the editor's page order, so after `remove_page(0)`
//!   index 0 still described the removed page;
//! - neither `get_page_info` nor `get_page_media_box` applied the inheritable
//!   page attributes of ISO 32000-1:2008 §7.7.3.4 — a `/MediaBox` or `/Rotate`
//!   on a `/Pages` node read as Letter and 0;
//! - the walk kept no record of the nodes it entered, so a `/Pages` node listed
//!   among its own `/Kids` recursed until the stack ran out;
//! - it kept only leaves typed `/Page`, while the document counts any node
//!   without `/Kids` as a page, so the editor and the reader could disagree
//!   about how many pages a file has, and every index past the gap pointed at
//!   a different page in each.
//!
//! The editor now takes its page list from the document's walk and its page
//! attributes from the document's inheritance-aware getters.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A file whose root `/Pages` carries `root_extra` and whose kids are the page
/// dictionaries in `pages` (each given `/Parent 2 0 R` and a shared content).
fn file(root_extra: &str, pages: &[&str]) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 4 + pages.len()];
    let kids: String = (0..pages.len())
        .map(|i| format!("{} 0 R ", 4 + i))
        .collect();
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(
        &mut buf,
        &mut off,
        2,
        &format!("<< /Type /Pages /Kids [{kids}] /Count {} {root_extra} >>", pages.len()),
    );
    stream(&mut buf, &mut off, 3, b"0 0 m 10 10 l S");
    for (i, body) in pages.iter().enumerate() {
        obj(
            &mut buf,
            &mut off,
            4 + i,
            &format!("<< {body} /Parent 2 0 R /Contents 3 0 R >>"),
        );
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_page_info_after_a_removal_describes_the_page_now_at_that_index() {
    let bytes = file(
        "",
        &[
            "/Type /Page /MediaBox [0 0 200 200]",
            "/Type /Page /MediaBox [0 0 400 300]",
        ],
    );
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    editor.remove_page(0).expect("remove");
    let info = editor.get_page_info(0).expect("info");
    assert_eq!((info.width, info.height), (400.0, 300.0));
}

#[test]
fn test_page_info_and_media_box_inherit_from_the_pages_node() {
    let bytes = file("/MediaBox [0 0 300 500] /Rotate 90", &["/Type /Page"]);
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    let info = editor.get_page_info(0).expect("info");
    assert_eq!((info.width, info.height, info.rotation), (300.0, 500.0, 90));
    assert_eq!(editor.get_page_media_box(0).expect("box"), [0.0, 0.0, 300.0, 500.0]);
}

#[test]
fn test_pages_node_listing_itself_does_not_overflow_the_editor() {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 5];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [2 0 R 3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"0 0 m 10 10 l S");
    write_xref(&mut buf, &off);
    // An answer or an error; a stack overflow is neither.
    if let Ok(mut editor) = DocumentEditor::from_bytes(buf) {
        let _ = editor.get_page_info(0);
        let _ = editor.save_to_bytes();
    }
}

#[test]
fn test_editor_and_reader_count_an_untyped_leaf_alike() {
    let bytes = file(
        "",
        &[
            "/Type /Page /MediaBox [0 0 200 200]",
            "/MediaBox [0 0 400 300]",
        ],
    );
    let reader_pages = PdfDocument::from_bytes(bytes.clone())
        .expect("open")
        .page_count()
        .expect("count");
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    assert_eq!(editor.page_count().expect("count"), reader_pages);
    let info = editor.get_page_info(1).expect("second page");
    assert_eq!((info.width, info.height), (400.0, 300.0));
}
