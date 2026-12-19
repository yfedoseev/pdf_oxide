//! The editor does not save a document as one with no pages when its reader
//! reached a page.
//!
//! The reader repairs what it can: a page tree root that does not load as a
//! dictionary does not stop it finding the page, so `page_count` and
//! `extract_text` answer for it. The writer builds the tree it writes from
//! that root, and used to write the unreadable root as it found it: the save
//! succeeded, the file opened, and it had no pages. A save that cannot write
//! the tree it read refuses instead, as it already does for a tree it cannot
//! walk. The same holds for a root whose `/Kids` does not name the page the
//! reader found: the tree has fewer pages than the reader counted, or names
//! an object that is not a page, and the page it found is left out of the
//! file. These documents are damaged the
//! way a fuzzed one is.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A one-page text document with a classic cross-reference table, whose
/// object 2 (the page tree root) is written with `header` in place of the
/// usual `2 0 obj` line.
fn document_with_page_tree_header(header: &[u8]) -> Vec<u8> {
    document_with_page_tree(header, b"[3 0 R]")
}

fn document_with_page_tree(header: &[u8], kids: &[u8]) -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 720 Td (Kept text) Tj ET";
    let objects: Vec<Vec<u8>> = vec![
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        [header, b"<< /Type /Pages /Kids ", kids, b" /Count 1 >>"].concat(),
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
          /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
            .to_vec(),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        [
            format!("5 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            content,
            b"\nendstream",
        ]
        .concat(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for body in &objects {
        offsets.push(out.len());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn reader_reaches_the_page(bytes: &[u8]) -> String {
    let original = PdfDocument::from_bytes(bytes.to_vec()).expect("opens");
    assert_eq!(
        original.page_count().expect("has a page count"),
        1,
        "the reader reaches the page"
    );
    let text = original.extract_text(0).expect("the page reads");
    assert!(text.contains("Kept text"), "{text:?}");
    text
}

fn assert_save_refused(bytes: Vec<u8>) {
    reader_reaches_the_page(&bytes);

    let saved = DocumentEditor::from_bytes(bytes)
        .expect("edits")
        .save_to_bytes();
    if let Ok(saved) = &saved {
        let reread = PdfDocument::from_bytes(saved.clone()).expect("the saved file opens");
        panic!("the save succeeded with {:?} pages in the saved file", reread.page_count());
    }
    let message = saved.unwrap_err().to_string();
    assert!(message.contains("page tree"), "the refusal names the page tree: {message}");
}

#[test]
fn test_a_page_tree_root_that_does_not_load_as_a_dictionary_is_not_saved_without_pages() {
    // A byte that is neither whitespace nor a delimiter right after `obj`.
    assert_save_refused(document_with_page_tree_header(b"2 0 obj\xfa"));
}

#[test]
fn test_a_page_tree_whose_kid_is_not_a_reference_is_not_saved_without_its_page() {
    assert_save_refused(document_with_page_tree(b"2 0 obj\n", b"[3 0 X]"));
}

#[test]
fn test_a_page_tree_with_no_kids_is_not_saved_without_the_page_the_reader_found() {
    assert_save_refused(document_with_page_tree(b"2 0 obj\n", b"[]"));
}

#[test]
fn test_a_page_tree_whose_kid_is_not_a_page_is_not_saved_with_it_as_the_page() {
    // The kid is the catalog: the reader's walk refuses a node that is
    // neither /Pages nor /Page and finds the page by scanning, so the kid
    // is not the page the reader read.
    assert_save_refused(document_with_page_tree(b"2 0 obj\n", b"[1 0 R]"));
}

#[test]
fn test_a_well_formed_page_tree_keeps_its_page_and_text_on_save() {
    let bytes = document_with_page_tree_header(b"2 0 obj\n");
    let text = reader_reaches_the_page(&bytes);

    let saved = DocumentEditor::from_bytes(bytes)
        .expect("edits")
        .save_to_bytes()
        .expect("saves");
    let reread = PdfDocument::from_bytes(saved).expect("the saved file opens");
    assert_eq!(reread.page_count().expect("has a page count"), 1);
    assert_eq!(reread.extract_text(0).expect("the page reads"), text);
}
