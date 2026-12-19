//! `duplicate_page` writes a second page object, not a second reference to one.
//!
//! It used to push the source page's index onto `page_order` a second time:
//!
//! ```ignore
//! self.page_order.push(original_index);
//! ```
//!
//! `page_order` holds indices into the *original* pages, so the saved file
//! carried the same object twice in `/Kids`. Everything a page dictionary owns
//! was then shared between the "two" pages — `/Rotate`, `/MediaBox`,
//! `/CropBox`, `/Annots` — and a reader counting `/Count` disagreed with a
//! reader walking distinct objects.
//!
//! Is what makes a file of that shape *readable*. This is what stops the
//! crate writing one.
//!
//! ## What a duplicate shares, and what it must not
//!
//! The copy shares the original's content streams and resources, **by
//! reference**, and that is correct: §7.3.10 makes an indirect reference a
//! reference, and two page objects naming one content stream is how every
//! producer writes a repeated page. Copying the stream bytes would double the
//! file for no gain.
//!
//! What must be distinct is the **page dictionary**, because that is where the
//! per-page properties live. The test below rotates the copy and requires the
//! original to stay upright — one object cannot hold two rotations.
//!
//! ## Why this needed no change to `page_order`
//!
//! `MergedPageData` already carries exactly this: a page dictionary plus any
//! dependent objects, written under a fresh object id with `/Parent` set to the
//! rebuilt Pages root. Merged pages are appended at the end, which is where
//! `duplicate_page` already promised the copy would be
//! (`Ok(current_page_count() - 1)`). The duplicate is a merged page with **no**
//! dependents — that field exists for pages imported from *another* document,
//! whose dependents have to be carried across, and every reference in a
//! duplicate already names an object this document emits.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A two-page PDF, each page drawing its own marker.
fn two_page_pdf() -> Vec<u8> {
    let bodies = ["PAGEONEMARKER", "PAGETWOMARKER"];
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 5 0 R \
           /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 6 0 R \
           /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_vec(),
    ];
    for body in bodies {
        let content = format!("BT /F1 18 Tf 20 100 Td ({body}) Tj ET\n").into_bytes();
        objects.push(
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content,
                b"\nendstream".to_vec(),
            ]
            .concat(),
        );
    }
    objects.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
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

/// The object numbers in the written file's `/Kids` array.
///
/// Read out of the bytes rather than through the API, because the defect is a
/// property of the file: the same object named twice. An API that resolves both
/// entries to a page would report two pages either way.
fn kids_object_numbers(pdf: &[u8]) -> Vec<u32> {
    let text = String::from_utf8_lossy(pdf);
    let start = text
        .find("/Kids")
        .expect("the written file has a /Kids array");
    let open = text[start..].find('[').expect("/Kids is an array") + start;
    let close = text[open..].find(']').expect("/Kids array is closed") + open;
    text[open + 1..close]
        .split(" R")
        .filter_map(|entry| entry.split_whitespace().next())
        .filter_map(|num| num.parse::<u32>().ok())
        .collect()
}

/// The reader sees what is there.
///
/// Without this, every assertion below could pass on an empty vector.
#[test]
fn test_the_kids_reader_finds_the_original_two() {
    let kids = kids_object_numbers(&two_page_pdf());
    assert_eq!(
        kids,
        vec![3, 4],
        "the reader must find the fixture's own two page objects, or it is \
         measuring nothing"
    );
}

#[test]
fn test_a_duplicated_page_is_a_distinct_object() {
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("editor opens");
    let at = editor.duplicate_page(0).expect("duplicate");
    assert_eq!(at, 2, "the copy is appended");
    let saved = editor.save_to_bytes().expect("save");

    let kids = kids_object_numbers(&saved);
    assert_eq!(kids.len(), 3, "three pages must be listed; got {kids:?}");

    let mut distinct = kids.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        3,
        "duplicate_page named one object twice in /Kids instead of writing a \
         second page object: {kids:?}. Everything a page dictionary \
         owns — /Rotate, /MediaBox, /CropBox, /Annots — is shared when it does."
    );
}

#[test]
fn test_the_duplicate_carries_the_original_content() {
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("editor opens");
    editor.duplicate_page(0).expect("duplicate");
    let saved = editor.save_to_bytes().expect("save");

    let doc = PdfDocument::from_bytes(saved).expect("the saved file reopens");
    assert_eq!(doc.page_count().expect("page count"), 3);
    let third = doc.extract_text(2).expect("extract");
    assert!(
        third.contains("PAGEONEMARKER"),
        "the copy must carry page 0's content, by reference: {third:?}"
    );
    // And the page it was copied from is untouched.
    let first = doc.extract_text(0).expect("extract");
    assert!(first.contains("PAGEONEMARKER"), "the original is unchanged: {first:?}");
}

/// A per-page property edit on the copy applies to the copy, and only to
/// it: the copy has no source page, so the edit goes into its own
/// dictionary, and the page it was copied from keeps its rotation.
#[test]
fn test_a_property_edit_on_a_duplicated_page_applies_to_the_copy() {
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("editor opens");
    let copy = editor.duplicate_page(0).expect("duplicate");
    editor.set_page_rotation(copy, 90).expect("rotate the copy");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().expect("saves")).expect("reopens");
    assert_eq!(doc.get_page_rotation(copy).expect("rotation"), 90);
    assert_eq!(doc.get_page_rotation(0).expect("rotation"), 0, "the original is unchanged");
}

/// The control that keeps the record above honest: the *same* duplicate, with
/// no property edit, saves and reopens.
///
/// Without it, the test above could be recording that duplication is broken
/// rather than that property edits on duplicates are.
#[test]
fn test_the_same_duplicate_saves_when_no_property_is_edited() {
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("editor opens");
    editor.duplicate_page(0).expect("duplicate");
    let saved = editor
        .save_to_bytes()
        .expect("save without a property edit");
    let doc = PdfDocument::from_bytes(saved).expect("reopens");
    assert_eq!(doc.page_count().expect("page count"), 3);
}

/// The control: a document nobody duplicated is written with the page objects
/// it had, so the assertions above are about `duplicate_page` and not about the
/// writer renumbering things.
#[test]
fn test_saving_without_duplicating_keeps_two_distinct_pages() {
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("editor opens");
    let saved = editor.save_to_bytes().expect("save");
    let kids = kids_object_numbers(&saved);
    assert_eq!(kids.len(), 2, "two pages in, two pages out: {kids:?}");
    assert_ne!(kids[0], kids[1], "the untouched pages must stay distinct: {kids:?}");
}

/// Every page-index operation must handle a duplicated page, or say it cannot.
///
/// **The full suite caught this, after `duplicate_page` was already
/// committed.** `test_editable_duplicate_then_remove` in
/// `tests/test_editor_coverage.rs` duplicates page 0 and removes the copy; once
/// the copy became a real second object it moved into `merged_pages`, and
/// `remove_page` — which only walks `page_order` — marked nothing and returned
/// `Ok`. A remove that silently does nothing is the crate agreeing to an
/// operation it did not perform.
///
/// Auditing the neighbours found two more, both worse than a silent no-op:
/// `move_page` reached `Vec::remove` past the end of `visible` and **panicked**,
/// and so did `duplicate_page` on a page that was itself a duplicate.
///
/// The split is pre-existing — merged pages have always lived in a vector
/// separate from `page_order` — but `duplicate_page` is what makes ordinary
/// editing reach it without a second document, so every operation taking a page
/// index now has to handle both or refuse.
#[test]
fn test_every_page_operation_handles_a_duplicated_page() {
    // remove: the regression the suite caught.
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("opens");
    let copy = editor.duplicate_page(0).expect("duplicate");
    assert_eq!(editor.current_page_count(), 3);
    DocumentEditor::remove_page(&mut editor, copy).expect("remove the copy");
    assert_eq!(editor.current_page_count(), 2, "removing a duplicated page must remove it");

    // duplicate a duplicate: used to index `visible` past its end.
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("opens");
    let copy = editor.duplicate_page(0).expect("duplicate");
    let second = editor
        .duplicate_page(copy)
        .expect("duplicating a duplicate must not panic");
    assert_eq!(second, 3);
    assert_eq!(editor.current_page_count(), 4);

    // move: not expressible while the two representations are separate, so it
    // must refuse rather than panic.
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("opens");
    let copy = editor.duplicate_page(0).expect("duplicate");
    let moved = DocumentEditor::move_page(&mut editor, copy, 0);
    assert!(
        moved.is_err(),
        "moving a duplicated page is not expressible today and must be \
         refused, not panic"
    );
    let message = format!("{}", moved.unwrap_err());
    assert!(
        message.contains("merged or duplicated"),
        "the refusal must say why and what to do instead: {message}"
    );
}
