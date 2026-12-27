//! Each edit costs what it does, not a rewrite of the whole document.
//!
//! An edit that writes the document out and reads it again costs more the
//! larger the document has grown, so merging files one by one took time that
//! grew with the square of their number. Checked on the editor itself and on
//! the C interface most language bindings call.

mod common;

use common::cost::{assert_linear, cpu_timed};
use common::raw_pdf::{one_page, one_page_bodies, raw_pdf, HELVETICA};
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::ffi::*;
use std::time::Duration;

const TIMES: u32 = 16;
const FEW: usize = 12;
const MANY: usize = FEW * TIMES as usize;

/// One page whose content is `text` and a comment that makes the file large
/// enough for a rewrite of it to be seen.
fn page_of(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET %{}", "x".repeat(20_000));
    one_page("/Resources << /Font << /F1 5 0 R >> >>", &content, HELVETICA, vec![])
}

/// Merges `count` files, asking for the page count and turning a page after
/// each, and returns what that cost.
fn edit_with_the_editor(count: usize) -> Duration {
    let source = page_of("merged");
    let mut editor = DocumentEditor::from_bytes(page_of("first")).unwrap();
    let ((), cost) = cpu_timed(|| {
        for done in 0..count {
            assert_eq!(editor.merge_from_bytes(&source).unwrap(), 1);
            assert_eq!(editor.page_count().unwrap(), done + 2);
            editor.set_page_rotation(0, 90).unwrap();
        }
    });
    cost
}

/// [`edit_with_the_editor`] through the C interface.
fn edit_through_the_c_interface(count: usize) -> Duration {
    let (first, source) = (page_of("first"), page_of("merged"));
    let mut error = -1;
    let editor = document_editor_open_from_bytes(first.as_ptr(), first.len(), &mut error);
    assert_eq!(error, 0);
    let ((), cost) = cpu_timed(|| {
        for done in 0..count {
            let merged =
                document_editor_merge_from_bytes(editor, source.as_ptr(), source.len(), &mut error);
            assert_eq!((merged, error), (1, 0));
            let pages = document_editor_get_page_count(editor, &mut error);
            assert_eq!((pages as usize, error), (done + 2, 0));
            document_editor_set_page_rotation(editor, 0, 90, &mut error);
            assert_eq!(error, 0);
        }
    });
    document_editor_free(editor);
    cost
}

#[test]
fn test_editing_many_times_costs_in_proportion_to_the_edits() {
    assert_linear(TIMES, || edit_with_the_editor(FEW), || edit_with_the_editor(MANY));
}

#[test]
fn test_editing_many_times_through_the_c_interface_costs_in_proportion_to_the_edits() {
    assert_linear(
        TIMES,
        || edit_through_the_c_interface(FEW),
        || edit_through_the_c_interface(MANY),
    );
}

/// A page with `count` text fields, `f0` onwards.
fn form_of(count: usize) -> Vec<u8> {
    let fields: Vec<Vec<u8>> = (0..count)
        .map(|n| {
            format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f{n}) /V (before) \
                 /DA (/F1 10 Tf 0 g) /Rect [72 72 200 90] /P 3 0 R >>"
            )
            .into_bytes()
        })
        .collect();
    let refs: String = (0..count).map(|n| format!("{} 0 R ", n + 6)).collect();
    let page = format!("/Resources << /Font << /F1 5 0 R >> >> /Annots [{refs}]");
    let mut bodies = one_page_bodies(&page, "BT ET", HELVETICA, fields);
    bodies[0] = format!(
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{refs}] \
         /DR << /Font << /F1 5 0 R >> >> >> >>"
    )
    .into_bytes();
    raw_pdf(&bodies, 0)
}

/// Asks for, fills and flags each of `count` fields, and returns the cost.
fn fill_a_form_of(count: usize) -> Duration {
    let mut editor = DocumentEditor::from_bytes(form_of(count)).unwrap();
    let ((), cost) = cpu_timed(|| {
        for n in 0..count {
            let name = format!("f{n}");
            assert!(editor.has_form_field(&name).unwrap());
            let before = editor.get_form_field_value(&name).unwrap();
            assert_eq!(before, Some(FormFieldValue::Text("before".into())));
            let after = FormFieldValue::Text("after".into());
            editor.set_form_field_value(&name, after.clone()).unwrap();
            editor.set_form_field_required(&name, true).unwrap();
            assert_eq!(editor.get_form_field_value(&name).unwrap(), Some(after));
        }
    });
    cost
}

/// Setting a field looked for it by reading every field of the form again.
#[test]
fn test_filling_a_form_costs_in_proportion_to_its_fields() {
    assert_linear(TIMES, || fill_a_form_of(FEW), || fill_a_form_of(MANY));
}

/// The fields read once are read again for a document that was replaced since.
#[test]
fn test_a_field_is_looked_for_in_the_document_as_it_is_now() {
    let mut editor = DocumentEditor::from_bytes(form_of(1)).unwrap();
    assert!(editor.has_form_field("f0").unwrap());
    assert!(!editor.has_form_field("f1").unwrap());
    *editor.source_mut() = pdf_oxide::PdfDocument::from_bytes(form_of(2)).unwrap();
    assert!(editor.has_form_field("f1").unwrap());
}
