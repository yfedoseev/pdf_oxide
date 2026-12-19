//! Filling a field sets `/NeedAppearances` on the one interactive form
//! dictionary of the document (ISO 32000-1 §12.7.2, Table 218). It must
//! start from the form and catalog as the session has edited them, so a
//! field removed earlier and a JavaScript open action taken out earlier
//! stay removed.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::PdfDocument;
use pdf_oxide::RedactionOptions;

/// A value the fields' /DA font (Helvetica) has no code for: the fill leaves
/// the field for the reader to draw, so it sets /NeedAppearances on the form
/// — the step that must start from the form as edited.
const GREEK: &str = "\u{3B1}\u{3B2}";

/// Fields `first` (5) and `second` (6) on one page. `inline_form` puts the
/// form dictionary in the catalog with a JavaScript `/OpenAction`;
/// otherwise the form is object 7.
fn form(inline_form: bool) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    let catalog = if inline_form {
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 6 0 R] >> \
         /OpenAction << /S /JavaScript /JS (app.alert\\(1\\)) >> >>"
    } else {
        "<< /Type /Catalog /Pages 2 0 R /AcroForm 7 0 R >>"
    };
    obj(&mut buf, &mut off, 1, catalog);
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Annots [5 0 R 6 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (first) /P 3 0 R \
         /Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g) >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (second) /P 3 0 R \
         /Rect [100 600 300 620] /DA (/Helv 12 Tf 0 g) >>",
    );
    obj(&mut buf, &mut off, 7, "<< /Fields [5 0 R 6 0 R] >>");
    write_xref(&mut buf, &off);
    buf
}

fn field_names(doc: &PdfDocument) -> Vec<String> {
    FormExtractor::extract_fields(doc)
        .expect("fields")
        .into_iter()
        .map(|f| f.full_name)
        .collect()
}

#[test]
fn test_fill_does_not_bring_back_a_removed_field() {
    let mut editor = DocumentEditor::from_bytes(form(false)).expect("open");
    editor.remove_form_field("first").expect("remove");
    editor
        .set_form_field_value("second", FormFieldValue::Text(GREEK.into()))
        .expect("fill");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("reopen");
    let names = field_names(&doc);
    assert!(!names.iter().any(|n| n == "first"), "the removed field is back: {names:?}");
    assert!(names.iter().any(|n| n == "second"), "{names:?}");
}

#[test]
fn test_removal_without_a_fill_stays_removed() {
    let mut editor = DocumentEditor::from_bytes(form(false)).expect("open");
    editor.remove_form_field("first").expect("remove");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("reopen");
    assert!(!field_names(&doc).iter().any(|n| n == "first"));
}

#[test]
fn test_fill_does_not_bring_back_a_removed_open_action() {
    let mut editor = DocumentEditor::from_bytes(form(true)).expect("open");
    editor
        .set_form_field_value("second", FormFieldValue::Text(GREEK.into()))
        .expect("fill");
    editor
        .sanitize_document(RedactionOptions::default())
        .expect("sanitize");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved.clone()).expect("reopen");
    let catalog = doc.catalog().expect("catalog");
    let catalog = catalog.as_dict().expect("a dictionary");
    assert!(!catalog.contains_key("OpenAction"), "the removed open action is back");
    assert!(
        !saved
            .windows(b"JavaScript".len())
            .any(|w| w == b"JavaScript"),
        "the saved file still holds a JavaScript action"
    );
}
