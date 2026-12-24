//! An editor keeps every edit made on it: annotations added to one page in
//! separate steps, and edits made before a conversion to PDF/A.

use pdf_oxide::annotation_types::AnnotationSubtype;
use pdf_oxide::compliance::{validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::{DocumentBuilder, TextAnnotation};
use pdf_oxide::PdfDocument;

fn one_page() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    builder.a4_page().at(72.0, 700.0).text("Body").done();
    builder.build().expect("build")
}

fn note(text: &str, x: f32) -> TextAnnotation {
    TextAnnotation::new(Rect::new(x, 600.0, 20.0, 20.0), text)
}

fn notes(bytes: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let mut notes: Vec<String> = doc
        .get_annotations(0)
        .expect("annotations")
        .into_iter()
        .filter(|a| a.subtype_enum == AnnotationSubtype::Text)
        .filter_map(|a| a.contents)
        .collect();
    notes.sort();
    notes
}

fn add_note(editor: &mut DocumentEditor, text: &str, x: f32) {
    editor
        .edit_page(0, |page| {
            page.add_annotation(note(text, x));
            Ok(())
        })
        .expect("edit");
}

#[test]
fn test_an_annotation_added_in_a_later_step_keeps_the_earlier_ones() {
    let mut editor = DocumentEditor::from_bytes(one_page()).expect("editor");
    add_note(&mut editor, "first", 72.0);
    add_note(&mut editor, "second", 120.0);
    let saved = editor.save_to_bytes().expect("save");
    assert_eq!(notes(saved.clone()), ["first", "second"]);

    // Those the file already has are kept too, once each.
    let mut editor = DocumentEditor::from_bytes(saved).expect("editor");
    add_note(&mut editor, "third", 168.0);
    add_note(&mut editor, "fourth", 216.0);
    let saved = editor.save_to_bytes().expect("save");
    assert_eq!(notes(saved), ["first", "fourth", "second", "third"]);
}

#[test]
fn test_an_annotation_removed_in_an_earlier_step_stays_removed() {
    let mut editor = DocumentEditor::from_bytes(one_page()).expect("editor");
    add_note(&mut editor, "first", 72.0);
    editor
        .edit_page(0, |page| {
            page.remove_annotation(0);
            Ok(())
        })
        .expect("edit");
    add_note(&mut editor, "second", 120.0);
    assert_eq!(notes(editor.save_to_bytes().expect("save")), ["second"]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_edits_made_before_a_conversion_are_part_of_the_converted_document() {
    use pdf_oxide::ffi::*;
    use std::ffi::CString;
    let pdf = one_page();
    let mut err = 0;
    let editor = document_editor_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    assert!(!editor.is_null());
    let title = CString::new("Edited title").unwrap();
    assert_eq!(document_editor_set_title(editor, title.as_ptr(), &mut err), 0);
    assert_eq!(document_editor_set_page_rotation(editor, 0, 90, &mut err), 0);
    assert_eq!(document_editor_convert_to_pdf_a(editor, 2, &mut err), 0);
    let mut len = 0usize;
    let p = document_editor_save_to_bytes(editor, &mut len, &mut err);
    assert!(!p.is_null() && err == 0);
    // SAFETY: the save gave `len` bytes at `p`.
    let saved = unsafe { std::slice::from_raw_parts(p, len) }.to_vec();
    free_bytes(p);
    document_editor_free(editor);

    let doc = PdfDocument::from_bytes(saved).expect("open");
    assert_eq!(doc.get_page_rotation(0).expect("rotation"), 90);
    assert!(doc.extract_text(0).expect("text").contains("Body"));
    let xmp = pdf_oxide::extractors::xmp::XmpExtractor::extract(&doc)
        .expect("xmp")
        .expect("has xmp");
    assert_eq!(xmp.dc_title.as_deref(), Some("Edited title"));
    // The metadata the conversion wrote agrees with the document information.
    let validation = validate_pdf_a(&doc, PdfALevel::A2b).expect("validate");
    // Whether the page's font can be embedded depends on the fonts installed.
    let codes: Vec<_> = validation
        .errors
        .iter()
        .map(|e| e.code)
        .filter(|&code| code != ErrorCode::FontNotEmbedded)
        .collect();
    assert!(codes.is_empty(), "{codes:?}");
}
