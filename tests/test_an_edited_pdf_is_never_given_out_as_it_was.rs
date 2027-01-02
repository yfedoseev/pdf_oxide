//! What a caller asked for is in the bytes they get, or they get an error.

mod common;

use pdf_oxide::api::Pdf;
use pdf_oxide::editor::{DocumentEditor, EncryptionConfig, SaveOptions};
use pdf_oxide::PdfDocument;

/// A document that was made here keeps its bytes beside the editor: those without the edit.
#[test]
fn test_the_bytes_of_a_made_and_then_edited_document_have_the_edit() {
    let mut pdf = Pdf::from_text("One page").expect("made");
    pdf.rotate_page(0, 90).expect("rotated");
    let document = PdfDocument::from_bytes(pdf.into_bytes()).expect("document");
    let page = document.get_page(0).expect("page");
    let rotation = page.as_dict().and_then(|page| page.get("Rotate"));
    assert_eq!(rotation.and_then(|degrees| degrees.as_integer()), Some(90));
}

/// An update leaves the bytes of the file as they are (ISO 32000-1:2008 §7.5.6).
#[test]
fn test_an_incremental_save_does_not_pretend_to_encrypt() {
    let mut editor = DocumentEditor::from_bytes(common::one_page("")).expect("editor");
    editor.set_title("Title");
    let options = SaveOptions {
        encryption: Some(EncryptionConfig::new("user", "owner")),
        ..SaveOptions::incremental()
    };
    let refused = editor
        .save_to_bytes_with_options(options)
        .map(|pdf| pdf.len());
    assert_eq!(
        refused.map_err(|e| e.to_string()),
        Err(
            "Invalid operation: an incremental update leaves the bytes of the file as they are \
             and cannot encrypt them (ISO 32000-1 §7.5.6); save without incremental"
                .to_string()
        )
    );
}
