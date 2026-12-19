//! A signature covers the bytes of the file its `/ByteRange` names
//! (ISO 32000-1 §12.8.1); a full rewrite renumbers and reserialises them and
//! every signature fails. A default save of a signed document is therefore
//! written as an incremental update (§7.5.6), which a DocMDP P 2
//! certification permits for form filling (§12.8.2.2), and a save that
//! needs a full rewrite is refused unless the caller opts in.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::extractors::forms::{FieldValue, FormExtractor};
use pdf_oxide::PdfDocument;

/// A text field `free` (5) and, when `signed`, a signed signature field
/// (6, signature 7). `perms` goes in the catalog.
fn form(perms: &str, signed: bool) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(
        &mut buf,
        &mut off,
        1,
        &format!(
            "<< /Type /Catalog /Pages 2 0 R {perms} \
             /AcroForm << /Fields [5 0 R 6 0 R] /SigFlags 3 >> >>"
        ),
    );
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
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (free) /P 3 0 R \
         /Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g) >>",
    );
    let value = if signed { "/V 7 0 R" } else { "" };
    obj(
        &mut buf,
        &mut off,
        6,
        &format!(
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (sig) /P 3 0 R \
             /Rect [0 0 0 0] {value} >>"
        ),
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
         /ByteRange [0 100 200 100] /Contents <0000> \
         /Reference [<< /Type /SigRef /TransformMethod /DocMDP \
         /TransformParams << /Type /TransformParams /P 2 /V /1.2 >> >>] >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn certified() -> Vec<u8> {
    form("/Perms << /DocMDP 7 0 R >>", true)
}

fn approval_signed() -> Vec<u8> {
    form("", true)
}

fn fill_and_save(pdf: &[u8], options: SaveOptions) -> pdf_oxide::Result<Vec<u8>> {
    let mut editor = DocumentEditor::from_bytes(pdf.to_vec())?;
    editor.set_form_field_value("free", FormFieldValue::Text("filled".into()))?;
    editor.save_to_bytes_with_options(options)
}

fn free_value(saved: Vec<u8>) -> Option<String> {
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    FormExtractor::extract_fields(&doc)
        .expect("fields")
        .into_iter()
        .find(|f| f.full_name == "free")
        .and_then(|f| match f.value {
            FieldValue::Text(t) => Some(t),
            _ => None,
        })
}

fn assert_keeps_signed_bytes(original: &[u8], saved: &[u8]) {
    assert!(
        saved.len() > original.len() && saved.starts_with(original),
        "a default save rewrote a signed file: its signed bytes are gone ({} bytes in, {} out)",
        original.len(),
        saved.len()
    );
}

#[test]
fn test_default_save_of_a_certified_form_keeps_the_signed_bytes() {
    let original = certified();
    let saved = fill_and_save(&original, SaveOptions::full_rewrite()).expect("P 2 permits a fill");
    assert_keeps_signed_bytes(&original, &saved);
    assert_eq!(free_value(saved).as_deref(), Some("filled"));
}

#[test]
fn test_default_save_of_an_approval_signed_form_keeps_the_signed_bytes() {
    let original = approval_signed();
    let saved = fill_and_save(&original, SaveOptions::full_rewrite()).expect("save");
    assert_keeps_signed_bytes(&original, &saved);
    assert_eq!(free_value(saved).as_deref(), Some("filled"));
}

#[test]
fn test_incremental_save_to_bytes_of_a_certified_form_appends_the_fill() {
    let original = certified();
    let saved = fill_and_save(&original, SaveOptions::incremental())
        .expect("an incremental fill of a P 2 form is permitted");
    assert_keeps_signed_bytes(&original, &saved);
    assert_eq!(free_value(saved).as_deref(), Some("filled"));
}

#[test]
fn test_save_that_needs_a_full_rewrite_of_a_signed_file_is_refused() {
    let mut editor = DocumentEditor::from_bytes(approval_signed()).expect("open");
    editor.set_page_rotation(0, 90).expect("staged");
    let err = editor
        .save_to_bytes()
        .expect_err("a full rewrite would invalidate the signature");
    assert!(err.to_string().contains("signature"), "the error names the signatures: {err}");
}

#[test]
fn test_opting_in_rewrites_a_signed_file_in_full() {
    let original = approval_signed();
    let mut editor = DocumentEditor::from_bytes(original.clone()).expect("open");
    editor.allow_invalidating_signatures(true);
    editor.set_page_rotation(0, 90).expect("staged");
    let saved = editor.save_to_bytes().expect("the caller allowed it");
    assert!(!saved.starts_with(&original));
}

#[test]
fn test_unsigned_form_is_still_rewritten_in_full() {
    let original = form("", false);
    let saved = fill_and_save(&original, SaveOptions::full_rewrite()).expect("save");
    assert!(!saved.starts_with(&original), "no signature to keep: a full rewrite");
    assert_eq!(free_value(saved).as_deref(), Some("filled"));
}

/// A save does not change the editor: saving the same fill twice writes the
/// same incremental update.
#[test]
fn test_saving_a_signed_form_twice_writes_the_same_bytes() {
    let mut editor = DocumentEditor::from_bytes(certified()).expect("open");
    editor
        .set_form_field_value("free", FormFieldValue::Text("filled".into()))
        .expect("fill");
    let first = editor.save_to_bytes().expect("first save");
    let second = editor.save_to_bytes().expect("second save");
    assert!(first == second, "two saves of one fill differ");
}

/// A usage-rights signature (`/Perms /UR3`, Table 258) has no form field and
/// covers the file's bytes like any other: a default save keeps them.
#[test]
fn test_default_save_of_a_usage_rights_signed_form_keeps_the_signed_bytes() {
    let original = form("/Perms << /UR3 7 0 R >>", false);
    let saved = fill_and_save(&original, SaveOptions::full_rewrite()).expect("save");
    assert_keeps_signed_bytes(&original, &saved);
    assert_eq!(free_value(saved).as_deref(), Some("filled"));
}

/// An incremental save that cannot write an edit sends the caller to a full
/// rewrite; for a signed document it says how to ask for one.
#[test]
fn test_incremental_refusal_on_a_signed_file_names_the_opt_in() {
    let mut editor = DocumentEditor::from_bytes(approval_signed()).expect("open");
    editor.set_page_rotation(0, 90).expect("staged");
    let err = editor
        .save_to_bytes_with_options(SaveOptions::incremental())
        .expect_err("an incremental update cannot write a rotation");
    assert!(err.to_string().contains("allow_invalidating_signatures"), "{err}");
}
