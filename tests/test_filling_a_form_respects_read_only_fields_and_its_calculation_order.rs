//! Filling a form respects what the form says of its fields.
//!
//! ISO 32000-1:2008 Table 221: a field with the ReadOnly flag (bit 1 of
//! `/Ff`, which Table 220 makes inheritable) is one "the user may not change
//! the value of"; the flag marks values that are "computed or imported from a
//! database". The user the flag means is the person filling the form in a
//! viewer; a program that fills it is what such values come from, so
//! `set_form_field_value` sets a read-only field and keeps its flag, as
//! importing form data does. A caller that wants the flag enforced asks with
//! `set_form_field_value_unless_read_only`, which refuses the field.
//!
//! Table 218: `/CO` lists the fields with calculation actions, in the order
//! they run "when the value of any field changes". This library runs no
//! JavaScript, so a fill leaves those fields as they were; a save that does
//! so says which ones, rather than leaving stale totals unmentioned.
//!
//! Table 220: `/FT` and `/V` are inheritable, so a kid that carries only `/T`
//! and `/Rect` under a parent with `/FT /Tx` is a text field and is filled.

mod common;

use common::{obj, write_xref};
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;

/// A page with three widgets: `plain` (5), `fixed` (6, `/Ff` from `fixed_ff`)
/// and `group.kid` (8, a kid of 7 that takes `/FT`, `/V` and `/Ff` from it).
/// `form` goes in the AcroForm dictionary (object 4).
fn form(fixed_ff: u32, group: &str, form: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 9];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 4 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Annots [5 0 R 6 0 R 8 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Fields [5 0 R 6 0 R 7 0 R] /DA (/Helv 0 Tf 0 g) {form} >>"),
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (plain) /V (a) /Rect [10 10 100 30] \
         /P 3 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        &format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (fixed) /V (b) /Ff {fixed_ff} \
             /Rect [10 40 100 60] /P 3 0 R >>"
        ),
    );
    obj(
        &mut buf,
        &mut off,
        7,
        &format!("<< /FT /Tx /T (group) /V (c) {group} /Kids [8 0 R] >>"),
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Annot /Subtype /Widget /T (kid) /Parent 7 0 R /Rect [10 70 100 90] \
         /P 3 0 R >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn text(s: &str) -> FormFieldValue {
    FormFieldValue::Text(s.into())
}

#[test]
fn test_a_read_only_field_is_filled_by_code_and_keeps_its_flag() {
    let mut editor = DocumentEditor::from_bytes(form(1, "", "")).expect("open");
    editor
        .set_form_field_value("fixed", text("new"))
        .expect("a program fills a ReadOnly field");
    let saved = editor.save_to_bytes().expect("save");
    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("reopen");
    let fields = pdf_oxide::extractors::forms::FormExtractor::extract_fields(&doc).expect("fields");
    let fixed = fields
        .iter()
        .find(|f| f.full_name == "fixed")
        .expect("field");
    assert_eq!(fixed.value, pdf_oxide::extractors::forms::FieldValue::Text("new".into()));
    assert_eq!(fixed.flags.unwrap_or(0) & 1, 1, "still read-only for the form's user");
}

#[test]
fn test_a_read_only_field_is_refused_when_the_caller_asks_for_the_flag() {
    let mut editor = DocumentEditor::from_bytes(form(1, "", "")).expect("open");
    let refused = editor.set_form_field_value_unless_read_only("fixed", text("new"));
    let message = refused
        .expect_err("a ReadOnly field is refused")
        .to_string();
    assert!(message.contains("read-only"), "the error names the flag: {message}");
    editor
        .set_form_field_value_unless_read_only("plain", text("new"))
        .expect("a field without the flag is filled");
}

#[test]
fn test_a_field_whose_parent_is_read_only_is_refused_when_the_caller_asks() {
    let mut editor = DocumentEditor::from_bytes(form(0, "/Ff 1", "")).expect("open");
    assert!(editor
        .set_form_field_value_unless_read_only("group.kid", text("new"))
        .is_err());
    editor
        .set_form_field_value("group.kid", text("new"))
        .expect("and filled when it does not");
}

#[test]
fn test_a_read_only_field_is_filled_once_the_flag_is_cleared() {
    let mut editor = DocumentEditor::from_bytes(form(1, "", "")).expect("open");
    editor
        .set_form_field_readonly("fixed", false)
        .expect("clear the flag");
    editor
        .set_form_field_value("fixed", text("new"))
        .expect("then fill it");
    editor
        .set_form_field_readonly("fixed", true)
        .expect("and set it again");
    let saved = editor.save_to_bytes().expect("save");
    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("reopen");
    let fields = pdf_oxide::extractors::forms::FormExtractor::extract_fields(&doc).expect("fields");
    let fixed = fields
        .iter()
        .find(|f| f.full_name == "fixed")
        .expect("field");
    assert_eq!(fixed.value, pdf_oxide::extractors::forms::FieldValue::Text("new".into()));
    assert_eq!(fixed.flags.unwrap_or(0) & 1, 1, "still read-only");
}

#[test]
fn test_importing_form_data_sets_a_read_only_field() {
    let mut editor = DocumentEditor::from_bytes(form(1, "", "")).expect("open");
    let fdf = b"%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [2 0 R] >> >>\nendobj\n\
                2 0 obj\n<< /T (fixed) /V (imported) >>\nendobj\n";
    let report = editor.import_form_data_fdf_bytes(fdf).expect("import");
    assert_eq!(report.applied, 1, "imported values are what the flag is for");
}

#[test]
fn test_a_kid_that_inherits_its_type_and_value_is_read_and_filled() {
    let mut editor = DocumentEditor::from_bytes(form(0, "", "")).expect("open");
    editor
        .set_form_field_value("group.kid", text("new"))
        .expect("an inherited text field is filled");
    let saved = editor.save_to_bytes().expect("save");
    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("reopen");
    let fields = pdf_oxide::extractors::forms::FormExtractor::extract_fields(&doc).expect("fields");
    let kid = fields
        .iter()
        .find(|f| f.full_name == "group.kid")
        .expect("the kid is a field");
    assert_eq!(kid.field_type, pdf_oxide::extractors::forms::FieldType::Text);
    assert_eq!(kid.value, pdf_oxide::extractors::forms::FieldValue::Text("new".into()));
}

#[test]
fn test_a_fill_of_a_form_with_calculated_fields_says_they_were_not_recomputed() {
    let mut editor = DocumentEditor::from_bytes(form(0, "", "/CO [6 0 R]")).expect("open");
    editor
        .set_form_field_value("plain", text("new"))
        .expect("fill");
    editor.save_to_bytes().expect("save");
    let warnings = editor.flatten_warnings().join("\n");
    assert!(
        warnings.contains("fixed") && warnings.contains("/CO"),
        "the calculated field left as it was is reported: {warnings:?}"
    );
}

#[test]
fn test_a_fill_of_a_form_without_calculated_fields_reports_nothing() {
    let mut editor = DocumentEditor::from_bytes(form(0, "", "")).expect("open");
    editor
        .set_form_field_value("plain", text("new"))
        .expect("fill");
    editor.save_to_bytes().expect("save");
    assert!(editor.flatten_warnings().is_empty(), "{:?}", editor.flatten_warnings());
}
