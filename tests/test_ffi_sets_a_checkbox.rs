//! A checkbox can be set through the C ABI.
//!
//! `document_editor_set_form_field_value` takes a string and stores it as a
//! text value, which is not what a check box holds: ISO 32000-1:2008 §12.7.4.2.3
//! makes a check box's value the name of its on state (or `/Off`). No FFI
//! binding could tick a box — Ruby's `set_form_field(name, true)` called a
//! function that does not exist. `document_editor_set_form_field_checked` sets
//! it.

mod common;

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::ffi::*;
use std::ffi::CString;

/// One page with the check box `agree`, off, whose on state is `/Yes`.
fn with_checkbox() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    common::obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>",
    );
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Annots [5 0 R] >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (agree) /V /Off /AS /Off \
         /Rect [72 600 90 618] /P 3 0 R /AP << /N << /Yes 6 0 R /Off 7 0 R >> >> >>",
    );
    common::stream(&mut buf, &mut off, 6, b"0 0 18 18 re f");
    common::stream(&mut buf, &mut off, 7, b"");
    common::write_xref(&mut buf, &off);
    buf
}

fn checked_after(set: bool) -> (i32, FormFieldValue) {
    let bytes = with_checkbox();
    let mut err = -1;
    let editor = document_editor_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!editor.is_null(), "open: {err}");
    let name = CString::new("agree").unwrap();
    let rc = document_editor_set_form_field_checked(editor, name.as_ptr(), set, &mut err);
    assert_eq!((rc, err), (0, 0));
    let mut len = 0usize;
    let out = document_editor_save_to_bytes(editor, &mut len, &mut err);
    assert!(!out.is_null(), "save: {err}");
    let saved = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
    free_bytes(out);
    document_editor_free(editor);

    let mut reopened = DocumentEditor::from_bytes(saved).expect("reopen");
    let field = reopened
        .get_form_fields()
        .expect("fields")
        .into_iter()
        .find(|f| f.name() == "agree")
        .expect("agree");
    (rc, field.value())
}

#[test]
fn test_a_checkbox_is_ticked_through_the_c_abi() {
    assert_eq!(checked_after(true).1, FormFieldValue::Boolean(true));
}

#[test]
fn test_a_checkbox_is_cleared_through_the_c_abi() {
    assert_eq!(checked_after(false).1, FormFieldValue::Boolean(false));
}

#[test]
fn test_setting_a_checkbox_refuses_a_null_name() {
    let bytes = with_checkbox();
    let mut err = -1;
    let editor = document_editor_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert_eq!(
        document_editor_set_form_field_checked(editor, std::ptr::null(), true, &mut err),
        -1
    );
    assert_eq!(err, 1);
    document_editor_free(editor);
}
