//! A certification at DocMDP P 2 permits only filling in fields, signing and
//! instantiating templates (ISO 32000-1 §12.8.2.2, Table 254); a FieldMDP
//! lock forbids any change to the fields it names (§12.8.2.4, Table 256),
//! and a partial name names that field and its descendants (§12.7.3.2).
//! Each forbidden change is refused unless the caller allows it.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::TextFieldWidget;

/// Fields `free` (5), `locked` (6), `grp` (7) with kid `child` (8), and a
/// signed signature field (9) whose signature is object 10. `perms` goes in
/// the catalog, `lock` in the signature field.
fn form(perms: &str, lock: &str) -> Vec<u8> {
    form_with(perms, lock, "/Widget", "(locked)")
}

/// [`form`] with the subtype and the name of the field `locked`; object 11 is the name `/Widget`
/// and object 12 the string `(locked)`.
fn form_with(perms: &str, lock: &str, subtype: &str, name: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 13];
    obj(
        &mut buf,
        &mut off,
        1,
        &format!(
            "<< /Type /Catalog /Pages 2 0 R {perms} \
             /AcroForm << /Fields [5 0 R 6 0 R 7 0 R 9 0 R] /SigFlags 3 >> >>"
        ),
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Annots [5 0 R 6 0 R 8 0 R 9 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    let text = |subtype: &str, name: &str, y: u32| {
        format!(
            "<< /Type /Annot /Subtype {subtype} /FT /Tx /T {name} /P 3 0 R \
             /Rect [100 {y} 300 {}] /DA (/Helv 12 Tf 0 g) >>",
            y + 20
        )
    };
    obj(&mut buf, &mut off, 5, &text("/Widget", "(free)", 700));
    obj(&mut buf, &mut off, 6, &text(subtype, name, 650));
    obj(&mut buf, &mut off, 7, "<< /FT /Tx /T (grp) /Kids [8 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Annot /Subtype /Widget /T (child) /Parent 7 0 R /P 3 0 R \
         /Rect [100 600 300 620] >>",
    );
    obj(
        &mut buf,
        &mut off,
        9,
        &format!(
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (sig) /V 10 0 R /P 3 0 R \
             /Rect [0 0 0 0] {lock} >>"
        ),
    );
    obj(
        &mut buf,
        &mut off,
        10,
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
         /ByteRange [0 10 20 10] /Contents <00> \
         /Reference [<< /Type /SigRef /TransformMethod /DocMDP \
         /TransformParams << /Type /TransformParams /P 2 /V /1.2 >> >>] >>",
    );
    obj(&mut buf, &mut off, 11, "/Widget");
    obj(&mut buf, &mut off, 12, "(locked)");
    write_xref(&mut buf, &off);
    buf
}

fn certified() -> DocumentEditor {
    DocumentEditor::from_bytes(form("/Perms << /DocMDP 10 0 R >>", "")).expect("open")
}

const LOCK: &str = "/Lock << /Type /SigFieldLock /Action /Include /Fields [(locked) (grp)] >>";

fn field_locked() -> DocumentEditor {
    DocumentEditor::from_bytes(form("", LOCK)).expect("open")
}

fn fill(editor: &mut DocumentEditor, name: &str) -> pdf_oxide::Result<()> {
    editor.set_form_field_value(name, FormFieldValue::Text("value".into()))
}

#[test]
fn test_certified_form_accepts_a_fill() {
    let mut editor = certified();
    fill(&mut editor, "free").expect("P 2 permits filling in a field");
    editor.save_to_bytes().expect("and saving the fill");
}

#[test]
fn test_fill_in_only_certification_refuses_a_new_text_field() {
    let mut editor = certified();
    // Allowed to break the signature, the save is refused by the
    // certification alone.
    editor.allow_invalidating_signatures(true);
    editor
        .add_form_field(0, TextFieldWidget::new("added", Rect::new(100.0, 500.0, 200.0, 20.0)))
        .expect("staged");
    assert_refused_by_certification(editor.save_to_bytes(), "P 2 does not permit adding a field");
}

/// Whether the certification permits a change is asked without the fields: a
/// form whose fields cannot be read does not hide what it says.
#[test]
fn test_a_certification_that_permits_nothing_is_named_though_the_fields_are_unreadable() {
    let mut file = form("/Perms << /DocMDP 10 0 R >>", "");
    for (from, to) in [
        (
            &b"/Fields [5 0 R 6 0 R 7 0 R 9 0 R]"[..],
            &b"/Fields /None                    "[..],
        ),
        (b"/P 2 /V", b"/P 1 /V"),
    ] {
        let at = file
            .windows(from.len())
            .position(|part| part == from)
            .expect("in the file");
        file[at..at + from.len()].copy_from_slice(to);
    }
    let mut editor = DocumentEditor::from_bytes(file).expect("open");
    assert_eq!(
        fill(&mut editor, "free")
            .expect_err("P 1 permits nothing")
            .to_string(),
        "Invalid operation: the document's DocMDP certification (P 1) permits no changes"
    );
}

/// The save failed, and for the certification, not for another reason.
fn assert_refused_by_certification(saved: pdf_oxide::Result<Vec<u8>>, why: &str) {
    let err = saved.expect_err(why);
    assert!(err.to_string().contains("DocMDP certification (P 2)"), "{why}: {err}");
}

#[test]
fn test_fill_in_only_certification_refuses_flattening_the_form() {
    let mut editor = certified();
    editor.allow_invalidating_signatures(true);
    editor.flatten_forms().expect("staged");
    assert_refused_by_certification(
        editor.save_to_bytes(),
        "P 2 does not permit flattening the form",
    );
}

#[test]
fn test_certification_override_allows_flattening() {
    let mut editor = certified();
    editor.allow_changes_certification_forbids(true);
    // Flattening needs a full rewrite, which the signature also forbids.
    editor.allow_invalidating_signatures(true);
    editor.flatten_forms().expect("staged");
    editor.save_to_bytes().expect("the caller allowed it");
}

#[test]
fn test_field_lock_accepts_a_fill_of_an_unlocked_field() {
    let mut editor = field_locked();
    fill(&mut editor, "free").expect("free is not locked");
    editor.save_to_bytes().expect("save");
}

#[test]
fn test_field_lock_on_a_parent_name_covers_its_kids() {
    let mut editor = field_locked();
    assert!(fill(&mut editor, "grp.child").is_err(), "a lock on 'grp' covers 'grp.child'");
}

#[test]
fn test_field_lock_refuses_removing_the_locked_field() {
    let mut editor = field_locked();
    let removed = editor.remove_form_field("locked");
    assert!(
        removed.is_err() || editor.save_to_bytes().is_err(),
        "removing a locked field changes it"
    );
}

#[test]
fn test_field_lock_refuses_flattening_the_locked_field() {
    // Any value may be an object of its own (§7.3.10).
    for (subtype, name) in [
        ("/Widget", "(locked)"),
        ("11 0 R", "(locked)"),
        ("/Widget", "12 0 R"),
    ] {
        let file = form_with("", LOCK, subtype, name);
        let mut editor = DocumentEditor::from_bytes(file).expect("open");
        editor.flatten_forms().expect("staged");
        let refused = editor.save_to_bytes().expect_err("a locked field changes");
        assert_eq!(
            refused.to_string(),
            "Invalid operation: flattening page 1 would change field 'locked', which a signed \
             field's FieldMDP lock covers"
        );
    }
}
