//! Edits added through the editor save in a stable order, and new form fields
//! list in a stable order.
//!
//! Three more `HashMap` iterations reached the editor's output:
//!
//! - the Base-14 font objects written for overlay text were emitted by
//!   iterating the map of font name to object id;
//! - the objects the full save writes last — new objects no page or resource
//!   walk reached — were collected from `modified_objects` unsorted;
//! - `get_form_fields` appended newly added fields by iterating the map of
//!   modified fields, so the same edits listed their fields in a different
//!   order per editor.
//!
//! ISO 32000-1:2008 §7.3.7 gives dictionary entries no order, so none of these
//! may depend on one. Each editor below is fresh, so each has differently
//! seeded maps.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{FontSpec, TextContent, TextStyle};
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::TextFieldWidget;

fn source() -> Vec<u8> {
    common::one_page("BT /F1 12 Tf 72 720 Td (Original) Tj ET")
}

/// Overlay text in four Base-14 faces the page does not declare.
fn edited_with_overlay() -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(source()).expect("open");
    let mut page = editor.get_page(0).expect("page");
    for (i, font) in [
        FontSpec::times(12.0),
        FontSpec::courier(12.0),
        FontSpec::new("Helvetica-Bold", 12.0),
        FontSpec::new("Times-Bold", 12.0),
    ]
    .into_iter()
    .enumerate()
    {
        let y = 600.0 - 30.0 * i as f32;
        page.add_text(TextContent::new(
            format!("Line {i}"),
            Rect::new(72.0, y, 200.0, 14.0),
            font,
            TextStyle::new(),
        ));
    }
    editor.save_page(page).expect("save_page");
    editor.save_to_bytes().expect("save")
}

fn editor_with_fields() -> DocumentEditor {
    let mut editor = DocumentEditor::from_bytes(source()).expect("open");
    for (i, name) in ["delta", "alpha", "charlie", "bravo", "echo"]
        .iter()
        .enumerate()
    {
        let y = 600.0 - 30.0 * i as f32;
        editor
            .add_form_field(0, TextFieldWidget::new(*name, Rect::new(72.0, y, 200.0, 20.0)))
            .expect("add field");
    }
    editor
}

#[test]
fn test_overlay_text_in_several_fonts_saves_byte_identically() {
    let first = edited_with_overlay();
    for i in 1..8 {
        assert!(edited_with_overlay() == first, "save {i} differs from save 0");
    }
}

#[test]
fn test_new_form_fields_save_byte_identically() {
    let first = editor_with_fields().save_to_bytes().expect("save");
    for i in 1..8 {
        let again = editor_with_fields().save_to_bytes().expect("save");
        assert!(again == first, "save {i} differs from save 0");
    }
}

#[test]
fn test_new_form_fields_list_in_a_stable_order() {
    let names = |mut e: DocumentEditor| -> Vec<String> {
        e.get_form_fields()
            .expect("fields")
            .iter()
            .map(|f| f.name().to_string())
            .collect()
    };
    let first = names(editor_with_fields());
    assert_eq!(first.len(), 5, "{first:?}");
    for _ in 1..8 {
        assert_eq!(names(editor_with_fields()), first);
    }
}
