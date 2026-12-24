//! A field may have a widget on several pages (§12.7.3.1). Flattening the form
//! of one page draws its widgets into it; a field with another widget left
//! stays in the form, and one without leaves it.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// Two pages (3 and 4). Field 5 has a widget on each, by way of the field 9
/// below it; field 8 only one on the first.
fn form() -> Vec<u8> {
    let page = |widgets: &str| {
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] /Annots [{widgets}] >>")
    };
    let widget =
        |entries: &str| format!("<< /Type /Annot /Subtype /Widget /Rect [9 9 60 30] {entries} >>");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 8 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        page("6 0 R 8 0 R"),
        page("7 0 R"),
        "<< /FT /Tx /T (both) /Kids [9 0 R] >>".to_string(),
        widget("/Parent 9 0 R /P 3 0 R"),
        widget("/Parent 9 0 R /P 4 0 R"),
        widget("/FT /Tx /T (first) /P 3 0 R"),
        "<< /T (below) /Parent 5 0 R /Kids [6 0 R 7 0 R] >>".to_string(),
    ];
    let objects: Vec<_> = (1..)
        .zip(objects)
        .map(|(id, body)| (id, 0, body.into_bytes()))
        .collect();
    build_pdf_from_objects(&objects)
}

/// The object numbers of the fields left once the forms of `pages` are flat.
fn fields_left(pages: &[usize]) -> Vec<u32> {
    let mut editor = DocumentEditor::from_bytes(form()).unwrap();
    for &page in pages {
        editor.flatten_forms_on_page(page).unwrap();
    }
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let catalog = doc.catalog().unwrap();
    let Some(form) = catalog.as_dict().unwrap().get("AcroForm") else {
        return Vec::new();
    };
    let form = doc.resolve_object(form).unwrap();
    let fields = form.as_dict().unwrap()["Fields"].as_array().unwrap();
    fields
        .iter()
        .filter_map(Object::as_reference)
        .map(|field| field.id)
        .collect()
}

#[test]
fn test_a_field_with_a_widget_left_stays_in_the_form() {
    assert_eq!(fields_left(&[]), [5, 8]);
    assert_eq!(fields_left(&[0]), [5]);
    assert_eq!(fields_left(&[1]), [5, 8]);
    assert!(fields_left(&[0, 1]).is_empty());
}
