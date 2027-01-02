//! Fields of different parents may have the same partial name; a field is told by its fully
//! qualified name (ISO 32000-1:2008 §12.7.3.2).

mod common;

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn form() -> Vec<u8> {
    let widget = |parent: u32, y: u32, value: &str| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V ({value}) /DA (/Helv 12 Tf 0 g) \
             /Parent {parent} 0 R /P 3 0 R /F 4 /Rect [20 {y} 180 {}] >>",
            y + 20
        )
    };
    let extra = [
        "<< /T (buyer) /Kids [8 0 R] >>".to_string(),
        "<< /T (seller) /Kids [9 0 R] >>".to_string(),
        widget(6, 120, "Ann"),
        widget(7, 20, "Ben"),
    ];
    let form = "/AcroForm << /Fields [6 0 R 7 0 R] /DR << /Font << /Helv 5 0 R >> >> \
                /DA (/Helv 12 Tf 0 g) >>";
    common::sized_page("", (200.0, 200.0), "/Annots [8 0 R 9 0 R]", form, &extra)
}

#[test]
fn test_flattening_draws_a_new_value_in_its_own_field_only() {
    let mut editor = DocumentEditor::from_bytes(form()).expect("editor");
    let value = FormFieldValue::Text("Eve".to_string());
    editor
        .set_form_field_value("buyer.name", value)
        .expect("set");
    editor.flatten_forms().expect("flattened");
    let saved = editor.save_to_bytes().expect("saved");
    let text = PdfDocument::from_bytes(saved)
        .expect("document")
        .extract_text(0);
    let words = text.expect("text");
    assert_eq!(words.split_whitespace().collect::<Vec<_>>(), ["Eve", "Ben"]);
}
