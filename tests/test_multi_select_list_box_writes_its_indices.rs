//! A multi-select list box writes the indices of its selected options.
//!
//! Table 231: a choice field's `/I` — the ascending zero-based indices into
//! `/Opt` of the selected options — "shall be used when … the value of the
//! choice field is an array". The list box writer put the array in `/V` and
//! never wrote `/I`.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{ListBoxWidget, PdfWriter};
use pdf_oxide::PdfDocument;

#[test]
fn test_selected_options_are_indexed_in_order() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_list_box(
            ListBoxWidget::new("interests", Rect::new(72.0, 400.0, 150.0, 80.0))
                .with_options(vec!["Sports", "Music", "Art", "Technology"])
                .multi_select()
                .with_values(vec!["Art", "Sports"]),
        );
    }
    let doc = PdfDocument::from_bytes(writer.finish().unwrap()).unwrap();
    let catalog = doc.catalog().unwrap();
    let acroform = doc
        .resolve_object(catalog.as_dict().unwrap().get("AcroForm").unwrap())
        .unwrap();
    let fields = acroform
        .as_dict()
        .unwrap()
        .get("Fields")
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    let field = doc.resolve_object(&fields[0]).unwrap();
    let field = field.as_dict().unwrap();
    assert_eq!(
        field.get("I"),
        Some(&Object::Array(vec![Object::Integer(0), Object::Integer(2)])),
        "no /I, or not the ascending indices of Sports and Art"
    );
}
