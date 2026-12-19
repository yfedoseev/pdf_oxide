//! A choice field whose Sort flag is set has its options written in sorted
//! order. ISO 32000-1 §12.7.4.4, Table 230 (bit 20): the flag "is intended for
//! use by writers, not by readers. Conforming readers shall display the options
//! in the order in which they occur in the Opt array" — so a writer that sets
//! the flag must have sorted the array itself.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::form_fields::{ChoiceOption, ComboBoxWidget, ListBoxWidget};
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

const SORT_BIT: i64 = 1 << 19;

fn plain_pdf() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    {
        let page = builder.page(PageSize::Letter);
        page.at(72.0, 720.0).text("choice page").done();
    }
    builder.build().expect("build plain pdf")
}

fn resolve(doc: &PdfDocument, obj: &Object) -> Object {
    match obj {
        Object::Reference(r) => doc.load_object(*r).expect("load"),
        other => other.clone(),
    }
}

/// The dictionary of the top-level field named `name`.
fn field_dict(bytes: Vec<u8>, name: &str) -> HashMap<String, Object> {
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    let root = resolve(&doc, doc.trailer().as_dict().unwrap().get("Root").unwrap());
    let acro = resolve(&doc, root.as_dict().unwrap().get("AcroForm").expect("AcroForm"));
    let fields = resolve(&doc, acro.as_dict().unwrap().get("Fields").expect("Fields"));
    for f in fields.as_array().expect("fields array") {
        let field = resolve(&doc, f);
        let d = field.as_dict().expect("field dict");
        if matches!(d.get("T"), Some(Object::String(s)) if s == name.as_bytes()) {
            return d.clone();
        }
    }
    panic!("no field {name}");
}

/// `/Opt` as (export, display) text pairs.
fn opt_pairs(dict: &HashMap<String, Object>) -> Vec<(String, String)> {
    let text = |o: &Object| String::from_utf8_lossy(o.as_string().expect("string")).into_owned();
    dict.get("Opt")
        .and_then(|o| o.as_array())
        .expect("/Opt")
        .iter()
        .map(|o| match o {
            Object::Array(pair) => (text(&pair[0]), text(&pair[1])),
            s => (text(s), text(s)),
        })
        .collect()
}

fn displays(dict: &HashMap<String, Object>) -> Vec<String> {
    opt_pairs(dict).into_iter().map(|(_, d)| d).collect()
}

fn save_with(add: impl FnOnce(&mut DocumentEditor)) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(plain_pdf()).expect("open");
    add(&mut editor);
    editor.save_to_bytes().expect("save")
}

fn rect() -> Rect {
    Rect::new(72.0, 600.0, 120.0, 20.0)
}

#[test]
fn test_sorted_combo_box_writes_options_in_sorted_order() {
    let bytes = save_with(|e| {
        e.add_form_field(
            0,
            ComboBoxWidget::new("fruit", rect())
                .with_options(vec!["Zebra", "Apple", "Mango"])
                .sorted(),
        )
        .expect("add combo");
    });
    let d = field_dict(bytes, "fruit");
    assert_eq!(displays(&d), ["Apple", "Mango", "Zebra"]);
    let ff = d.get("Ff").and_then(|o| o.as_integer()).expect("/Ff");
    assert_ne!(ff & SORT_BIT, 0, "the Sort flag records what the writer did");
}

#[test]
fn test_sorted_list_box_writes_options_sorted_and_indices_into_the_sorted_array() {
    let bytes = save_with(|e| {
        e.add_form_field(
            0,
            ListBoxWidget::new("fruits", rect())
                .with_options(vec!["Zebra", "Apple", "Mango"])
                .multi_select()
                .with_values(vec!["Mango", "Zebra"])
                .sorted(),
        )
        .expect("add list");
    });
    let d = field_dict(bytes, "fruits");
    assert_eq!(displays(&d), ["Apple", "Mango", "Zebra"]);
    let ff = d.get("Ff").and_then(|o| o.as_integer()).expect("/Ff");
    assert_ne!(ff & SORT_BIT, 0);
    let indices: Vec<i64> = d
        .get("I")
        .and_then(|o| o.as_array())
        .expect("/I")
        .iter()
        .filter_map(|o| o.as_integer())
        .collect();
    assert_eq!(indices, [1, 2], "Mango and Zebra in the sorted array");
}

#[test]
fn test_sorting_is_by_display_text_and_keeps_each_pair_together() {
    let bytes = save_with(|e| {
        e.add_form_field(
            0,
            ComboBoxWidget::new("pairs", rect())
                .with_choice_options(vec![
                    ChoiceOption::new_with_export("Zebra", "a-export"),
                    ChoiceOption::new_with_export("Apple", "z-export"),
                    ChoiceOption::new_with_export("Mango", "m-export"),
                ])
                .sorted(),
        )
        .expect("add combo");
    });
    let d = field_dict(bytes, "pairs");
    let expect = [
        ("z-export", "Apple"),
        ("m-export", "Mango"),
        ("a-export", "Zebra"),
    ]
    .map(|(e, d)| (e.to_string(), d.to_string()));
    assert_eq!(opt_pairs(&d), expect, "ordered by what the user sees");
}

/// Guard: without the Sort flag the writer keeps the caller's order.
#[test]
fn test_unsorted_choice_fields_keep_the_given_order() {
    let bytes = save_with(|e| {
        e.add_form_field(
            0,
            ComboBoxWidget::new("plain", rect()).with_options(vec!["Zebra", "Apple", "Mango"]),
        )
        .expect("add combo");
    });
    let d = field_dict(bytes, "plain");
    assert_eq!(displays(&d), ["Zebra", "Apple", "Mango"]);
    let ff = d.get("Ff").and_then(|o| o.as_integer()).expect("/Ff");
    assert_eq!(ff & SORT_BIT, 0);
}
