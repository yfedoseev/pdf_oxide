//! The flags of a submit-form action sit at the bits Table 237 of ISO
//! 32000-1 gives them, and the method names say what they do: `html()` sets
//! ExportFormat (bit 3), `fdf()` leaves it clear, `pdf()` sets SubmitPDF (bit 9).

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::form_fields::{FormAction, PushButtonWidget, SubmitFormFlags};
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

fn resolve(doc: &PdfDocument, obj: &Object) -> Object {
    match obj {
        Object::Reference(r) => doc.load_object(*r).expect("load"),
        other => other.clone(),
    }
}

/// The `/A` action dictionary of the field named `name`, found on the field or
/// on one of its widget kids.
fn action_of(bytes: Vec<u8>, name: &str) -> HashMap<String, Object> {
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    let root = resolve(&doc, doc.trailer().as_dict().unwrap().get("Root").unwrap());
    let acro = resolve(&doc, root.as_dict().unwrap().get("AcroForm").expect("AcroForm"));
    let fields = resolve(&doc, acro.as_dict().unwrap().get("Fields").expect("Fields"));
    for f in fields.as_array().expect("fields array") {
        let field = resolve(&doc, f);
        let d = field.as_dict().expect("field dict");
        let named = matches!(d.get("T"), Some(Object::String(s)) if s == name.as_bytes());
        if !named {
            continue;
        }
        let mut candidates = vec![d.clone()];
        if let Some(kids) = d.get("Kids") {
            let kids = resolve(&doc, kids);
            for k in kids.as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
                candidates.push(resolve(&doc, k).as_dict().expect("kid").clone());
            }
        }
        for c in candidates {
            if let Some(a) = c.get("A") {
                return resolve(&doc, a).as_dict().expect("action dict").clone();
            }
        }
    }
    panic!("no /A action found for field {name}");
}

fn button_with(action: FormAction) -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_push_button(
            PushButtonWidget::new("go", Rect::new(72.0, 600.0, 100.0, 24.0))
                .with_caption("Go")
                .with_action(action),
        );
    }
    writer.finish().expect("write the document")
}

#[test]
fn test_submit_pdf_button_writes_the_submit_pdf_flag_bit() {
    let action = action_of(
        button_with(FormAction::SubmitForm {
            url: "https://example.com/submit".into(),
            flags: SubmitFormFlags::pdf(),
        }),
        "go",
    );
    assert_eq!(action.get("S"), Some(&Object::Name("SubmitForm".into())));
    assert_eq!(action.get("Flags"), Some(&Object::Integer(1 << 8)));
}

/// An FDF submission has the ExportFormat bit clear; an HTML one has it set
/// (Table 237, bit 3 = value 4).
#[test]
fn test_submit_html_button_sets_the_export_format_bit_and_fdf_clears_it() {
    let html = action_of(
        button_with(FormAction::SubmitForm {
            url: "https://example.com/submit".into(),
            flags: SubmitFormFlags::html(),
        }),
        "go",
    );
    assert_eq!(html.get("Flags"), Some(&Object::Integer(1 << 2)));
    let fdf = action_of(
        button_with(FormAction::SubmitForm {
            url: "https://example.com/submit".into(),
            flags: SubmitFormFlags::fdf(),
        }),
        "go",
    );
    let fdf_flags = fdf.get("Flags").and_then(|o| o.as_integer()).unwrap_or(0);
    assert_eq!(fdf_flags & (1 << 2), 0, "FDF is the clear state of ExportFormat");
}
