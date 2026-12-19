//! A push button that goes to a named destination is a go-to action in the
//! same document (ISO 32000-1 §12.6.4.2, `/S /GoTo` with `/D`), not a remote
//! go-to (`/S /GoToR`, §12.6.4.3), which needs `/F` naming another file.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::form_fields::{FormAction, PushButtonWidget};
use pdf_oxide::writer::{FitMode, PdfWriter};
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

fn writer_with(action: FormAction) -> PdfWriter {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_push_button(
            PushButtonWidget::new("go", Rect::new(72.0, 600.0, 100.0, 24.0))
                .with_caption("Go")
                .with_action(action),
        );
    }
    writer
}

fn button_with(action: FormAction) -> Vec<u8> {
    writer_with(action).finish().expect("write the document")
}

/// A destination name that goes through the document's `/Names /Dests` name
/// tree is a byte string (ISO 32000-1 §12.3.2.3); a name object would be
/// looked up in the catalog's `/Dests` dictionary, which this writer does not
/// write.
#[test]
fn test_goto_named_button_writes_a_goto_action_with_a_string_destination() {
    let mut writer = writer_with(FormAction::GoToNamed {
        name: "chapter1".into(),
    });
    writer.add_named_destination("chapter1", 0, FitMode::Fit);
    let action = action_of(writer.finish().expect("write"), "go");
    assert_eq!(action.get("S"), Some(&Object::Name("GoTo".into())), "same-document go-to");
    assert_eq!(action.get("D"), Some(&Object::String(b"chapter1".to_vec())));
    assert!(!action.contains_key("F"), "a same-document action has no /F");
}

/// Like a link, a button that names a destination nobody registered is an
/// error, not a dead button in the file.
#[test]
fn test_goto_named_button_to_an_unregistered_name_is_refused() {
    let writer = writer_with(FormAction::GoToNamed {
        name: "nowhere".into(),
    });
    let err = writer
        .finish()
        .expect_err("an unregistered destination is refused");
    assert!(err.to_string().contains("nowhere"), "{err}");
}

/// Guard: the other button actions are unchanged by the go-to correction.
#[test]
fn test_other_button_actions_keep_their_action_types() {
    let reset = action_of(button_with(FormAction::ResetForm), "go");
    assert_eq!(reset.get("S"), Some(&Object::Name("ResetForm".into())));
    let uri = action_of(
        button_with(FormAction::Uri {
            uri: "https://example.com/".into(),
        }),
        "go",
    );
    assert_eq!(uri.get("S"), Some(&Object::Name("URI".into())));
}
