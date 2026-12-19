//! An annotation's default appearance names a font the document defines.
//!
//! §12.7.3.3: a `/DA` string's font "shall match a resource name in the Font
//! entry of the default resource dictionary", the interactive form's `/DR`.
//! Table 174 requires `/DA` on a FreeText annotation and Table 192 on a
//! Redact annotation with overlay text. A FreeText annotation named `/Helv`
//! in a document with no form fields, which then had no `/AcroForm` and so no
//! `/DR`; a Redact annotation with overlay text had no `/DA` at all.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

fn da_font(da: &[u8]) -> String {
    let da = String::from_utf8_lossy(da);
    let tokens: Vec<&str> = da.split_whitespace().collect();
    let tf = tokens
        .iter()
        .position(|t| *t == "Tf")
        .expect("no Tf in /DA");
    tokens[tf - 2].trim_start_matches('/').to_string()
}

fn check(build: impl FnOnce(&mut PdfWriter), subtype: &str) {
    let mut writer = PdfWriter::new();
    build(&mut writer);
    let doc = PdfDocument::from_bytes(writer.finish().unwrap()).unwrap();
    let annot = doc
        .get_annotations(0)
        .unwrap()
        .into_iter()
        .find(|a| a.subtype.as_deref() == Some(subtype))
        .expect("annotation");
    let Some(Object::String(da)) = annot.raw_dict.as_ref().unwrap().get("DA").cloned() else {
        panic!("{subtype} annotation has no /DA");
    };
    let font = da_font(&da);
    let catalog = doc.catalog().unwrap();
    let acroform = catalog
        .as_dict()
        .unwrap()
        .get("AcroForm")
        .map(|a| doc.resolve_object(a).unwrap())
        .unwrap_or_else(|| panic!("no /AcroForm to hold the /DR that defines /{font}"));
    let dr = doc
        .resolve_object(acroform.as_dict().unwrap().get("DR").expect("no /DR"))
        .unwrap();
    let fonts = doc
        .resolve_object(dr.as_dict().unwrap().get("Font").expect("no /DR /Font"))
        .unwrap();
    assert!(fonts.as_dict().unwrap().contains_key(&font), "/DR does not define /{font}");
}

#[test]
fn test_a_freetext_annotations_font_is_defined_without_form_fields() {
    check(
        |w| {
            w.add_page(612.0, 792.0)
                .textbox(Rect::new(72.0, 600.0, 200.0, 40.0), "A note");
        },
        "FreeText",
    );
}

#[test]
fn test_a_redaction_with_overlay_text_has_a_defined_default_appearance() {
    check(
        |w| {
            w.add_page(612.0, 792.0)
                .redact_with_text(Rect::new(72.0, 600.0, 200.0, 20.0), "REDACTED");
        },
        "Redact",
    );
}
