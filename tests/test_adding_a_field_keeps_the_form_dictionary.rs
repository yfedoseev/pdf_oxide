//! Adding a field to a document that already has a form keeps the form's
//! own entries.
//!
//! ISO 32000-1 §12.7.2, Table 218: the interactive form dictionary carries
//! `/Fields`, `/SigFlags`, `/CO`, `/DR`, `/DA`, `/Q` and `/XFA` besides
//! `/NeedAppearances`. Adding a field rebuilt the dictionary from scratch:
//! `/SigFlags`, `/CO` and `/XFA` were dropped, `/DR` was replaced (so the
//! existing fields' `/DA` named fonts it no longer held), and with an inline
//! form dictionary every existing field fell out of `/Fields`.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::form_fields::TextFieldWidget;
use pdf_oxide::PdfDocument;

/// One page with the text field `old` (object 4) in a form that has
/// `/SigFlags`, `/CO`, `/XFA`, `/Q` and a font `/F9` in `/DR`; the form
/// dictionary is inline when `inline_form` is set, else object 7.
fn pdf(inline_form: bool) -> Vec<u8> {
    let form = "<< /Fields [4 0 R] /SigFlags 3 /CO [4 0 R] /XFA 6 0 R /Q 1 \
                /DA (/F9 10 Tf 0 g) /DR << /Font << /F9 5 0 R >> >> >>";
    let catalog = if inline_form {
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm {form} >>")
    } else {
        "<< /Type /Catalog /Pages 2 0 R /AcroForm 7 0 R >>".to_string()
    };
    let objects = [
        catalog,
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>".to_string(),
        "<< /FT /Tx /T (old) /V (kept) /DA (/F9 10 Tf 0 g) /Type /Annot /Subtype /Widget \
         /Rect [10 10 100 30] /P 3 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_string(),
        "<< /Length 7 >>\nstream\n<xdp/>\n\nendstream".to_string(),
        form.to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The saved form dictionary, its entries resolved one level.
fn saved_form(inline_form: bool) -> (PdfDocument, std::collections::HashMap<String, Object>) {
    let mut editor = DocumentEditor::from_bytes(pdf(inline_form)).unwrap();
    editor
        .add_form_field(0, TextFieldWidget::new("added", Rect::new(10.0, 60.0, 90.0, 20.0)))
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let catalog = doc.catalog().unwrap();
    let form = doc
        .resolve_object(catalog.as_dict().unwrap().get("AcroForm").unwrap())
        .unwrap();
    let form = form.as_dict().unwrap().clone();
    (doc, form)
}

#[test]
fn test_adding_a_field_keeps_the_forms_entries() {
    for inline_form in [false, true] {
        let (doc, form) = saved_form(inline_form);
        let case = format!("inline {inline_form}");
        assert_eq!(form.get("SigFlags"), Some(&Object::Integer(3)), "{case}");
        assert_eq!(form.get("Q"), Some(&Object::Integer(1)), "{case}");
        assert!(form.contains_key("CO"), "{case}");
        assert!(form.contains_key("XFA"), "{case}");
        assert_eq!(
            form.get("DA").and_then(|d| d.as_string()),
            Some(&b"/F9 10 Tf 0 g"[..]),
            "{case}"
        );
        // The existing fields' font is still in /DR.
        let dr = doc.resolve_object(form.get("DR").unwrap()).unwrap();
        let fonts = doc
            .resolve_object(dr.as_dict().unwrap().get("Font").unwrap())
            .unwrap();
        assert!(fonts.as_dict().unwrap().contains_key("F9"), "{case}");
    }
}

#[test]
fn test_adding_a_field_keeps_the_existing_fields() {
    for inline_form in [false, true] {
        let (doc, _) = saved_form(inline_form);
        let mut names: Vec<String> =
            pdf_oxide::extractors::forms::FormExtractor::extract_fields(&doc)
                .unwrap()
                .into_iter()
                .map(|f| f.full_name)
                .collect();
        names.sort();
        assert_eq!(names, vec!["added".to_string(), "old".to_string()], "inline {inline_form}");
    }
}
