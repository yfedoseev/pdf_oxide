//! Property edits to a form field the document already had reach the saved
//! file.
//!
//! ISO 32000-1 §12.7.3.1 and Tables 220–222, 226, 229, 189: a field's flags
//! `/Ff`, tooltip `/TU`, `/MaxLen`, quadding `/Q` and default appearance
//! `/DA` live in the field dictionary; its widget's `/Rect`, `/MK` colours
//! and `/BS` width in the widget annotation. The editor's setters recorded
//! these and its own getters reported them, but the save wrote only a
//! changed value: every other edit was lost on reopen.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::extractors::forms::{FormExtractor, FormField};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// One page with a text field `name` that is its own widget, and a text
/// field `addr` whose widget is a separate kid.
fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 5 0 R] \
         /DA (/Helv 0 Tf 0 g) /DR << /Font << /Helv 7 0 R >> >> >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [4 0 R 6 0 R] >>",
        "<< /FT /Tx /T (name) /V (Ann) /Type /Annot /Subtype /Widget \
         /Rect [10 10 100 30] /P 3 0 R >>",
        "<< /FT /Tx /T (addr) /V (Main St) /Kids [6 0 R] >>",
        "<< /Parent 5 0 R /Type /Annot /Subtype /Widget /Rect [10 50 100 70] /P 3 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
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

/// Set every property on `field`, save, and return the saved file.
fn edit_and_save(field: &str, incremental: bool) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.pdf");
    std::fs::write(&input, pdf()).unwrap();
    let mut editor = DocumentEditor::open(&input).unwrap();
    editor.set_form_field_readonly(field, true).unwrap();
    editor.set_form_field_tooltip(field, "Hint").unwrap();
    editor.set_form_field_max_length(field, 12).unwrap();
    editor.set_form_field_alignment(field, 1).unwrap();
    editor
        .set_form_field_default_appearance(field, "/Helv 9 Tf 1 0 0 rg")
        .unwrap();
    editor
        .set_form_field_background_color(field, [1.0, 1.0, 0.0])
        .unwrap();
    editor
        .set_form_field_border_color(field, [0.0, 0.0, 1.0])
        .unwrap();
    editor.set_form_field_border_width(field, 2.0).unwrap();
    editor
        .set_form_field_rect(field, Rect::new(20.0, 120.0, 150.0, 30.0))
        .unwrap();
    if incremental {
        let output = dir.path().join("out.pdf");
        editor
            .save_with_options(&output, SaveOptions::incremental())
            .unwrap();
        std::fs::read(&output).unwrap()
    } else {
        editor.save_to_bytes().unwrap()
    }
}

fn numbers(o: Option<&Object>) -> Vec<f64> {
    o.and_then(|o| o.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_real().or_else(|| v.as_integer().map(|i| i as f64)))
                .collect()
        })
        .unwrap_or_default()
}

/// The widget annotation of `field` in the saved file: its `/Rect`, `/MK`
/// `/BG` and `/BC`, and `/BS` `/W`.
fn widget(doc: &PdfDocument, field: &str) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let annots = doc.get_annotations(0).unwrap();
    let w = annots
        .iter()
        .filter(|a| a.subtype.as_deref() == Some("Widget"))
        .find(|a| {
            let raw = a.raw_dict.as_ref().unwrap();
            match field {
                // `name` is its own widget; `addr`'s widget is its only kid.
                "name" => raw.get("T").and_then(|t| t.as_string()) == Some(&b"name"[..]),
                _ => raw.contains_key("Parent"),
            }
        })
        .expect("widget");
    let raw = w.raw_dict.as_ref().unwrap();
    let sub = |key: &str| {
        raw.get(key)
            .and_then(|d| match d {
                Object::Reference(r) => doc.load_object(*r).ok(),
                other => Some(other.clone()),
            })
            .and_then(|d| d.as_dict().cloned())
            .unwrap_or_default()
    };
    let (mk, bs) = (sub("MK"), sub("BS"));
    (
        numbers(raw.get("Rect")),
        numbers(mk.get("BG")),
        numbers(mk.get("BC")),
        numbers(bs.get("W").map(|w| Object::Array(vec![w.clone()])).as_ref()),
    )
}

fn check(field: &str) {
    for incremental in [false, true] {
        let bytes = edit_and_save(field, incremental);
        let doc = PdfDocument::from_bytes(bytes).unwrap();
        let fields: Vec<FormField> = FormExtractor::extract_fields(&doc).unwrap();
        let f = fields.iter().find(|f| f.full_name == field).expect("field");
        let case = format!("{field}, incremental {incremental}");
        assert_eq!(f.flags.map(|v| v & 1), Some(1), "read-only, {case}");
        assert_eq!(f.tooltip.as_deref(), Some("Hint"), "{case}");
        assert_eq!(f.max_length, Some(12), "{case}");
        assert_eq!(f.alignment, Some(1), "{case}");
        assert_eq!(f.default_appearance.as_deref(), Some("/Helv 9 Tf 1 0 0 rg"), "{case}");
        // The value is untouched.
        let value = format!("{:?}", f.value);
        assert!(value.contains(if field == "name" { "Ann" } else { "Main St" }), "{case}");

        let (rect, bg, bc, w) = widget(&doc, field);
        assert_eq!(rect, vec![20.0, 120.0, 170.0, 150.0], "{case}");
        assert_eq!(bg, vec![1.0, 1.0, 0.0], "{case}");
        assert_eq!(bc, vec![0.0, 0.0, 1.0], "{case}");
        assert_eq!(w, vec![2.0], "{case}");
    }
}

#[test]
fn test_merged_field_property_edits_are_saved() {
    check("name");
}

#[test]
fn test_kid_widget_field_property_edits_are_saved() {
    check("addr");
}
