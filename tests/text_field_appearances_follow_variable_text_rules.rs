//! A text field's regenerated appearance follows the variable-text rules.
//!
//! ISO 32000-1:2008 §12.7.3.3: the appearance of a field with variable text
//! encloses its text in `/Tx BMC … EMC`, sets it in the `/DA` font, size and
//! colour, and aligns it by `/Q` (0 left, 1 centred, 2 right). §12.7.4.3: a
//! Password field's value "shall not be displayed in readable form"; a Comb
//! field spreads its characters one per cell over `/MaxLen` cells. Setting a
//! value regenerated an appearance with none of this, kept the old
//! appearance when the new value was empty, and wrote nothing for a field
//! whose widget is a separate kid.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

/// A one-field form: `field` is object 5's own entries; when `kid` is set,
/// the widget is object 6, a kid of the field.
fn file(field: &str, kid: bool) -> Vec<u8> {
    let widget = "/Type /Annot /Subtype /Widget /P 3 0 R /Rect [72 700 272 720]";
    let (field_obj, annots, extra) = if kid {
        (
            format!("<< /T (entry) /Kids [6 0 R] {field} >>"),
            "6 0 R",
            vec![format!("<< {widget} /Parent 5 0 R >>")],
        )
    } else {
        (format!("<< {widget} /T (entry) {field} >>"), "5 0 R", vec![])
    };
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] \
         /DR << /Font << /Helv << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{annots}] >>"),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        field_obj,
    ];
    objects.extend(extra);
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

/// Sets the field to `value` and returns the widget's normal appearance
/// content after saving and reopening.
fn appearance(field: &str, kid: bool, value: &str) -> String {
    let mut editor = DocumentEditor::from_bytes(file(field, kid)).unwrap();
    editor
        .set_form_field_value("entry", FormFieldValue::Text(value.into()))
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let widget = doc
        .load_object(ObjectRef::new(if kid { 6 } else { 5 }, 0))
        .unwrap();
    let ap = widget
        .as_dict()
        .unwrap()
        .get("AP")
        .expect("the widget has an appearance");
    let ap = doc.resolve_object(ap).unwrap();
    let normal = ap
        .as_dict()
        .unwrap()
        .get("N")
        .expect("a normal appearance")
        .clone();
    let Object::Reference(r) = normal else {
        panic!("the normal appearance is a stream reference: {normal:?}");
    };
    let stream = doc.load_object(r).unwrap();
    String::from_utf8_lossy(&stream.decode_stream_data().unwrap()).into_owned()
}

const DA: &str = "/FT /Tx /DA (/Helv 12 Tf 1 0 0 rg)";

#[test]
fn test_appearance_encloses_its_text_in_tx_bmc() {
    let ap = appearance(DA, false, "Hello");
    assert!(ap.contains("/Tx BMC") && ap.contains("EMC"), "{ap}");
    assert!(ap.contains("(Hello)"), "{ap}");
}

#[test]
fn test_appearance_uses_the_da_colour() {
    let ap = appearance(DA, false, "Hello");
    assert!(ap.contains("1 0 0 rg"), "the DA colour is set: {ap}");
}

#[test]
fn test_centred_field_offsets_its_text() {
    // /Q 1 in a 200-wide field: the text starts well right of the left edge.
    let left = appearance(&format!("{DA} /Q 0"), false, "Hi");
    let centred = appearance(&format!("{DA} /Q 1"), false, "Hi");
    let x = |ap: &str| -> f32 {
        let td = ap.split(" Td").next().unwrap();
        td.split_whitespace().rev().nth(1).unwrap().parse().unwrap()
    };
    assert!(x(&centred) > x(&left) + 50.0, "left {left}\ncentred {centred}");
}

#[test]
fn test_password_field_does_not_show_its_value() {
    // Ff bit 14 (Password): 8192.
    let ap = appearance(&format!("{DA} /Ff 8192"), false, "secret");
    assert!(!ap.contains("secret"), "the password is painted in the clear: {ap}");
}

#[test]
fn test_empty_value_replaces_the_old_appearance() {
    let mut editor = DocumentEditor::from_bytes(file(DA, false)).unwrap();
    editor
        .set_form_field_value("entry", FormFieldValue::Text("First".into()))
        .unwrap();
    let doc_bytes = editor.save_to_bytes().unwrap();
    let mut editor = DocumentEditor::from_bytes(doc_bytes).unwrap();
    editor
        .set_form_field_value("entry", FormFieldValue::Text(String::new()))
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(!text.contains("First"), "the old value still shows: {text:?}");
}

#[test]
fn test_kid_widget_gets_an_appearance() {
    let ap = appearance(DA, true, "Kid value");
    assert!(ap.contains("(Kid value)"), "{ap}");
}

#[test]
fn test_comb_field_puts_one_character_in_each_cell() {
    // Comb (Ff bit 25, 16777216) with /MaxLen 4: four 50-point cells.
    let ap = appearance(&format!("{DA} /Ff 16777216 /MaxLen 4"), false, "ab");
    assert!(ap.contains("(a) Tj") && ap.contains("(b) Tj"), "one character per cell: {ap}");
    assert!(!ap.contains("(ab) Tj"), "{ap}");
}

#[test]
fn test_multiline_field_breaks_its_lines() {
    // Multiline (Ff bit 13, 4096).
    let ap = appearance(&format!("{DA} /Ff 4096"), false, "first line\nsecond line");
    assert!(ap.contains("(first line) Tj") && ap.contains("(second line) Tj"), "{ap}");
}
