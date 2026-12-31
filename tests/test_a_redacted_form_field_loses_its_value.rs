//! A form field under a redaction loses its value and its appearance.
//!
//! A text field's value lives in the field's `/V`, and what it shows lives in
//! its widget's appearance stream (ISO 32000-1:2008 §12.7.3, §12.5.5). The
//! destructive redaction rewrote the page's content and dropped the page's
//! `/Annots`, and the catalog's `/AcroForm /Fields` still named the widget:
//! the field, its value and its appearance were written out whole, and any
//! form-aware reader showed the redacted value again.
//!
//! A field whose widget lies under a redaction region now leaves the form: it
//! is taken out of `/Fields`, and it, its widget and its appearance are never
//! written. A field elsewhere on the page keeps its value.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::RedactionOptions;

const SECRET_VALUE: &str = "SECRET-FIELD-VALUE";
const SECRET_APPEARANCE: &str = "SECRET-FIELD-APPEARANCE";
const KEPT_VALUE: &str = "KEPT-FIELD-VALUE";

/// `subtype` is the `/Subtype` of the widget under the redaction, which is its field too or, with
/// `is_apart`, object 9; object 8 is the name `/Widget`.
fn fixture(subtype: &str, is_apart: bool) -> Vec<u8> {
    let widget = format!(
        "/Type /Annot /Subtype {subtype} /Rect [72 700 300 720] /P 3 0 R /AP << /N 6 0 R >>"
    );
    let field = format!("/FT /Tx /T (secret) /V ({SECRET_VALUE})");
    let (field, widget) = if is_apart {
        (format!("<< {field} /Kids [9 0 R] >>"), format!("<< {widget} /Parent 5 0 R >>"))
    } else {
        (format!("<< {field} {widget} >>"), "null".to_string())
    };
    let shown = if is_apart { 9 } else { 5 };
    let content = "BT /F1 12 Tf 72 400 Td (page) Tj ET";
    let ap = format!("BT /Helv 10 Tf 2 4 Td ({SECRET_APPEARANCE}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 7 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Annots [{shown} 0 R 7 0 R] /Resources << /Font << /F1 << /Type /Font \
             /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        // 5: the field under the redaction
        field,
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 228 20] /Length {} >>\nstream\n{ap}\nendstream",
            ap.len()
        ),
        // 7: a field elsewhere on the page
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (kept) /V ({KEPT_VALUE}) \
             /Rect [72 100 300 120] /P 3 0 R >>"
        ),
        "/Widget".to_string(),
        widget,
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

/// Every string and decoded stream of the saved file.
fn every_object_decoded(saved: Vec<u8>) -> Vec<u8> {
    fn strings(obj: &Object, out: &mut Vec<u8>) {
        match obj {
            Object::String(s) => {
                out.extend_from_slice(s);
                out.push(b' ');
            },
            Object::Array(a) => a.iter().for_each(|o| strings(o, out)),
            Object::Dictionary(d) => d.values().for_each(|o| strings(o, out)),
            Object::Stream { dict, .. } => dict.values().for_each(|o| strings(o, out)),
            _ => {},
        }
    }
    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("saved file reopens");
    let mut all = Vec::new();
    for id in doc.all_object_ids() {
        let Ok(obj) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        strings(&obj, &mut all);
        if let Ok(data) = obj.decode_stream_data() {
            all.extend_from_slice(&data);
        }
    }
    all
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

/// Which of the texts of the fixture the file saved after the redaction still has.
fn texts_left(file: Vec<u8>) -> [bool; 3] {
    let mut editor = DocumentEditor::from_bytes(file).expect("fixture opens");
    editor
        .add_redaction(0, [60.0, 690.0, 320.0, 730.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redaction");
    let everything = every_object_decoded(editor.save_to_bytes().expect("save"));
    [SECRET_VALUE, SECRET_APPEARANCE, KEPT_VALUE].map(|text| contains(&everything, text))
}

#[test]
fn test_a_field_under_the_region_leaves_the_form() {
    assert_eq!(texts_left(fixture("/Widget", false)), [false, false, true]);
    assert_eq!(texts_left(fixture("/Widget", true)), [false, false, true]);
}

/// Any value may be an object of its own (§7.3.10), the `/Subtype` of a widget too.
#[test]
fn test_a_field_whose_subtype_is_an_object_of_its_own_leaves_the_form() {
    assert_eq!(texts_left(fixture("8 0 R", false)), [false, false, true]);
    assert_eq!(texts_left(fixture("8 0 R", true)), [false, false, true]);
}
