//! A check box whose state is only in its widget's `/AS` reads as that state.
//!
//! A producer, or a viewer saving with `/NeedAppearances`, may set a check
//! box's widget to `/AS /Yes` and leave `/V` off the field. `/AS` is the
//! appearance state the page shows (ISO 32000-1 §12.5.5), but the form
//! extractor read only `/V`, so the box came back with no value —
//! indistinguishable from an unchecked one.

use pdf_oxide::extractors::forms::{FieldValue, FormExtractor};
use pdf_oxide::PdfDocument;

fn form(fields: &[&str]) -> Vec<u8> {
    let n_fields = fields.len();
    let refs: String = (0..n_fields).map(|i| format!("{} 0 R ", 4 + i)).collect();
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{refs}] >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{refs}] >>"),
    ];
    objects.extend(fields.iter().map(|f| f.to_string()));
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

fn value(field: &str) -> FieldValue {
    let doc = PdfDocument::from_bytes(form(&[field])).expect("open");
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    fields.into_iter().next().expect("one field").value
}

#[test]
fn test_a_checked_widget_with_no_value_reads_checked() {
    let v = value(
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (agree) /AS /Yes \
         /Rect [72 700 90 718] >>",
    );
    assert_eq!(v, FieldValue::Boolean(true));
}

#[test]
fn test_an_unchecked_widget_with_no_value_reads_unchecked() {
    let v = value(
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (agree) /AS /Off \
         /Rect [72 700 90 718] >>",
    );
    assert_eq!(v, FieldValue::Boolean(false));
}

#[test]
fn test_a_value_still_wins_over_the_appearance_state() {
    // **The control.** `/V` is the field's value when it has one.
    let v = value(
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (agree) /V /Off /AS /Yes \
         /Rect [72 700 90 718] >>",
    );
    assert_eq!(v, FieldValue::Boolean(false));
}
