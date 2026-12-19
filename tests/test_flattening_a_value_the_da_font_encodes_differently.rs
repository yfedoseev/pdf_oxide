//! A field value is written in the codes of the field's own `/DA` font, read
//! from that font's encoding (ISO 32000-1:2008 §9.10.2, §9.6.6.1), not as
//! WinAnsi: a `/DR` font whose `/Differences` put a bullet at 0x80 shows a
//! bullet for the byte a euro sign has in WinAnsi.

use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::PdfDocument;

fn form(font: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /DA (/Helv 12 Tf 0 g) \
         /DR << /Font << /Helv 5 0 R >> >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 7 0 R \
         /Resources << /Font << /Helv 5 0 R >> >> /Annots [4 0 R] >>"
            .to_string(),
        "<< /FT /Tx /T (amount) /Type /Annot /Subtype /Widget /Rect [20 100 200 124] \
         /DA (/Helv 12 Tf 0 g) /AP << /N 6 0 R >> >>"
            .to_string(),
        font.to_string(),
        "STREAM:/Type /XObject /Subtype /Form /BBox [0 0 180 24]|/Tx BMC\nEMC\n".to_string(),
        "STREAM:|q Q\n".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        if let Some(rest) = o.strip_prefix("STREAM:") {
            let (dict, data) = rest.split_once('|').unwrap();
            pdf.extend_from_slice(
                format!("<< {dict} /Length {} >>\nstream\n{data}\nendstream", data.len())
                    .as_bytes(),
            );
        } else {
            pdf.extend_from_slice(o.as_bytes());
        }
        pdf.extend_from_slice(b"\nendobj\n");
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

fn flatten(font: &str, value: &str) -> (Vec<String>, String) {
    let mut ed = DocumentEditor::from_bytes(form(font)).unwrap();
    ed.set_form_field_value("amount", FormFieldValue::Text(value.into()))
        .unwrap();
    ed.flatten_forms().unwrap();
    let bytes = ed.save_to_bytes().unwrap();
    let warnings = ed.flatten_warnings().to_vec();
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    (warnings, doc.extract_text(0).unwrap_or_default())
}

#[cfg(not(feature = "cjk-form-fonts"))]
const BULLET_AT_80: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << \
     /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [128 /bullet] >> >>";
const EURO_AT_80: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << \
     /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [128 /Euro] >> >>";

#[cfg(not(feature = "cjk-form-fonts"))]
#[test]
fn test_a_euro_sign_is_not_baked_as_the_bullet_the_dr_font_has_at_its_winansi_code() {
    let (warnings, text) = flatten(BULLET_AT_80, "5 \u{20ac}");
    assert!(!text.contains('\u{2022}'), "baked a bullet for the euro sign: {text:?}");
    assert!(warnings.iter().any(|w| w.contains("U+20AC")), "{warnings:?}");
}

/// A guard: a font that does put the euro sign at 0x80 shows it.
#[test]
fn test_a_euro_sign_is_baked_when_the_dr_font_has_it_at_its_code() {
    let (warnings, text) = flatten(EURO_AT_80, "5 \u{20ac}");
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(text.contains("5 \u{20ac}"), "{text:?}");
}
