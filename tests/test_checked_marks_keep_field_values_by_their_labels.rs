//! A form's checked marks keep their place in the reading order, and the
//! field values beside its labels stay there.
//!
//! The checked `[x]` marks have always been ordered with the page's text
//! (ISO 32000-1 §12.7.4.2.3 states; §12.7.3 field values). Taking them out
//! of the order with the unchecked marks changed how a form's page was cut
//! into blocks, and its text fields' values left their labels for a column of
//! their own.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Labels `First name:`, `Last name:` and `Country:` with a text field to the
/// right of each, then a row of choices each after a checked box.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 11 Tf 72 700 Td (First name:) Tj 0 -30 Td (Last name:) Tj \
                   0 -30 Td (Country:) Tj ET \
                   BT /F1 11 Tf 92 580 Td (Alpha) Tj 100 0 Td (Beta) Tj 100 0 Td (Gamma) Tj ET";
    let text_field = |name: &str, value: &str, y: u32| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T ({name}) /V ({value}) \
             /DA (/Helv 11 Tf 0 g) /Rect [200 {} 400 {}] /P 3 0 R >>",
            y - 4,
            y + 14
        )
    };
    let check = |name: &str, x: u32| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /T ({name}) /V /Yes /AS /Yes \
             /DA (/ZaDb 11 Tf 0 g) /Rect [{x} 577 {} 591] /P 3 0 R >>",
            x + 14
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 7 0 R 8 0 R 9 0 R 10 0 R 11 0 R] >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R 8 0 R 9 0 R 10 0 R 11 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        text_field("first", "Lucia", 700),
        text_field("last", "Garza", 670),
        text_field("country", "Spain", 640),
        check("a", 72),
        check("b", 172),
        check("c", 272),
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

#[test]
fn test_field_values_stay_after_their_labels() {
    let md = PdfDocument::from_bytes(pdf())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    let at = |s: &str| md.find(s).unwrap_or_else(|| panic!("{s} missing: {md}"));
    assert!(at("First name:") < at("Lucia") && at("Lucia") < at("Last name:"), "{md}");
    assert!(at("Last name:") < at("Garza") && at("Garza") < at("Country:"), "{md}");
    assert_eq!(md.matches("[x]").count(), 3, "{md}");
}
