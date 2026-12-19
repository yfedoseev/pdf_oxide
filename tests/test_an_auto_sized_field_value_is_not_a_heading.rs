//! An auto-sized field's value is body text, not a heading.
//!
//! A field whose `/DA` gives size 0 is auto-sized (ISO 32000-1 §12.7.3.3):
//! the size is the viewer's to choose, and nothing on the page states it. Its
//! value's span keeps the body size it has always had. Reading the rect's
//! height as the text size made a value in a 30 pt tall field a 21 pt span,
//! and markdown set it as a heading.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn form() -> Vec<u8> {
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 6 0 R >> >> /Annots [5 0 R] >>"
            .to_string(),
        {
            let content = "BT /F1 10 Tf 72 700 Td (Field with font size auto (0)) Tj ET\n\
                           BT /F1 10 Tf 72 600 Td (Some body text under the field.) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (auto) /F 4 \
         /Rect [72 640 300 670] /DA (/Helv 0 Tf 0 g) /V (Hello World) >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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

#[test]
fn test_auto_sized_value_is_not_set_as_a_heading() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let line = md
        .lines()
        .find(|l| l.contains("Hello World"))
        .unwrap_or_else(|| panic!("value missing: {md:?}"));
    assert!(!line.trim_start().starts_with('#'), "the value became a heading: {md:?}");
}
