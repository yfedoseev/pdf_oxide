//! A form field's value is never drawn over the text above it.
//!
//! A field captioned `AlignLeft` — the caption set just above the field,
//! overlapping its top edge, at the same left margin — shares its row with
//! the next column's caption. That caption's baseline lies inside the field,
//! beside it, so the value was placed on it: on the line the field's own
//! caption already holds, at the same x, and the two read as one word,
//! `AlignLeftasdfASDF`. A value takes no line that already has text across
//! the field.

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
            let content = "BT /F1 12 Tf 56.7 723.3 Td (AlignLeft) Tj ET\n\
                           BT /F1 12 Tf 219.6 723.3 Td (AlignMiddle) Tj ET\n\
                           BT /F1 10 Tf 56.7 650 Td (The next line of the page.) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (align) /F 4 \
         /Rect [56.7 706.2 199.8 728.2] /DA (/Helv 10 Tf 0 g) /V (asdfASDF) >>"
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
fn test_a_value_is_not_placed_on_its_captions_line() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(!text.contains("AlignLeftasdf"), "text: {text:?}");
    assert!(text.contains("asdfASDF"), "text: {text:?}");
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.contains("AlignLeftasdf"), "markdown: {md:?}");
}
