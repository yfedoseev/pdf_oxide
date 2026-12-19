//! A form field's value is a word of its own beside the label it abuts.
//!
//! A widget's value is placed at its field's /Rect (ISO 32000-1 §12.5.2,
//! §12.7.3). A label set from the edge of that rect leaves no gap, and the
//! value joined the label as one word: `[x]Agree`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// `Agree` from x = 115 with an on box at 100..115 before it, and `Decline`
/// ending at x = 140.024 with an off box from there; then `Joi` and `ned`
/// drawn as two runs with no gap between them.
fn pdf() -> Vec<u8> {
    // Helvetica 12 pt: `Decline` is 40.024 pt and `Joi` 15.336 pt.
    let content = "BT /F1 12 Tf 115 700 Td (Agree) Tj ET \
                   BT /F1 12 Tf 100 660 Td (Decline) Tj ET \
                   BT /F1 12 Tf 100 620 Td (Joi) Tj ET BT /F1 12 Tf 115.336 620 Td (ned) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 7 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (a) /V /Yes /AS /Yes \
         /DA (/ZaDb 12 Tf 0 g) /Rect [100 697 115 712] /P 3 0 R >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (b) /V /Off /AS /Off \
         /DA (/ZaDb 12 Tf 0 g) /Rect [140.024 657 155.024 672] /P 3 0 R >>"
            .to_string(),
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

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(pdf()).unwrap()
}

#[test]
fn test_plain_text_separates_the_mark_from_its_label() {
    let text = doc().extract_text(0).unwrap();
    assert!(text.contains("[x] Agree"), "{text}");
    // The control: runs with no gap are one word.
    assert!(text.contains("Joined"), "{text}");
}

#[test]
fn test_markdown_separates_the_marks_from_their_labels() {
    let md = doc().to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("[x] Agree"), "{md}");
    assert!(md.contains("Decline [ ]"), "{md}");
    assert!(md.contains("Joined"), "{md}");
}
