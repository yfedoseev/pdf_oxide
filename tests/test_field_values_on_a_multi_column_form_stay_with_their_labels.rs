//! A form whose fields stand in two columns reads each value with its label.
//!
//! On a page read as columns, `extract_text` keeps the order `extract_spans`
//! gave the page's content, and the form fields' values were appended to that
//! order: every value came out after the page's last label, apart from it.

use pdf_oxide::PdfDocument;

/// Two columns of six captions, each with a text field under it.
fn two_column_form() -> Vec<u8> {
    let mut content = Vec::new();
    let mut annots = Vec::new();
    for (col, x) in [(b'L', 72), (b'R', 330)] {
        for i in 1..=6 {
            let y = 750 - 50 * i;
            let col = col as char;
            content.push(format!("BT /F1 10 Tf {x} {y} Td (Field{col}{i}) Tj ET"));
            annots.push(format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (field{col}{i}) /F 4 \
                 /Rect [{x} {} {} {}] /DA (/Helv 10 Tf 0 g) /V (value{col}{i}) >>",
                y - 28,
                x + 200,
                y - 8
            ));
        }
    }
    let content = content.join("\n");
    let ids: Vec<String> = (0..annots.len())
        .map(|i| format!("{} 0 R", 5 + i))
        .collect();
    let font_id = 5 + annots.len();
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] >> >>", ids.join(" ")),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 {font_id} 0 R >> >> /Annots [{}] >>",
            ids.join(" ")
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend(annots);
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    );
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
fn test_field_values_on_a_multi_column_form_stay_with_their_labels() {
    let doc = PdfDocument::from_bytes(two_column_form()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let at = |needle: &str| {
        text.find(needle)
            .unwrap_or_else(|| panic!("{needle} missing: {text:?}"))
    };
    for col in ['L', 'R'] {
        for i in 1..=6 {
            let label = at(&format!("Field{col}{i}"));
            let value = at(&format!("value{col}{i}"));
            assert!(value > label, "value{col}{i} before its label: {text:?}");
            if i < 6 {
                let next = at(&format!("Field{col}{}", i + 1));
                assert!(value < next, "value{col}{i} after the next label: {text:?}");
            }
        }
    }
}
