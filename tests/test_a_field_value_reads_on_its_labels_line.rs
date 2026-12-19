//! A text field's value reads on the line of the label beside it.
//!
//! A widget's text was placed with the field's whole `/Rect` as its box. A
//! single-line field draws its value vertically centred in that rectangle
//! (ISO 32000-1 §12.7.4.3, variable text laid out in the field), so a rect
//! taller than the text put the value's box lower than the label's line:
//! the value read on a line of its own, above or below its label, and whether
//! it joined the label depended on what else was near it.

use pdf_oxide::PdfDocument;

/// Two label rows, each with a 17 pt tall auto-sized text field beside it.
fn form() -> Vec<u8> {
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 6 0 R] \
         /DA (/Helv 0 Tf 0 g) >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 7 0 R >> >> /Annots [5 0 R 6 0 R] >>"
            .to_string(),
        {
            let content = "BT /F1 10 Tf 72 553.7 Td (Name :) Tj ET\n\
                           BT /F1 10 Tf 72 519.2 Td (Age :) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /F 4 \
         /Rect [117.8 548.5 241.9 565.8] /DA (/Helv 0 Tf 0 g) /V (Alice) >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (age) /F 4 \
         /Rect [114.1 513.6 246.4 529.5] /DA (/Helv 0 Tf 0 g) /V (42) >>"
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
fn test_each_value_is_on_its_labels_line() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let line_of = |needle: &str| {
        text.lines()
            .find(|l| l.contains(needle))
            .unwrap_or_else(|| panic!("{needle} missing: {text:?}"))
            .to_string()
    };
    assert!(line_of("Name :").contains("Alice"), "name value off its line: {text:?}");
    assert!(line_of("Age :").contains("42"), "age value off its line: {text:?}");
}

/// An equation drawn in 72 pt glyphs between three 60 pt fields: `1 + 2 = 3`
/// with the operands and the sum in fields. A field that tall holds a line we
/// cannot place — an auto-sized value is set larger than any size estimated
/// from the rect — so it keeps its rect, and the sum stays on its line.
fn equation() -> Vec<u8> {
    let field = |x0: u32, v: &str| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /F 4 /Rect [{x0} 472.5 {} 532.5] \
             /DA (/Helv 0 Tf 0 g) /V ({v}) >>",
            x0 + 126
        )
    };
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 6 0 R 7 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 8 0 R >> >> /Annots [5 0 R 6 0 R 7 0 R] >>"
            .to_string(),
        {
            let content =
                "BT /F1 72 Tf 173 479.1 Td (+) Tj ET\nBT /F1 72 Tf 360.5 477.3 Td (=) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        field(42, "1"),
        field(219, "2"),
        field(420, "3"),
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
fn test_a_value_in_a_field_many_lines_tall_stays_on_its_line() {
    let doc = PdfDocument::from_bytes(equation()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let line = text
        .lines()
        .find(|l| l.contains('='))
        .unwrap_or_else(|| panic!("no equation line: {text:?}"));
    assert!(line.contains('3') && line.contains('1'), "the sum left its line: {text:?}");
}

/// A field that states its text size places its value's line whatever its
/// height: 9 pt text centred in a 22 pt field is on the label's line.
#[test]
fn test_a_stated_size_in_a_roomy_field_reads_on_its_labels_line() {
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 6 0 R >> >> /Annots [5 0 R] >>"
            .to_string(),
        {
            let content = "BT /F1 10 Tf 72 657.4 Td (Age :) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (age) /F 4 \
         /Rect [116.4 648.5 241.9 670.5] /DA (/Helv 9 Tf 0 g) /V (123) >>"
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
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    let line = text.lines().find(|l| l.contains("Age :")).expect("label");
    assert!(line.contains("123"), "the value left its label's line: {text:?}");
}

/// Three fields side by side in one row, with no label between them, set in
/// different sizes: an auto size, 6 pt, and 36 pt. Centred on their own sizes
/// their baselines differ by more than a line; the row is one row.
#[test]
fn test_fields_of_different_sizes_in_one_row_read_as_one_line() {
    let field = |x0: f32, da: &str, v: &str| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Ch /Ff 131072 /F 4 \
             /Rect [{x0} 572.2 {} 607.6] /DA ({da}) /V ({v}) >>",
            x0 + 72.0
        )
    };
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 6 0 R 7 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 8 0 R >> >> /Annots [5 0 R 6 0 R 7 0 R] >>"
            .to_string(),
        {
            let content = "BT /F1 10 Tf 72 700 Td (Choices) Tj ET\n\
                           BT /F1 10 Tf 72 500 Td (Below the row) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        field(71.6, "/Helv 0 Tf 0 g", "Alpha"),
        field(251.1, "/Helv 6 Tf 0 g", "Beta"),
        field(414.2, "/Helv 36 Tf 0 g", "Gamma"),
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
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    let line = text.lines().find(|l| l.contains("Alpha")).expect("Alpha");
    assert!(line.contains("Beta") && line.contains("Gamma"), "the row split: {text:?}");
}
