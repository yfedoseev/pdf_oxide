//! A form's check-box marks do not move its text.
//!
//! A check box's mark is the field's state (ISO 32000-1 §12.7.4.2.3), drawn
//! as a glyph in its box, not the page's text. Taking part in the page's
//! reading order, a form's marks (a box far taller than a line, or a row of
//! them) cut its lines into other blocks and moved them. The text is now
//! ordered on its own, and each mark stands beside the line nearest its box.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Lines `Upper line` (y = 700) and `Lower line` (y = 620) at the left, and an
/// unchecked box 120 pt tall (600..720) at the right, its centre at 660.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Upper line) Tj 0 -80 Td (Lower line) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (box) /V /Off /AS /Off \
         /DA (/ZaDb 12 Tf 0 g) /Rect [250 600 330 720] /P 3 0 R >>"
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

#[test]
fn test_text_keeps_its_order_and_the_mark_joins_the_nearest_line() {
    let md = PdfDocument::from_bytes(pdf())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    let at = |s: &str| md.find(s).unwrap_or_else(|| panic!("{s} missing: {md}"));
    assert!(at("Upper line") < at("Lower line"), "{md}");
    // The box's centre (660) is nearer the lower line (620..632) than the
    // upper one (700..712).
    assert!(md.contains("Lower line [ ]"), "{md}");
}

/// A line drawn as three runs, `(`, `6` and `) Line Style test`, above a row
/// of five unchecked boxes 72 pt wide and 36 pt tall, then a line below.
fn row_pdf() -> Vec<u8> {
    // Helvetica `(` is 3.52 pt at 10.56 pt and Times `6` 5.28 pt.
    let content = "BT /F1 10.56 Tf 90 753.6 Td (\\() Tj ET \
                   BT /F2 10.56 Tf 93.52 753.6 Td (6) Tj ET \
                   BT /F1 10.56 Tf 98.8 753.6 Td (\\) Line Style test) Tj ET \
                   BT /F1 10.56 Tf 90 660 Td (Next line) Tj ET";
    let xs = [53.2, 161.1, 251.6, 358.5, 449.0];
    let mut objects = vec![
        String::new(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        String::new(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
    ];
    let mut refs = Vec::new();
    for (i, x) in xs.iter().enumerate() {
        refs.push(format!("{} 0 R", objects.len() + 1));
        objects.push(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /T (r{i}) /V /Off /AS /Off \
             /DA (/ZaDb 0 Tf 0 g) /Rect [{x} 697 {} 733] /P 3 0 R >>",
            x + 72.0
        ));
    }
    let refs = refs.join(" ");
    objects[0] = format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{refs}] >> >>");
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Annots [{refs}] >>"
    );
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
fn test_a_row_of_boxes_does_not_part_the_line_above_it() {
    let doc = PdfDocument::from_bytes(row_pdf()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("(6) Line Style test"), "{md}");
    assert_eq!(md.matches("[ ]").count(), 5, "{md}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("(6) Line Style test"), "{html}");
}
