//! A row of check boxes beside text in a ruled table: HTML writes each box
//! as a disabled check box input wherever its row is read (ISO 32000-1:2008
//! §12.7.4.2.3), and the `[ ]` text form belongs to the plain-text surface.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A three-row table ruled into a label column and two check-box columns,
/// each row's boxes `Yes` then `No`, the first row's `Yes` box on.
fn pdf() -> Vec<u8> {
    let (left, mid, right, end) = (72, 300, 380, 460);
    let rows = [700, 680, 660, 640];
    let mut content = String::from("0.5 w\n");
    for y in rows {
        content.push_str(&format!("{left} {y} m {end} {y} l S\n"));
    }
    for x in [left, mid, right, end] {
        content.push_str(&format!("{x} {} m {x} {} l S\n", rows[0], rows[3]));
    }
    content.push_str("BT /F1 10 Tf\n");
    for (k, label) in ["Dependent claimed", "Spouse itemizes", "Born before cutoff"]
        .iter()
        .enumerate()
    {
        let y = rows[k] - 14;
        content.push_str(&format!("1 0 0 1 76 {y} Tm ({label}) Tj\n"));
    }
    content.push_str("ET\n");
    let mut annots = Vec::new();
    let mut objects = vec![
        String::new(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        String::new(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    for (k, &top) in rows[..3].iter().enumerate() {
        for (c, x) in [(0, mid + 30), (1, right + 30)] {
            let state = if k == 0 && c == 0 { "Yes" } else { "Off" };
            annots.push(objects.len() + 1);
            objects.push(format!(
                "<< /Type /Annot /Subtype /Widget /FT /Btn /T (box{k}{c}) /V /{state} /AS /{state} \
                 /Rect [{x} {} {} {}] /P 3 0 R >>",
                top - 17,
                x + 12,
                top - 5
            ));
        }
    }
    let refs: Vec<String> = annots.iter().map(|n| format!("{n} 0 R")).collect();
    objects[0] =
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] >> >>", refs.join(" "));
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [{}] >>",
        refs.join(" ")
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
fn test_check_boxes_in_a_ruled_table_row_stay_inputs_in_html() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let inputs = html.matches("<input type=\"checkbox\"").count();
    assert_eq!(inputs, 6, "every check box is an input, none written as text: {html}");
    assert!(!html.contains("[ ]"), "no check box is written as text: {html}");
}
