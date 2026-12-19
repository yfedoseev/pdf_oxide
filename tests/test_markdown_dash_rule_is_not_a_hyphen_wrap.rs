//! A line of dashes is a rule, not a word broken at a hyphen.
//!
//! The markdown converter joins a line that ends in `-` to the next with no
//! space, taking it for a word hyphenated across the wrap. A receipt's
//! separator rule, `------…`, ends in `-` too, and was glued to the line
//! below it (`------2% MILK 1L`).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn document() -> Vec<u8> {
    let lines = [
        "Groceries bought at the corner store on Monday",
        "----------------------------------------------",
        "2% MILK 1L and a loaf of whole wheat bread too",
    ];
    let mut content = String::new();
    for (i, line) in lines.iter().enumerate() {
        content.push_str(&format!("BT /F1 10 Tf 72 {} Td ({line}) Tj ET\n", 700 - 12 * i));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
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
fn test_a_dash_rule_is_not_glued_to_the_next_line() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.contains("-2% MILK"), "the rule was glued to the next line:\n{md}");
    assert!(!md.contains("Monday-"), "the text was glued to the rule:\n{md}");
}
