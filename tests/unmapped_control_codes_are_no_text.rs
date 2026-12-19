//! A control code a simple font's encoding leaves undefined is no text.
//!
//! ISO 32000-1:2008 Annex D, Table D.2: WinAnsiEncoding defines nothing at
//! codes 10 and 13. A string shown in such a font that contains them (some
//! producers end every line's string with a carriage return) shows no
//! character there, so extraction emits none: the code was read as itself
//! and put a line break or a carriage return into the text.

use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
fn test_line_feed_and_carriage_return_codes_are_no_text() {
    // Codes 10 and 13 written as escapes, between visible letters.
    let doc =
        PdfDocument::from_bytes(page("BT /F1 12 Tf 72 700 Td (A\\012B\\015C) Tj ET")).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(!text.contains('\n') || text.trim_end().lines().count() == 1, "{text:?}");
    assert!(!text.contains('\r'), "{text:?}");
    assert!(text.contains('A') && text.contains('B') && text.contains('C'), "{text:?}");
    let chars: String = doc
        .extract_chars(0)
        .unwrap()
        .iter()
        .map(|c| c.char)
        .collect();
    assert!(!chars.contains('\n') && !chars.contains('\r'), "{chars:?}");
}

#[test]
fn test_strings_ending_in_a_carriage_return_add_no_blank_lines() {
    // Each line's string ends with a raw CR, read as a line feed (§7.3.4.2).
    let doc = PdfDocument::from_bytes(page(
        "BT /F1 12 Tf 72 700 Td (First line\r) Tj ET\n\
         BT /F1 12 Tf 72 686 Td (Second line\r) Tj ET\n\
         BT /F1 12 Tf 72 672 Td (Third line\r) Tj ET",
    ))
    .unwrap();
    let text = doc.extract_text(0).unwrap();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines, vec!["First line", "Second line", "Third line"], "{text:?}");
    assert!(!text.trim().contains("\n\n"), "no blank line between the three: {text:?}");
}
