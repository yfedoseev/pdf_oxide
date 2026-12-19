//! Short centred lines a line apart, each its own text object — an imprint
//! page's address block — read top to bottom with a line break between them.
//! Each line's last word and the next line's first are two words
//! (`worldwide` / `© 2025`, `S-09FW001` / `Example …`), never one
//! (`worldwide©`, `S-09FW001Example`), and no two lines trade places.
//!
//! The lines sit on separate baselines 11.5 pt apart at 10 pt; a narrower line
//! starts right of a wider one above it. ISO 32000-1:2008 §9.4.2: each `Td`
//! here starts a new line.

use pdf_oxide::PdfDocument;

const LINES: &[(f32, f32, &str)] = &[
    (250.8, 631.8, "(c) 2025 Example Org"),
    (237.7, 620.3, "All rights reserved worldwide"),
    (241.2, 522.7, "Example Publications Office"),
    (229.1, 511.3, "405 East 42nd Street, S-09FW001"),
    (253.1, 499.8, "New Town, NT 10017"),
    (246.8, 488.2, "United States of Example"),
    (241.6, 466.8, "Email: permissions@example.org"),
];

fn page() -> Vec<u8> {
    let content: String = LINES
        .iter()
        .map(|(x, y, t)| format!("BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n"))
        .collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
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
fn test_centred_lines_read_in_order_each_on_its_own_line() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let expected: Vec<&str> = LINES.iter().map(|l| l.2).collect();
    assert_eq!(lines, expected, "{text}");
}
