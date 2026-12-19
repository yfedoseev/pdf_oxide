//! A small table ruled on all sides, its rules drawn as thin filled
//! rectangles: a head row whose first cell is empty, then two rows of a
//! label and a value. A grid closed on every side is a table, however few
//! its rows and columns (ISO 32000-1:2008 §8.5.3: each rule is a fill;
//! §14.8.4.3.4: a table is rows of cells).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// The rules, as the page draws them: (x, y from the top, width, height).
const RULES: [(f32, f32, f32, f32); 17] = [
    (217.2, 222.0, 0.7, 0.8),
    (217.2, 222.0, 160.9, 0.8),
    (377.4, 222.0, 0.7, 0.8),
    (217.2, 222.8, 0.7, 10.4),
    (261.2, 222.8, 0.7, 10.4),
    (377.4, 222.8, 0.7, 10.4),
    (217.2, 233.2, 160.9, 0.7),
    (217.2, 233.9, 0.7, 10.3),
    (261.2, 233.9, 0.7, 10.3),
    (377.4, 233.9, 0.7, 10.3),
    (217.2, 244.2, 160.9, 0.8),
    (217.2, 245.0, 0.7, 11.1),
    (217.2, 255.4, 44.0, 0.7),
    (261.2, 245.0, 0.7, 11.1),
    (261.9, 255.4, 115.5, 0.7),
    (377.4, 245.0, 0.7, 11.1),
    (377.4, 255.4, 0.7, 0.7),
];

fn page() -> Vec<u8> {
    let top = 842.0f32;
    let mut content = String::from("0 g\n");
    for (x, y, w, h) in RULES {
        content.push_str(&format!("{x} {} {w} {h} re f\n", top - y - h));
    }
    content.push_str("BT /F1 9 Tf\n");
    for (x, y, t) in [
        (263.0, 224.3, "Carrier span"),
        (219.0, 235.3, "Sending"),
        (263.0, 235.3, "1 200 Hz to 3 450,5 Hz"),
        (219.0, 246.5, "Hearing"),
        (263.0, 246.5, "1 200 Hz to 3 450,5 Hz"),
    ] {
        content.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", top - y - 7.5));
    }
    content.push_str("ET");
    pdf(content.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(), content, b"\nendstream"].concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
    ];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f\r\n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", offsets.len())
            .as_bytes(),
    );
    out
}

#[test]
fn test_a_small_grid_ruled_on_every_side_is_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table: {tables:?}");
    let rows: Vec<Vec<String>> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    assert_eq!(
        rows,
        vec![
            vec!["".to_string(), "Carrier span".to_string()],
            vec!["Sending".to_string(), "1 200 Hz to 3 450,5 Hz".to_string()],
            vec!["Hearing".to_string(), "1 200 Hz to 3 450,5 Hz".to_string()],
        ],
        "{tables:?}"
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("| Sending | 1 200 Hz to 3 450,5 Hz |"), "{md}");
}
