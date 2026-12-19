//! A frame ruled along its top, under its head and at its foot, with a
//! rule down its middle, holding two paragraphs side by side. Its body is
//! no band of a lattice: the paragraphs are read as text, not as a table
//! of one line a row.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;

const LEFT: [&str; 6] = [
    "the reach of the outer wharf",
    "is mended when the tolling",
    "of the brook has run down",
    "and the keening of the quay",
    "is heard over the far side",
    "of the low and narrow reach.",
];
const RIGHT: [&str; 6] = [
    "an inner wharf is mended",
    "only after the broad tolling",
    "has passed over the brook",
    "and the soft keening of it",
    "is no longer heard on the",
    "near side of the low reach.",
];

fn content() -> String {
    let mut c = String::from("0 G 0.5 w\n");
    let (top, head, foot) = (100.0f32, 118.0f32, 200.0f32);
    for y in [top, head, foot] {
        c.push_str(&format!("72 {y} m 512 {y} l S\n", y = H - y));
    }
    for x in [72.0f32, 292.0, 512.0] {
        c.push_str(&format!("{x} {} m {x} {} l S\n", H - top, H - foot));
    }
    c.push_str("0 g BT /F1 9 Tf\n");
    c.push_str(&format!("1 0 0 1 76 {} Tm (Quillon) Tj\n", H - 113.0));
    c.push_str(&format!("1 0 0 1 296 {} Tm (Marrowby) Tj\n", H - 113.0));
    for (k, (l, r)) in LEFT.iter().zip(RIGHT).enumerate() {
        let base = H - (131.0 + 11.0 * k as f32);
        c.push_str(&format!("1 0 0 1 76 {base} Tm ({l}) Tj\n"));
        c.push_str(&format!("1 0 0 1 296 {base} Tm ({r}) Tj\n"));
    }
    c.push_str("ET");
    c
}

fn pdf() -> Vec<u8> {
    let content = content();
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", n + 1).as_bytes());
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
fn test_a_frame_of_paragraphs_ruled_only_under_its_head_stays_prose() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let one_line_rows = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .filter(|r| r.cells.iter().any(|c| LEFT.contains(&c.text.trim())))
        .count();
    assert!(one_line_rows < 3, "the paragraphs read a line a row: {tables:?}");
}
