//! A table ruled only along its top, its one divider drawn down from that
//! rule a row at a time through its four rows, and far down the page, after
//! paragraphs, a box ruled above and below across a slightly different
//! width, its sides drawn down past its rules. The table's rule and the box's rules line up nearly, but one
//! table's rules are drawn across one width: the table ends where its
//! divider ends, and its rows are read, each a label and its description.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;

const ROWS: [(&str, &str); 4] = [
    ("QQQQQQ", "6 bit code naming the scale used for loads."),
    ("RRR", "3 bit code naming the kind of value for loads."),
    ("SSSSSS", "6 bit code naming the scale used for stores."),
    ("TTT", "3 bit code naming the kind of value for stores."),
];

fn content() -> String {
    let mut c = String::from("0 G 0.5 w\n");
    // The table's top rule and its divider, a piece a row.
    c.push_str(&format!("106 {y} m 506 {y} l S\n", y = H - 79.3));
    for k in 0..4 {
        let top = 79.5 + 12.0 * k as f32;
        c.push_str(&format!("162.8 {} m 162.8 {} l S\n", H - top, H - top - 11.9));
    }
    // The box far below: ruled across 72..540 with short pieces past each
    // end, its sides drawn down a piece at a time.
    for y in [567.0f32, 582.9] {
        for (x0, x1) in [(68.6, 72.0), (72.0, 540.0), (540.0, 543.4)] {
            c.push_str(&format!("{x0} {y} m {x1} {y} l S\n", y = H - y));
        }
    }
    for x in [68.8f32, 543.2] {
        for (y0, y1) in [(566.8, 570.2), (570.2, 579.7), (579.7, 583.1)] {
            c.push_str(&format!("{x} {} m {x} {} l S\n", H - y0, H - y1));
        }
    }
    c.push_str("0 g BT /F1 9 Tf\n");
    for (k, (label, text)) in ROWS.iter().enumerate() {
        let base = H - (79.5 + 12.0 * k as f32) - 9.0;
        c.push_str(&format!("1 0 0 1 112 {base} Tm ({label}) Tj\n"));
        c.push_str(&format!("1 0 0 1 168.8 {base} Tm ({text}) Tj\n"));
    }
    // Paragraphs between the table and the box, and the box's line.
    for k in 0..12 {
        c.push_str(&format!(
            "1 0 0 1 72 {} Tm (Running text of the page between the table and the box, line {k}.) Tj\n",
            H - 180.0 - 24.0 * k as f32
        ));
    }
    c.push_str(&format!("1 0 0 1 245 {} Tm (0000 0QQQ QQQQ) Tj\n", H - 578.0));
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
fn test_a_table_ruled_along_its_top_over_a_box_far_below_keeps_its_rows() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    for (label, text) in ROWS {
        let want = vec![label.to_string(), text.to_string()];
        assert!(rows.contains(&want), "a row reads {want:?}: {rows:?}");
    }
}
