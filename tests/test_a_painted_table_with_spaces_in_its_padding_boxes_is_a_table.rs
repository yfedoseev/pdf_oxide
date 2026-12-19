//! A table painted cell by cell, every row a band of filled boxes, light and
//! white by turns, the wide cells set apart by narrow padding boxes, each
//! padding box holding a space run as its page draws them, and a head of two
//! lines over each wide cell. The grid reads ten columns, six of them empty
//! of text in every row: by the four that hold text it is no wide table, and
//! each row's name and roles make it one.

use pdf_oxide::document::PdfDocument;

/// The boxes of a row, left to right: (left, right).
const ROW_BOXES: [(f32, f32); 10] = [
    (59.1, 393.3),
    (393.3, 398.1),
    (398.1, 434.7),
    (434.7, 439.5),
    (439.5, 444.3),
    (444.3, 492.3),
    (492.3, 497.1),
    (497.1, 501.9),
    (501.9, 542.1),
    (542.1, 546.9),
];

/// The wide cells: (left, right).
const CELLS: [(f32, f32); 4] = [
    (59.1, 393.3),
    (398.1, 434.7),
    (444.3, 492.3),
    (501.9, 542.1),
];

const ROWS: [[&str; 4]; 8] = [
    ["Arlen Voss", "-", "-", "-"],
    ["Bree Talmin", "-", "-", "Member"],
    ["Corin Ashby", "Member", "Chair", "-"],
    ["Dace Holloway", "Chair", "Member", "-"],
    ["Elsin Marrow", "-", "-", "Chair"],
    ["Fenna Quill", "Member", "-", "-"],
    ["Garro Pell", "-", "Member", "-"],
    ["Hesta Lune", "-", "-", "Member"],
];

/// Where each padding box's space run starts.
const PADDING_SPACES: [f32; 4] = [394.5, 435.9, 493.5, 543.3];

fn page() -> Vec<u8> {
    let top = 842.0f32;
    let mut c = String::new();
    // Head bars, dark, over the wide cells only.
    c.push_str("0 0 0 rg\n");
    for (x0, x1) in CELLS {
        c.push_str(&format!("{x0} {} {} 0.6 re f\n", top - 146.1, x1 - x0));
    }
    for k in 0..ROWS.len() {
        let y = 146.1 + 9.0 * k as f32;
        if k % 2 == 0 {
            c.push_str("0.8 0.933 1 rg\n");
        } else {
            c.push_str("1 1 1 rg\n");
        }
        for (x0, x1) in ROW_BOXES {
            c.push_str(&format!("{x0} {} {} 9 re f\n", top - y - 9.0, x1 - x0));
        }
    }
    c.push_str("0 g BT /F1 7.5 Tf\n");
    for (x, t, line) in [
        (59.1, "Name", 1.0),
        (406.5, "First", 0.0),
        (398.1, "Group", 1.0),
        (444.3, "Second", 0.0),
        (449.7, "Group", 1.0),
        (501.9, "Third", 0.0),
        (503.4, "Group", 1.0),
    ] {
        c.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", top - 134.0 - 9.0 * line));
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = top - (146.1 + 9.0 * k as f32) - 7.0;
        for ((x0, _), t) in CELLS.iter().zip(row) {
            c.push_str(&format!("1 0 0 1 {} {y} Tm ({t}) Tj\n", x0 + 1.0));
        }
        for x in PADDING_SPACES {
            c.push_str(&format!("1 0 0 1 {x} {y} Tm ( ) Tj\n"));
        }
    }
    c.push_str("ET");
    pdf(c.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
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
fn test_a_painted_table_with_spaces_in_its_padding_boxes_is_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect()
        })
        .collect();
    for row in &ROWS {
        let want: Vec<String> = row.iter().map(|s| s.to_string()).collect();
        assert!(rows.contains(&want), "a row reads {want:?}: {rows:?}");
    }
}
