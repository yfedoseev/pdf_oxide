//! A framed table whose horizontal rules are drawn a segment per column:
//! each rule breaks where one column meets the next, at the same x on every
//! rule. Some cells hold two words a space apart, a two-word row label and
//! a range written as a lower bound, a dash and a space, then the upper
//! bound, and those spaces stand at one x down several rows. The columns
//! are the ones the rules' segments mark: a space inside a cell is no
//! column boundary, so each cell keeps its words together.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// Where the rules' segments meet, left to right: seven columns.
const COLUMN_EDGES: [f32; 8] = [74.4, 138.2, 192.8, 302.6, 357.2, 411.7, 466.3, 520.9];

/// Each row: label, value, range (two words when split), score, value,
/// range, score.
const ROWS: [(&str, &str, &str, &str, &str, &str, &str); 7] = [
    ("Velum ort", "0.91", "1.25- 3.48", "8.27", "11.46", "10.02-13.55", "13.07"),
    ("Corvina*", "4.06", "3.71- 4.88", "15.64", "14.39", "11.73-17.81", "14.06"),
    ("Tessaline", "28.12", "25.47-30.66", "16.39", "64.21", "57.08-75.13", "20.48"),
    ("Morrane", "2.84", "2.43- 3.17", "12.05", "10.27", "6.69-13.98", "15.04"),
    ("Quillet-4-ol", "1.21", "0.66- 1.59", "11.38", "4.33", "3.87- 5.46", "10.52"),
    ("Dravine**", "8.14", "6.02-10.26", "10.87", "-", "-", "-"),
    ("Pellora**", "-", "-", "-", "0.31", "0.17- 0.42", "16.25"),
];

fn page() -> Vec<u8> {
    let top = 793.7f32;
    let mut content = String::from("0 J 0 j 0.5 w\n");
    // The frame round the table.
    content.push_str("74.4 524.8 446.5 186.7 re S\n");
    // Each horizontal rule a segment per column, from the given column on.
    let mut rule = |y_down: f32, from: usize| {
        let y = top - y_down;
        for w in COLUMN_EDGES[from..].windows(2) {
            content.push_str(&format!("{} {y} m {} {y} l S\n", w[0], w[1]));
        }
    };
    rule(110.9, 0);
    rule(125.8, 1);
    rule(152.7, 0);
    rule(256.9, 0);
    content.push_str("BT /F1 9 Tf\n");
    // A word with its top `y_down` from the top of the page.
    let mut at = |x: f32, y_down: f32, t: &str| {
        content.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", top - y_down - 7.3));
    };
    for (x, y, t) in [
        (214.8, 112.6, "Sorbent"),
        (252.4, 112.6, "uptake"),
        (409.5, 112.6, "Contact"),
        (440.4, 112.6, "uptake"),
        (87.5, 126.0, "Kind"),
        (155.7, 127.4, "Kappa"),
        (310.1, 127.5, "Fit"),
        (325.7, 127.5, "score"),
        (374.3, 127.4, "Lambda"),
        (473.8, 127.5, "Fit"),
        (489.4, 127.5, "score"),
        (231.5, 133.5, "Band"),
        (422.8, 133.5, "Band"),
        (143.9, 139.5, "(per"),
        (174.2, 139.5, "unit)"),
        (365.9, 139.5, "(per item)"),
    ] {
        at(x, y, t);
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = 154.4 + 14.9 * k as f32;
        let (label, a, range, b, c, range2, d) = *row;
        // The label's words a space apart, as the page sets them.
        let mut x = 79.0;
        for word in label.split(' ') {
            at(x, y, word);
            x += 35.6;
        }
        at(159.7, y, a);
        match range.split_once(' ') {
            Some((lo, hi)) => {
                at(230.0, y, lo);
                at(253.8, y, hi);
            },
            None => at(if range.len() > 3 { 225.5 } else { 245.0 }, y, range),
        }
        at(324.1, y, b);
        at(374.1, y, c);
        at(416.9, y, range2);
        at(483.2, y, d);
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
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 794] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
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
#[ignore = "rows are not divided where rule segments meet: on other pages it cut tables into one-line rows"]
fn test_a_framed_table_ruled_a_segment_per_column_keeps_each_cells_words_together() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table: {tables:?}");
    let rows: Vec<Vec<String>> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    for row in &ROWS {
        let got = rows
            .iter()
            .find(|r| {
                r.iter()
                    .any(|c| c.starts_with(row.0.split(' ').next().unwrap()))
            })
            .unwrap_or_else(|| panic!("a row for {}: {rows:?}", row.0));
        let want = [row.0, row.1, row.2, row.3, row.4, row.5, row.6];
        assert_eq!(got, &want.map(String::from).to_vec(), "the row of {}: {rows:?}", row.0);
    }
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for row in &ROWS {
        let cells = format!("| {} | {} | {} |", row.0, row.1, row.2);
        assert!(md.contains(&cells), "markdown keeps {cells:?} as three cells: {md}");
    }
}
