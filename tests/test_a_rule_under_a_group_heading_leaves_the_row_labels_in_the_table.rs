//! A table ruled in the three-line style with a short rule under its group
//! headings: a full-width rule above, a rule under the two group headings
//! that starts at the first value column (the row-label column has no
//! group), a full-width rule under the column heads and one below the
//! table. The table is as wide as its full-width rules, so the row labels
//! are its first column and each is read on its row, before its values.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

const LABELS: [&str; 6] = [
    "Loremol", "Ipsumel", "Dolorin", "Sitamet", "Consect", "Adipisc",
];

fn page() -> Vec<u8> {
    let mut content = String::from("0 J 0 j 0.5 w\n");
    // The table's rules: full width above, under the group headings from
    // the first value column, full width under the column heads and below.
    content.push_str("75 683 m 520 683 l S\n");
    content.push_str("138 668 m 520 668 l S\n");
    content.push_str("75 641 m 520 641 l S\n");
    content.push_str("75 537 m 520 537 l S\n");
    content.push_str("BT /F1 9 Tf\n");
    let mut at = |x: f32, y: f32, t: &str| {
        content.push_str(&format!("1 0 0 1 {x} {y} Tm ({t}) Tj\n"));
    };
    at(200.0, 672.0, "Sluice crest");
    at(390.0, 672.0, "Basin crest");
    at(88.0, 658.0, "Kind");
    for (x, t) in [
        (155.0, "Alpha"),
        (215.0, "Range"),
        (300.0, "Score"),
        (360.0, "Beta"),
        (420.0, "Range"),
        (480.0, "Score"),
    ] {
        at(x, 645.0, t);
    }
    for (k, label) in LABELS.iter().enumerate() {
        let y = 628.0 - 15.0 * k as f32;
        at(80.0, y, label);
        let v = k as f32 + 1.0;
        for (j, x) in [155.0, 215.0, 300.0, 360.0, 420.0, 480.0]
            .into_iter()
            .enumerate()
        {
            at(x, y, &format!("{:.2}", v + 0.11 * j as f32));
        }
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

/// Each row label stands on a line with its row's first value, and before
/// it: the label is read with its row, not after the table.
fn labels_read_with_their_rows(surface: &str, out: &str) {
    for (k, label) in LABELS.iter().enumerate() {
        let first = format!("{:.2}", k as f32 + 1.0);
        let line = out
            .lines()
            .find(|l| l.contains(label))
            .unwrap_or_else(|| panic!("{surface}: {label} is read: {out:?}"));
        let (l, v) = (line.find(label).unwrap(), line.find(&first));
        assert!(
            v.is_some_and(|v| l < v),
            "{surface}: {label} is read on its row, before {first}: {line:?} in {out:?}"
        );
    }
}

#[test]
fn test_a_rule_under_a_group_heading_leaves_the_row_labels_in_the_table() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let opts = ConversionOptions::default();
    labels_read_with_their_rows("text", &doc.extract_text(0).unwrap());
    labels_read_with_their_rows("markdown", &doc.to_markdown(0, &opts).unwrap());
    labels_read_with_their_rows("html", &doc.to_html(0, &opts).unwrap().replace("</td>", "</td> "));
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table: {tables:?}");
    let first_column: Vec<String> = tables[0]
        .rows
        .iter()
        .filter_map(|r| r.cells.first().map(|c| c.text.trim().to_string()))
        .collect();
    for label in LABELS {
        assert!(
            first_column.iter().any(|c| c == label),
            "{label} is in the table's first column: {first_column:?}"
        );
    }
}
