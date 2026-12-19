//! A page of three tables of the same rules: one ruled above, below its
//! head and at its foot, with no divider, set wider than the others; then
//! two tables of that same ruling with one divider after their name
//! column, drawn a row at a time and set a little off the rules. The
//! divider parts only the names from the values: each value column, lined
//! up down the table under its head, stays a column of its own.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;

const HEAD: [&str; 6] = ["Zorvan", "K=1", "K=2", "K=3", "K=4", "K=5"];
const ROWS: [[&str; 6]; 3] = [
    ["Plimbet", "2.21", "59.70", "70.61", "71.55", "72.30"],
    ["Quandrel", "2.03", "33.07", "44.50", "47.37", "48.73"],
    ["Brisk", "0.00", "37.33", "62.33", "65.00", "60.67"],
];

/// One table at `top` (distance from the page's top): its rules, its
/// divider after the name column when `divided`, its head and rows.
fn table(c: &mut String, top: f32, (left, right): (f32, f32), divided: bool, words: &mut String) {
    let head_rule = top + 16.0;
    let foot = head_rule + 11.0 * ROWS.len() as f32 + 4.0;
    for (y, w) in [(top, 0.8f32), (head_rule, 0.5), (foot, 0.8)] {
        c.push_str(&format!("{w} w {left} {y} m {right} {y} l S\n", y = H - y));
    }
    if divided {
        c.push_str("0.4 w\n");
        c.push_str(&format!("220 {} m 220 {} l S\n", H - top - 3.2, H - head_rule + 2.0));
        for k in 0..ROWS.len() {
            let a = head_rule + 3.0 + 11.0 * k as f32;
            c.push_str(&format!("220 {} m 220 {} l S\n", H - a, H - a - 11.0));
        }
    }
    let xs = [150.4f32, 226.0, 270.0, 314.0, 358.0, 402.0];
    for (k, w) in HEAD.iter().enumerate() {
        words.push_str(&format!("1 0 0 1 {} {} Tm ({w}) Tj\n", xs[k], H - top - 11.5));
    }
    for (r, row) in ROWS.iter().enumerate() {
        let base = H - (head_rule + 11.0 * (r + 1) as f32);
        for (k, w) in row.iter().enumerate() {
            words.push_str(&format!("1 0 0 1 {} {base} Tm ({w}) Tj\n", xs[k]));
        }
    }
}

fn content() -> String {
    let mut c = String::from("0 G\n");
    let mut words = String::from("0 g BT /F1 9 Tf\n");
    // The first table is set wider than the two below it.
    table(&mut c, 120.0, (119.6, 492.4), false, &mut words);
    table(&mut c, 300.0, (150.4, 461.6), true, &mut words);
    table(&mut c, 500.0, (149.1, 462.9), true, &mut words);
    words.push_str("ET");
    c + &words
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
fn test_a_head_ruled_table_with_one_stub_divider_keeps_its_value_columns() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    for row in ROWS {
        let want: Vec<String> = row.iter().map(|s| s.to_string()).collect();
        let n = rows.iter().filter(|r| **r == want).count();
        assert!(n >= 2, "each divided table reads {want:?} a value a cell: {rows:?}");
    }
}
