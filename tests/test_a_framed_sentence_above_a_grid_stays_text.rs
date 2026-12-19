//! A framed box holding one sentence on two lines, over a ruled grid of
//! three columns. The box is one band holding one column's lines: no band
//! of a lattice cut into its lines, so the sentence stays text.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;

const SENTENCE: [&str; 2] = [
    "Where the reach is not mended for this quay, see the tolling posted at the",
    "outer wharf for the season in which the brook will be read again.",
];

fn content() -> String {
    let mut c = String::from("0 G 0.5 w\n");
    for y in [100.0f32, 130.0, 150.0, 175.0, 200.0, 225.0] {
        c.push_str(&format!("72 {y} m 540 {y} l S\n", y = H - y));
    }
    for x in [72.0f32, 540.0] {
        c.push_str(&format!("{x} {} m {x} {} l S\n", H - 100.0, H - 225.0));
    }
    for x in [228.0f32, 384.0] {
        c.push_str(&format!("{x} {} m {x} {} l S\n", H - 130.0, H - 225.0));
    }
    c.push_str("0 g BT /F1 9 Tf\n");
    for (k, line) in SENTENCE.iter().enumerate() {
        c.push_str(&format!("1 0 0 1 76 {} Tm ({line}) Tj\n", H - (112.0 + 11.0 * k as f32)));
    }
    let rows = [
        ["Quarrel", "Tamsin", "Loward"],
        ["broad tolling", "outer wharf", "4.2"],
        ["soft tolling", "inner wharf", "4.3"],
        ["dull keening", "low wharf", "4.4"],
    ];
    for (k, row) in rows.iter().enumerate() {
        let base = H - (143.0 + 25.0 * k as f32).min(218.0);
        for (j, cell) in row.iter().enumerate() {
            c.push_str(&format!("1 0 0 1 {} {base} Tm ({cell}) Tj\n", 76.0 + 156.0 * j as f32));
        }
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
fn test_a_framed_sentence_above_a_grid_stays_text() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let held = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .any(|c| c.text.contains("tolling posted") || c.text.contains("read again"));
    assert!(!held, "the framed sentence read into a table: {tables:?}");
    // The grid under it keeps its words whole and in order, row by row.
    let text = doc.extract_text(0).unwrap();
    let grid = &text[text.find("broad tolling").expect("grid kept")..];
    let at = |w: &str| grid.find(w).unwrap_or_else(|| panic!("{w:?} kept: {text}"));
    assert!(at("outer wharf") < at("soft tolling") && at("soft tolling") < at("inner wharf"));
    assert!(at("inner wharf") < at("dull keening"), "rows in order: {text}");
}
