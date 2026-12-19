//! A ruled table on a page with `/Rotate 90` whose content is drawn a quarter
//! turn to read upright when displayed — a landscape report set on a portrait
//! media box — keeps each word in its own cell, and its text is not read
//! twice.
//!
//! The page's text is read in the displayed frame; the table's rules must be
//! read in the same frame (ISO 32000-1:2008 §7.7.3.3, `/Rotate`). Read in
//! user space, the rules ran across the text's columns and the cells took
//! words from other rows.

use pdf_oxide::PdfDocument;

const HEADERS: [&str; 4] = ["Line", "Code", "Amount", "Rate"];
const ROWS: [[&str; 4]; 4] = [
    ["1", "0085648100305", "388.57", "0.0000"],
    ["2", "0085648100380", "419.68", "0.0000"],
    ["3", "0085648100303", "341.60", "0.0000"],
    ["4", "0085648100300", "253.15", "0.0000"],
];

/// Landscape content (842 × 595) drawn into a portrait media box turned a
/// quarter turn, displayed upright under `/Rotate 90`.
fn page() -> Vec<u8> {
    let xs = [40.0f32, 120.0, 300.0, 420.0, 520.0];
    let ys: Vec<f32> = (0..6).map(|i| 560.0 - 16.0 * i as f32).collect();
    let mut c = String::from("q 0 1 -1 0 595 0 cm 0.5 w\n");
    for y in &ys {
        c.push_str(&format!("{} {y} m {} {y} l S\n", xs[0], xs[4]));
    }
    for x in xs {
        c.push_str(&format!("{x} {} m {x} {} l S\n", ys[0], ys[5]));
    }
    let row_texts = std::iter::once(HEADERS).chain(ROWS.iter().map(|r| [r[0], r[1], r[2], r[3]]));
    for (k, row) in row_texts.enumerate() {
        let y = ys[k] - 11.0;
        for (i, t) in row.iter().enumerate() {
            c.push_str(&format!("BT /F1 8 Tf {} {y} Td ({t}) Tj ET\n", xs[i] + 4.0));
        }
    }
    c.push_str("Q\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Rotate 90 /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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
fn test_each_word_is_in_its_own_cell_on_a_rotated_page() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    for table in doc.extract_tables(0).unwrap() {
        for row in &table.rows {
            for cell in &row.cells {
                let t = cell.text.trim();
                assert!(
                    t.is_empty() || !t.contains(char::is_whitespace),
                    "a cell holds words of several cells: {t:?}"
                );
            }
        }
    }
}

#[test]
fn test_no_word_of_the_rotated_table_is_read_twice() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    for code in [
        "0085648100305",
        "0085648100380",
        "0085648100303",
        "0085648100300",
    ] {
        assert_eq!(text.matches(code).count(), 1, "{code}: {text}");
    }
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for code in ["0085648100305", "0085648100300"] {
        assert_eq!(md.matches(code).count(), 1, "{code}: {md}");
    }
}
