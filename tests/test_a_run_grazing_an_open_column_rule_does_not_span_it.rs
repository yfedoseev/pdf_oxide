//! A run that only touches an unruled column boundary does not make the two
//! cells beside it one.
//!
//! A figure set in a ruled frame grid puts its tick labels in the gaps
//! between the panels, where the panels' frame rules stop. A label run that
//! begins a fraction of its own side bearing left of a frame's line crosses
//! that line by less than a quarter of its size: it is drawn beside the
//! boundary, not across it, and is no evidence that the cells on either side
//! hold one block of text.

use pdf_oxide::PdfDocument;

/// A grid at x = 100 | 300 | 500. The top row (740..760) and the bottom row
/// (680..700) rule x = 300; the middle row (700..740) leaves it open. The
/// middle row holds a label on the left and, a line lower, a tick-label run
/// whose first glyph starts 1 pt left of x = 300 — a quarter of its 6 pt
/// size is 1.5 pt.
fn grazing_label_grid() -> Vec<u8> {
    let mut content = String::from("0.5 w\n");
    for y in [760, 740, 700, 680] {
        content.push_str(&format!("100 {y} m 500 {y} l S\n"));
    }
    for x in [100, 500] {
        content.push_str(&format!("{x} 680 m {x} 760 l S\n"));
    }
    content.push_str("300 740 m 300 760 l S 300 680 m 300 700 l S\n");
    content.push_str(
        "BT /F1 10 Tf 1 0 0 1 105 746 Tm (Name) Tj 1 0 0 1 305 746 Tm (Value) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 105 725 Tm (Panel label) Tj ET\n\
         BT /F1 6 Tf 1 0 0 1 299 706 Tm (0 20 40 60 80) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 105 686 Tm (Left value) Tj 1 0 0 1 305 686 Tm (Right value) Tj ET",
    );
    one_page_pdf(&content)
}

fn one_page_pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_a_run_grazing_an_open_column_rule_does_not_span_it() {
    let doc = PdfDocument::from_bytes(grazing_label_grid()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let row = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .find(|r| r.cells.iter().any(|c| c.text.contains("Panel label")))
        .expect("the grid is a table and holds the label");
    let texts: Vec<&str> = row.cells.iter().map(|c| c.text.trim()).collect();
    assert_eq!(texts, ["Panel label", "0 20 40 60 80"], "{row:?}");
    assert!(row.cells.iter().all(|c| c.colspan == 1), "{row:?}");
}
