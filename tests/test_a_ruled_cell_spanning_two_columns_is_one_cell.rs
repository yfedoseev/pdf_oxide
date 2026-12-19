//! A ruled table's cell that spans two columns is one cell.
//!
//! The rule between the two columns stops at the cell's top and starts again
//! under it. The intersection grid took its columns from the whole table's
//! rules and cut the cell at a rule the page does not draw there, dealing
//! each line of its text to both halves by where its words fell.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Three columns (x = 100, 200, 300, 400) and three rows. The middle row's
/// second cell spans the second and third columns: no rule at x = 300 there.
fn spanning_cell_table() -> Vec<u8> {
    let mut content = String::from("0.5 w\n");
    for y in [700, 680, 620, 600] {
        content.push_str(&format!("100 {y} m 400 {y} l S\n"));
    }
    for x in [100, 200, 400] {
        content.push_str(&format!("{x} 600 m {x} 700 l S\n"));
    }
    content.push_str("300 680 m 300 700 l S 300 600 m 300 620 l S\n");
    content.push_str("BT /F1 10 Tf\n");
    let runs = [
        (105.0, 687.0, "Key"),
        (205.0, 687.0, "Left"),
        (305.0, 687.0, "Right"),
        (105.0, 660.0, "Wide"),
        (205.0, 660.0, "alpha bravo charlie delta echo foxtrot"),
        (205.0, 646.0, "golf hotel india juliet kilo lima mike"),
        (205.0, 632.0, "november oscar papa quebec"),
        (105.0, 607.0, "Last"),
        (205.0, 607.0, "one"),
        (305.0, 607.0, "two"),
    ];
    for (x, y, text) in runs {
        content.push_str(&format!("1 0 0 1 {x} {y} Tm ({text}) Tj\n"));
    }
    content.push_str("ET");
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
fn test_a_ruled_cell_spanning_two_columns_is_one_cell() {
    let doc = PdfDocument::from_bytes(spanning_cell_table()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let row = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .find(|r| r.cells.iter().any(|c| c.text.contains("Wide")))
        .expect("the table and its middle row are found");
    let cell = row
        .cells
        .iter()
        .find(|c| c.text.contains("alpha"))
        .expect("the spanning cell");
    assert_eq!(cell.colspan, 2, "{row:?}");
    let text: String = cell.text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert_eq!(
        text,
        "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike \
         november oscar papa quebec"
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for word in ["foxtrot", "golf", "mike", "quebec"] {
        assert_eq!(md.matches(word).count(), 1, "{word} is drawn once: {md}");
    }
}
