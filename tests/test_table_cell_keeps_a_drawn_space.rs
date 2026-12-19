//! A table cell keeps the space glyph a run ends with.
//!
//! A cell's entry drawn as runs that each end in a space glyph, the next run
//! starting over that space's advance, has a geometric gap of nothing between
//! them. The drawn space is the word boundary (§9.4.3 shows the glyphs
//! given); deciding the separator from the gap alone read `ABCDEF`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A ruled two-column, three-row table at 10 pt Helvetica. The middle row's
/// right cell is `ABC ` (a trailing space, 23.34 pt wide with it), then `DEF`
/// starting 0.6 pt past `ABC`, over the space's advance.
fn page() -> Vec<u8> {
    let (x0, x1, x2) = (72.0, 160.0, 400.0);
    let mut content = String::from("0.5 w\n");
    for y in [700.0, 680.0, 660.0, 640.0] {
        content.push_str(&format!("{x0} {y} m {x2} {y} l S\n"));
    }
    for x in [x0, x1, x2] {
        content.push_str(&format!("{x} 700 m {x} 640 l S\n"));
    }
    let cell = |x: f32, y: f32, t: &str| format!("BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n");
    content.push_str(&cell(76.0, 687.0, "Code"));
    content.push_str(&cell(164.0, 687.0, "Name"));
    content.push_str(&cell(76.0, 667.0, "0011"));
    // `ABC` is 20.56 pt; the space adds 2.78.
    content.push_str(&cell(164.0, 667.0, "ABC "));
    content.push_str(&cell(164.0 + 20.56 + 0.6, 667.0, "DEF"));
    content.push_str(&cell(76.0, 647.0, "0100"));
    content.push_str(&cell(164.0, 647.0, "Other"));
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
fn test_a_cell_keeps_the_space_a_run_ends_with() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    let cells: Vec<String> = doc
        .extract_tables(0)
        .unwrap()
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.clone())
        .collect();
    assert!(cells.iter().any(|c| c.contains("ABC DEF")), "{cells:?}");
    for s in [
        doc.extract_text(0).unwrap(),
        doc.to_markdown(0, &opts).unwrap(),
        doc.to_html(0, &opts).unwrap(),
    ] {
        assert!(s.contains("ABC DEF"), "{s}");
    }
}
