//! Text in a ruled table position that no cell closes stays in the table.
//!
//! A pin table writes an active-low signal `OE` with a bar over it, and the
//! bar is a short horizontal stroke inside the name cell. Read as a rule, it
//! split that grid position so no cell formed there, and the text the page
//! sets in it was dropped: the cell came out empty and `OE` leaked out of the
//! table as a stray paragraph, while the row's other cells were kept.
#![cfg(feature = "rendering")]

use pdf_oxide::PdfDocument;

/// A ruled 3 × 3 table whose middle row's name, `OE`, carries an overbar.
fn page() -> Vec<u8> {
    // Each cell's borders drawn as its own four segments, as the page does.
    let xs = [56.69, 94.47, 185.3, 313.38];
    let ys = [244.09, 230.14, 206.59, 192.64];
    let mut content = String::from("0.5 w\n");
    for r in 0..3 {
        for c in 0..3 {
            let (x0, x1, y0, y1) = (xs[c], xs[c + 1], ys[r + 1], ys[r]);
            content.push_str(&format!(
                "{x0} {y1} m {x1} {y1} l S {x0} {y0} m {x1} {y0} l S \
                 {x0} {y0} m {x0} {y1} l S {x1} {y0} m {x1} {y1} l S\n"
            ));
        }
    }
    // The bar over `OE`, inside its cell and touching no rule.
    content.push_str("58.87 222.56 m 70.43 222.56 l S\n");
    let mut cell = |x: f32, y: f32, t: &str| {
        content.push_str(&format!("BT /F1 8 Tf {x} {y} Td ({t}) Tj ET\n"));
    };
    for (y, row) in [
        (234.8, ["DIR4", "8", "Direction control"]),
        (216.1, ["OE", "9", "Output enable"]),
        (197.3, ["GND", "10", "Ground"]),
    ] {
        cell(58.87, y, row[0]);
        cell(137.6, y, row[1]);
        cell(190.0, y, row[2]);
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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
fn test_text_in_an_unclosed_grid_position_stays_in_its_row() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| &t.rows)
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    let oe = rows
        .iter()
        .find(|r| r.iter().any(|c| c.contains("Output enable")))
        .unwrap_or_else(|| panic!("no Output enable row in {rows:?}"));
    assert!(oe.iter().any(|c| c == "OE"), "{oe:?}");
    assert!(oe.iter().any(|c| c == "9"), "{oe:?}");
}

#[test]
fn test_no_text_of_the_row_leaks_out_of_the_markdown_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let row = md
        .lines()
        .find(|l| l.contains("Output enable"))
        .unwrap_or_else(|| panic!("{md}"));
    assert!(row.contains("OE") && row.contains("9"), "{md}");
    assert!(!md.lines().any(|l| l.trim() == "OE"), "{md}");
}
