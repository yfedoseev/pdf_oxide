//! A one-column table is written as a table, not escaped into `\|` prose.
//!
//! GitHub-flavoured Markdown allows a table of one column: a header row
//! `| Head |`, a delimiter row `|---|` and its data rows. The pass that
//! escapes a stray leading `|` recognised a delimiter row only with two or
//! more cells, so the rendered one-column table was escaped line by line
//! (`\| Product status link |`, `\|---|`). A table whose cells are all empty
//! has nothing to show and is not written at all.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page with a boxed one-column table of `rows` cells (each 160 × 20 pt,
/// ruled on all sides) and a paragraph under it; empty strings leave a cell
/// blank.
fn page(rows: &[&str]) -> Vec<u8> {
    let (x0, x1, top) = (100.0, 260.0, 700.0);
    let mut content = String::from("0.5 w\n");
    for i in 0..=rows.len() {
        let y = top - 20.0 * i as f32;
        content.push_str(&format!("{x0} {y} m {x1} {y} l S\n"));
    }
    let bottom = top - 20.0 * rows.len() as f32;
    content.push_str(&format!("{x0} {top} m {x0} {bottom} l S\n{x1} {top} m {x1} {bottom} l S\n"));
    for (i, text) in rows.iter().enumerate() {
        if !text.is_empty() {
            let y = top - 20.0 * (i + 1) as f32 + 6.0;
            content.push_str(&format!("BT /F1 10 Tf 106 {y} Td ({text}) Tj ET\n"));
        }
    }
    content.push_str("BT /F1 10 Tf 100 600 Td (A paragraph after the table.) Tj ET\n");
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

fn markdown(rows: &[&str]) -> String {
    let doc = PdfDocument::from_bytes(page(rows)).unwrap();
    doc.to_markdown(0, &ConversionOptions::default()).unwrap()
}

#[test]
fn test_a_one_column_table_is_not_escaped() {
    let md = markdown(&["Product status link", "SYNTH80X"]);
    assert!(!md.contains("\\|"), "no escaped pipes: {md}");
    assert!(md.contains("Product status link"), "{md}");
    assert!(md.contains("SYNTH80X"), "{md}");
    // If it is written as a table, it is a valid one: a delimiter row
    // follows its header row.
    let lines: Vec<&str> = md.lines().map(str::trim).collect();
    if let Some(h) = lines
        .iter()
        .position(|l| l.starts_with('|') && l.contains("Product status"))
    {
        let delimiter = lines.get(h + 1).copied().unwrap_or("");
        assert!(
            delimiter.starts_with('|') && delimiter.contains("---"),
            "a delimiter row follows the header: {md}"
        );
    }
}

#[test]
fn test_an_all_empty_table_writes_no_pipes() {
    let md = markdown(&["", "", ""]);
    assert!(!md.contains('|'), "an all-empty table writes nothing: {md}");
    assert!(md.contains("A paragraph after the table."), "{md}");
}

/// A tagged one-column table: `Table > TR > TH` (`Product status link`) over
/// `TR > TD` (`SYNTH80X`), then a paragraph.
fn tagged_page() -> Vec<u8> {
    let content = "/TH << /MCID 0 >> BDC BT /F1 10 Tf 106 686 Td (Product status link) Tj ET EMC\n\
                   /TD << /MCID 1 >> BDC BT /F1 10 Tf 106 666 Td (SYNTH80X) Tj ET EMC\n\
                   /P << /MCID 2 >> BDC BT /F1 10 Tf 100 600 Td (A paragraph after the table.) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        // 6 root, 7 Document, 8 Table, 9-10 TR, 11 TH, 12 TD, 13 P, 14 ParentTree.
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 14 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R 13 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] >>".to_string(),
        "<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R] >>".to_string(),
        "<< /Type /StructElem /S /TR /P 8 0 R /K [12 0 R] >>".to_string(),
        "<< /Type /StructElem /S /TH /P 9 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 1 >>".to_string(),
        "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 2 >>".to_string(),
        "<< /Nums [0 [11 0 R 12 0 R 13 0 R]] >>".to_string(),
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
fn test_a_tagged_one_column_table_is_not_escaped() {
    let doc = PdfDocument::from_bytes(tagged_page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.contains("\\|"), "no escaped pipes: {md}");
    assert!(md.contains("Product status link") && md.contains("SYNTH80X"), "{md}");
    assert!(md.contains("A paragraph after the table."), "{md}");
}
