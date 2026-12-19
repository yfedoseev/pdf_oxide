//! A word hyphenated across a line wrap inside a table cell is not split by a
//! space.
//!
//! Body text joins a line ending in a hyphen to the next without a space.
//! Table cells did not: the lines of a multi-line cell were always joined
//! with a space, so a wrapped `sam-` / `ple` read `sam- ple`. Whether the
//! hyphen is kept is a separate question (a compound keeps it); a space after
//! a line-final hyphen is never right.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A ruled two-column, three-row table at 9 pt; the second row's right cell
/// wraps over two lines.
fn page() -> Vec<u8> {
    page_with(&[
        "Trigger from another device in controller sam-",
        "ple mode, then hold.",
    ])
}

/// The same table, the second row's right cell holding `wrapped`, one entry
/// per line.
fn page_with(wrapped: &[&str]) -> Vec<u8> {
    let rows: [(&str, &[&str]); 3] = [
        ("Code", &["Function"]),
        ("0011", wrapped),
        ("0100", &["Output only"]),
    ];
    let (x0, x1, x2) = (72.0, 140.0, 400.0);
    let heights = [20.0, 32.0, 20.0];
    let mut content = String::from("0.5 w\n");
    let mut top = 700.0;
    let mut tops = Vec::new();
    for h in heights {
        tops.push(top);
        top -= h;
    }
    let bottom = top;
    for y in tops.iter().copied().chain(std::iter::once(bottom)) {
        content.push_str(&format!("{x0} {y} m {x2} {y} l S\n"));
    }
    for x in [x0, x1, x2] {
        content.push_str(&format!("{x} 700 m {x} {bottom} l S\n"));
    }
    for ((code, lines), row_top) in rows.iter().zip(&tops) {
        let y = row_top - 13.0;
        content.push_str(&format!("BT /F1 9 Tf {} {y} Td ({code}) Tj ET\n", x0 + 4.0));
        for (k, line) in lines.iter().enumerate() {
            let ly = y - 11.0 * k as f32;
            content.push_str(&format!("BT /F1 9 Tf {} {ly} Td ({line}) Tj ET\n", x1 + 4.0));
        }
    }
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
fn test_markdown_cell_joins_a_hyphen_wrapped_word_without_a_space() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.contains("sam- ple"), "{md}");
    assert!(md.contains("sample") || md.contains("sam-ple"), "{md}");
    assert!(md.contains("Output only"), "{md}");
}

#[test]
fn test_html_cell_joins_a_hyphen_wrapped_word_without_a_space() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("sam- ple"), "{html}");
    assert!(html.contains("sample") || html.contains("sam-ple"), "{html}");
}

/// **The control.** Any other line break in a cell is a word boundary, in
/// HTML as in markdown: a cell's lines joined bare read `%r/rThursday`.
#[test]
fn test_a_cells_plain_line_break_takes_a_space() {
    let doc = PdfDocument::from_bytes(page_with(&["Trigger on the rising edge", "Thursday only"]))
        .unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("edge Thursday"), "{html}");
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("edge Thursday"), "{md}");
}

#[test]
fn test_table_extraction_cell_joins_a_hyphen_wrapped_word_without_a_space() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let cells: Vec<String> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.clone())
        .collect();
    assert!(cells.iter().all(|c| !c.contains("sam- ple")), "{cells:?}");
}

/// A tagged page: `Table > TR > TD`, the second cell's one marked-content
/// sequence holding two lines, the first ending in `sam-`.
fn tagged_page() -> Vec<u8> {
    let content = "/TD << /MCID 0 >> BDC BT /F1 9 Tf 76 687 Td (0011) Tj ET EMC\n\
                   /TD << /MCID 1 >> BDC BT /F1 9 Tf 144 687 Td (in controller sam-) Tj ET \
                   BT /F1 9 Tf 144 676 Td (ple mode, then hold.) Tj ET EMC\n\
                   /TD << /MCID 2 >> BDC BT /F1 9 Tf 76 655 Td (0100) Tj ET EMC\n\
                   /TD << /MCID 3 >> BDC BT /F1 9 Tf 144 655 Td (Output only) Tj ET EMC";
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
        // 6 root, 7 Document, 8 Table, 9-10 TR, 11-14 TD, 15 ParentTree.
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 15 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] >>".to_string(),
        "<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R 12 0 R] >>".to_string(),
        "<< /Type /StructElem /S /TR /P 8 0 R /K [13 0 R 14 0 R] >>".to_string(),
        "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 1 >>".to_string(),
        "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 2 >>".to_string(),
        "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 3 >>".to_string(),
        "<< /Nums [0 [11 0 R 12 0 R 13 0 R 14 0 R]] >>".to_string(),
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
fn test_tagged_cell_joins_a_hyphen_wrapped_word_without_a_space() {
    let doc = PdfDocument::from_bytes(tagged_page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.contains("sam- ple"), "{md}");
    assert!(md.contains("sample") || md.contains("sam-ple"), "{md}");
    let tables = doc.extract_tables(0).unwrap();
    let cells: Vec<String> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.clone())
        .collect();
    assert!(cells.iter().all(|c| !c.contains("sam- ple")), "{cells:?}");
}
