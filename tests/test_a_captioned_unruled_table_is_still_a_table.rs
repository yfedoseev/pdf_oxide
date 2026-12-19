//! An unruled table with its caption on the line above is detected.
//!
//! The spatial detector's candidate region for a line-less grid grows to
//! take in a caption set flush with the first column — `Table 3. Results
//! by region and quarter` — and the caption, dealt across the grid's
//! columns, is a row that reads as prose: it crosses a sentence boundary
//! (`3. Results`) and most of its cells start lowercase (`by region`,
//! `and`, `quarter`). `looks_like_prose_paragraph` condemned the whole
//! table on that one row, and `extract_tables` returned nothing for a
//! 26-row, 6-column table it finds the moment the caption is removed. The
//! reporter pins v0.3.70 for the table, which is their document's only
//! source of `TD`/`TH` tags.
//!
//! A table is prose when its rows are, not when one of them is: the
//! prose-shaped rows must be a third of the table's rows. A two- or
//! three-row fabrication is still caught by its one row.

use pdf_oxide::PdfDocument;

const ROWS: usize = 26;
const XS: [f32; 6] = [72.0, 200.0, 270.0, 340.0, 410.0, 480.0];

fn run(x: f32, y: f32, size: f32, text: &str) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

/// The row labels: generated, distinct, letters only.
fn label(row: usize) -> String {
    format!("Region{}{}", (b'A' + (row / 5) as u8) as char, (b'a' + (row % 5) as u8) as char)
}

fn value(row: usize, col: usize) -> String {
    format!("{}.{}", (row * 37 + col * 11) % 900 + 100, (row + col) % 10)
}

fn page(with_caption: bool) -> Vec<u8> {
    let mut c = String::new();
    if with_caption {
        c.push_str(&run(72.0, 740.0, 12.0, "Table 3. Results by region and quarter"));
    }
    for (col, head) in ["Region", "Q1", "Q2", "Q3", "Q4", "Total"]
        .iter()
        .enumerate()
    {
        c.push_str(&run(XS[col], 715.0, 9.0, head));
    }
    for row in 0..ROWS {
        let y = 715.0 - 12.0 * (row + 1) as f32;
        c.push_str(&run(XS[0], y, 9.0, &label(row)));
        for col in 1..6 {
            c.push_str(&run(XS[col], y, 9.0, &value(row, col)));
        }
    }
    build_page(&c)
}

fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// The control: without the caption the table is found.
#[test]
fn test_the_table_is_found_without_its_caption() {
    let doc = PdfDocument::from_bytes(page(false)).expect("opens");
    let tables = doc.extract_tables(0).expect("tables");
    assert_eq!(tables.len(), 1, "the control table");
    assert!(tables[0].rows.len() >= ROWS, "rows: {}", tables[0].rows.len());
}

/// The defect: with the caption above it, the same table was nothing.
#[test]
fn test_the_table_is_found_with_its_caption() {
    let doc = PdfDocument::from_bytes(page(true)).expect("opens");
    let tables = doc.extract_tables(0).expect("tables");
    assert_eq!(
        tables.len(),
        1,
        "a caption on the line above a 26-row table is one prose-shaped row, not a \
         paragraph"
    );
    assert!(
        tables[0].rows.len() >= ROWS,
        "the table keeps its rows: {}",
        tables[0].rows.len()
    );
    let data_rows = tables[0]
        .rows
        .iter()
        .filter(|r| r.cells.iter().filter(|c| !c.text.trim().is_empty()).count() >= 6)
        .count();
    assert!(data_rows >= ROWS, "six cells on every data row: {data_rows}");
}
