//! A ruled table of two rows whose second row holds two cells of wrapped
//! prose side by side, each of two paragraphs parted by a blank line: the
//! cells' lines are lines of one cell each, not rows, however many of them
//! stand level with a line of the other cell; the paragraphs part at a
//! blank line of their own cell, not at one across the row (ISO 32000-1:2008
//! §14.8.4.3.4: a cell holds its content, wrapped as it may be).

use pdf_oxide::document::PdfDocument;

const LEFT: [&str; 7] = [
    "Velum ort lands the",
    "carrier on its rail and",
    "holds it there for the",
    "",
    "A second turn of the",
    "crank frees the latch",
    "and the rail lets go.",
];
const RIGHT: [&str; 7] = [
    "The quill rests in the",
    "groove until the plate",
    "is lifted clear again",
    "by the lever beneath.",
    "",
    "Then the plate drops",
    "back on its stop pins.",
];

fn page() -> Vec<u8> {
    page_of(&LEFT, &RIGHT)
}

fn page_of(left: &[&str], right: &[&str]) -> Vec<u8> {
    let top = 842.0f32;
    // Two columns, a head row and a body row, every cell closed.
    let mut c = String::from("0 G 0.5 w\n");
    for y in [100.0f32, 120.0, 220.0] {
        c.push_str(&format!("72 {} m 372 {} l S\n", top - y, top - y));
    }
    for x in [72.0f32, 222.0, 372.0] {
        c.push_str(&format!("{x} {} m {x} {} l S\n", top - 100.0, top - 220.0));
    }
    c.push_str("BT /F1 9 Tf\n");
    c.push_str(&format!("1 0 0 1 76 {} Tm (Step) Tj\n", top - 113.0));
    c.push_str(&format!("1 0 0 1 226 {} Tm (Note) Tj\n", top - 113.0));
    for (k, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let y = top - 132.0 - 11.0 * k as f32;
        if !l.is_empty() {
            c.push_str(&format!("1 0 0 1 76 {y} Tm ({l}) Tj\n"));
        }
        if !r.is_empty() {
            c.push_str(&format!("1 0 0 1 226 {y} Tm ({r}) Tj\n"));
        }
    }
    c.push_str("ET");
    pdf(c.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(), content, b"\nendstream"].concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
    ];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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
fn test_two_cells_of_wrapped_paragraphs_side_by_side_stay_one_row() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let table = tables
        .iter()
        .find(|t| {
            t.rows
                .iter()
                .any(|r| r.cells.iter().any(|c| c.text.contains("Velum")))
        })
        .unwrap_or_else(|| panic!("a table holds the cells: {tables:?}"));
    assert_eq!(table.rows.len(), 2, "a head row and one body row: {tables:?}");
    assert!(table.rows[1].cells[0].text.contains("rail lets go"), "{tables:?}");
    assert!(table.rows[1].cells[1].text.contains("stop pins"), "{tables:?}");
}

/// Paragraphs that part at the same line in both cells share a blank line
/// across the row, as a tally's groups do; their lines run on to the cell's
/// edge as wrapped prose, and they are never cut into a row a line.
#[test]
fn test_cells_of_paragraphs_parted_at_one_line_stay_one_row() {
    const L: [&str; 8] = [
        "Velum ort lands the",
        "carrier on its rail and",
        "",
        "A second turn of the",
        "crank frees the latch",
        "and the rail lets go.",
        "",
        "It rests there again.",
    ];
    const R: [&str; 8] = [
        "The quill rests in the",
        "groove until the plate",
        "",
        "Then the plate drops",
        "back on its stop pins",
        "",
        "and the quill rises up",
        "to its place at last.",
    ];
    let doc = PdfDocument::from_bytes(page_of(&L, &R)).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    // Read as a table or as text, the paragraphs are never cut a row a line.
    for t in tables.iter().filter(|t| {
        t.rows
            .iter()
            .any(|r| r.cells.iter().any(|c| c.text.contains("Velum")))
    }) {
        assert!(t.rows.len() <= 2, "a head row and one body row at most: {tables:?}");
    }
}
