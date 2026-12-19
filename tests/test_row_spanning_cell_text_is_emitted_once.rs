//! A ruled table whose cell spans two rows prints that cell's text once.
//!
//! `extract_text` renders a detected table through `Table::render_text()` and
//! drops from the flow the spans each cell absorbs. A merged cell's run is set
//! across the rule the neighbouring columns draw between its two rows, and the
//! extractor gives it to the upper row; the run's box reaches below that row's
//! rule, so the cell's box did not contain it, and the run was printed with
//! the table and again after it.

use pdf_oxide::document::PdfDocument;

/// A price table: a header row and two product rows. The voltage column holds
/// one value for both products, drawn once across the rule between them;
/// that column has no rule there.
fn row_spanning_cell_pdf() -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(b"0 J 0 j 0.5 w\n");
    // Vertical rules at every column edge.
    for x in [100, 200, 300, 400, 500] {
        content.extend_from_slice(format!("{x} 610 m {x} 700 l S\n").as_bytes());
    }
    // Row rules across the table, except the voltage column between the two
    // product rows.
    for y in [700, 670, 610] {
        content.extend_from_slice(format!("100 {y} m 500 {y} l S\n").as_bytes());
    }
    content.extend_from_slice(b"100 640 m 300 640 l S 400 640 m 500 640 l S\n");
    content.extend_from_slice(b"BT /F1 10 Tf\n");
    for (x, y, cell) in [
        (105, 682, "Type"),
        (205, 682, "Model"),
        (305, 682, "Voltage"),
        (405, 682, "Watts"),
        (105, 652, "Switch"),
        (205, 652, "DEP1015A"),
        (405, 652, "5.0W"),
        (105, 622, "Dimmer"),
        (205, 622, "DEP2015A"),
        (405, 622, "7.5W"),
    ] {
        content.extend_from_slice(format!("1 0 0 1 {x} {y} Tm ({cell}) Tj\n").as_bytes());
    }
    // The merged cell's value, its baseline under the rule the other columns
    // draw between the rows. Its tilde is set in another font, so the page
    // keeps it as three runs while the cell holds the word `AC100~254V`.
    content.extend_from_slice(b"1 0 0 1 305 636 Tm (AC100) Tj\n");
    content.extend_from_slice(b"/F2 10 Tf 1 0 0 1 335.57 636 Tm (~) Tj\n");
    content.extend_from_slice(b"/F1 10 Tf 1 0 0 1 341.57 636 Tm (254V) Tj\n");
    content.extend_from_slice(b"ET");
    build_minimal_pdf_raw(&content, b"/Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]")
}

#[test]
fn test_row_spanning_cell_text_is_emitted_once() {
    let doc = PdfDocument::from_bytes(row_spanning_cell_pdf()).expect("parse fixture");
    let tables = doc.extract_tables(0).expect("extract tables");
    assert!(
        !tables.is_empty(),
        "fixture must detect as a table, otherwise this test proves nothing"
    );
    let text = doc.extract_text(0).expect("extract text");
    for run in ["AC100~254V", "DEP1015A", "DEP2015A", "5.0W", "7.5W"] {
        assert_eq!(text.matches(run).count(), 1, "{run} is drawn once:\n{text}");
    }
}

fn build_minimal_pdf_raw(content: &[u8], page_extra: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();

    let off1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    let off2 = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    let off3 = pdf.len();
    pdf.extend_from_slice(b"3 0 obj\n<< ");
    pdf.extend_from_slice(page_extra);
    pdf.extend_from_slice(
        b" /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>\nendobj\n",
    );

    let off4 = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let off5 = pdf.len();
    pdf.extend_from_slice(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
    );

    let off6 = pdf.len();
    pdf.extend_from_slice(
        b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>\nendobj\n",
    );

    let xref_pos = pdf.len();
    let offsets = [0usize, off1, off2, off3, off4, off5, off6];
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(format!("{:010} 65535 f\r\n", 0).as_bytes());
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{:010} 00000 n\r\n", off).as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            offsets.len(),
            xref_pos
        )
        .as_bytes(),
    );
    pdf
}
