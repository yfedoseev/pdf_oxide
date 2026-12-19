//! A row set as one run across two ruled columns is printed once.
//!
//! A table's cells are boxes of the ruled grid; the run's own ink box is its
//! glyphs' extent. A grid whose rules sit a point or two off the baselines
//! leaves the box of a run that spans two columns straddling the row's lower
//! edge. The run belongs to the row its middle is in, and so to the cells the
//! table renders; refused for the row test, every such run was printed with
//! the table and again after it as a value-only line.

use pdf_oxide::document::PdfDocument;

const ROWS: usize = 8;

/// A ruled three-column grid, rows 18.4 pt high, whose text baselines lie
/// 2 pt below each row's lower rule, so a run's box straddles it. The labels are their own runs; the two
/// values of a row are drawn as one run with padding between them.
fn offset_grid_pdf() -> Vec<u8> {
    let top = 720.0f32;
    let row_h = 18.4f32;
    let bottom = top - row_h * (ROWS as f32 + 1.0);
    let mut content = String::new();
    content.push_str("0.5 w\n");
    for r in 0..=(ROWS + 1) {
        let y = top - row_h * r as f32;
        content.push_str(&format!("72 {y:.1} m 527 {y:.1} l S\n"));
    }
    for x in [72, 308, 435, 527] {
        content.push_str(&format!("{x} {top:.1} m {x} {bottom:.1} l S\n"));
    }
    content.push_str("BT /F1 12 Tf\n");
    let header_y = top - row_h - 2.0;
    content.push_str(&format!("1 0 0 1 76 {header_y:.1} Tm (Format) Tj\n"));
    content.push_str(&format!("1 0 0 1 312 {header_y:.1} Tm (Stamp      Serial) Tj\n"));
    for r in 0..ROWS {
        let y = top - row_h * (r as f32 + 2.0) - 2.0;
        content.push_str(&format!("1 0 0 1 76 {y:.1} Tm (Label {r}) Tj\n"));
        content.push_str(&format!(
            "1 0 0 1 312 {y:.1} Tm (2012-03-14 13:30:55      4098{r}.563139) Tj\n"
        ));
    }
    content.push_str("ET");
    build_minimal_pdf_raw(content.as_bytes(), b"/Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]")
}

#[test]
fn test_a_run_across_two_ruled_columns_is_printed_once() {
    let doc = PdfDocument::from_bytes(offset_grid_pdf()).expect("parse fixture");
    let tables = doc.extract_tables(0).expect("extract tables");
    assert!(!tables.is_empty(), "fixture must detect as a table, or this proves nothing");
    let text = doc.extract_text(0).expect("extract text");
    for r in 0..ROWS {
        let serial = format!("4098{r}.563139");
        assert_eq!(
            text.matches(&serial).count(),
            1,
            "serial {serial} is drawn once and must be printed once:\n{text}"
        );
    }
    assert_eq!(text.matches("2012-03-14").count(), ROWS, "{text}");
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
    pdf.extend_from_slice(b" /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n");

    let off4 = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let off5 = pdf.len();
    pdf.extend_from_slice(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
    );

    let xref_pos = pdf.len();
    let offsets = [0usize, off1, off2, off3, off4, off5];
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
