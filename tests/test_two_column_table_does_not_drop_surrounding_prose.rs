//! A two-column page with a ruled table in one column must not drop the
//! surrounding prose from `extract_text`.
//!
//! ISO 32000-1:2008 §9.4 / §9.10: a show operator paints glyphs, and those
//! glyphs are extractable text. `extract_text` enables table extraction and
//! then drops flow spans a detected table already renders. When the table's
//! box is inflated over the neighbouring column, or when a two-column body
//! is itself taken as a grid, the retain filter removes prose the table
//! never re-emits — while `to_markdown` / `to_html` still carry it.
//!
//! Unique tokens (`EXPLAINEDBYDAMPING`, `LORENTZFORCECONSTANT`) sit only in
//! the prose, never in a table cell, so a loss cannot be "the table ate a
//! duplicate".

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Untagged two-column journal page: lead sentence, a 2×2 ruled table,
/// then a right-column paragraph. The two unique tokens appear only in
/// the prose.
fn two_column_with_table_pdf() -> Vec<u8> {
    let mut content = Vec::new();
    // Ruled 2×2 table in the left column (booktabs-style hlines + vlines).
    content.extend_from_slice(b"0 J 0 j 0.6 w\n");
    content.extend_from_slice(b"50 640 m 280 640 l S\n");
    content.extend_from_slice(b"50 610 m 280 610 l S\n");
    content.extend_from_slice(b"50 580 m 280 580 l S\n");
    content.extend_from_slice(b"50 550 m 280 550 l S\n");
    content.extend_from_slice(b"50 550 m 50 640 l S\n");
    content.extend_from_slice(b"165 550 m 165 640 l S\n");
    content.extend_from_slice(b"280 550 m 280 640 l S\n");
    // One BDC /MCID for the whole page, the way a producer marks content
    // without a structure tree. The untagged assembler must not treat that
    // id as "this span belongs to the table".
    content.extend_from_slice(b"/P << /MCID 0 >> BDC\n");
    content.extend_from_slice(b"BT /F1 10 Tf\n");
    // Lead prose, left column, above the table.
    content.extend_from_slice(
        b"1 0 0 1 50 700 Tm (This can be explained EXPLAINEDBYDAMPING by damping) Tj\n",
    );
    // Table cells.
    content.extend_from_slice(b"1 0 0 1 55 620 Tm (mass) Tj\n");
    content.extend_from_slice(b"1 0 0 1 170 620 Tm (77.2 g) Tj\n");
    content.extend_from_slice(b"1 0 0 1 55 590 Tm (stiffness) Tj\n");
    content.extend_from_slice(b"1 0 0 1 170 590 Tm (12.3 k) Tj\n");
    content.extend_from_slice(b"1 0 0 1 55 560 Tm (damping) Tj\n");
    content.extend_from_slice(b"1 0 0 1 170 560 Tm (15.93) Tj\n");
    // Right column prose — never inside the table's x-range.
    content.extend_from_slice(b"1 0 0 1 320 700 Tm (The LORENTZFORCECONSTANT of the coil) Tj\n");
    content.extend_from_slice(b"1 0 0 1 320 680 Tm (is measured independently) Tj\n");
    content.extend_from_slice(b"ET\nEMC");
    build_pdf(&content)
}

fn build_pdf(content: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    let obj = |pdf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &[u8]| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, &mut off, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut pdf,
        &mut off,
        5,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for id in 1..6 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_extract_text_keeps_prose_beside_a_ruled_table() {
    let doc = PdfDocument::from_bytes(two_column_with_table_pdf()).expect("parse");
    let text = doc.extract_text(0).expect("extract_text");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("to_markdown");
    let html = doc.to_html(0, &opts).expect("to_html");

    for (surface, body) in [
        ("text", text.as_str()),
        ("md", md.as_str()),
        ("html", html.as_str()),
    ] {
        assert!(
            body.contains("EXPLAINEDBYDAMPING"),
            "{surface} dropped the left-column prose the table does not contain: {body:?}"
        );
        assert!(
            body.contains("LORENTZFORCECONSTANT"),
            "{surface} dropped the right-column prose the table does not contain: {body:?}"
        );
    }
}

#[test]
fn test_markdown_still_carries_the_prose_when_tables_are_on() {
    // Premise: the converter surface that already keeps the tokens must
    // still keep them after the extract_text fix — we are not teaching
    // markdown to hide a text-surface loss.
    let doc = PdfDocument::from_bytes(two_column_with_table_pdf()).expect("parse");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown");
    assert!(md.contains("EXPLAINEDBYDAMPING"), "md lost lead prose: {md}");
    assert!(md.contains("LORENTZFORCECONSTANT"), "md lost right column: {md}");
}
