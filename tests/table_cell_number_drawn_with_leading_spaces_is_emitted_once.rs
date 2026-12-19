//! A cell's text drawn with leading spaces is emitted once.
//!
//! A contents table draws each page number right-aligned by prefixing spaces
//! inside the show string — `(   2) Tj` — so the run's box spans three space
//! advances before the digit. The table claims a run for its cells only where
//! the cell's own glyphs cover it, and three blanks of a 28.8 pt run left the
//! 7.2 pt digit under half of it: the number was emitted in the table and again
//! after it. Blank advances carry no ink (ISO 32000-1:2008 §9.4.4: the space
//! character only moves the pen), so the coverage is measured on the inked
//! part of the run.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Chapter rows in filled cells, with numbers drawn as `(   N)` in Courier.
fn contents_page() -> Vec<u8> {
    let mut content = String::from("BT /F3 16 Tf 237.6 749.6 Td (Table Of Content) Tj ET\n");
    let mut top = 728.35f32;
    for i in 1..=8 {
        content += &format!("0.933 0.98 1 rg 42.52 {top:.2} 510.24 -15 re f\n");
        content += &format!("0.933 0.98 1 rg 481.89 {top:.2} 70.87 -15 re f\n");
        content += &format!("0.933 0.98 1 rg 42.52 {top:.2} 439.37 -15 re f\n");
        let base = top - 14.8;
        content += &format!("0 g BT /F3 12 Tf 42.52 {base:.2} Td (Chapter {i}) Tj ET\n");
        content += &format!("0 g BT /F5 12 Tf 523.96 {:.2} Td (   {}) Tj ET\n", base + 1.0, i + 1);
        top -= 15.0;
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
         /Resources << /Font << /F3 5 0 R /F5 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// Lines of the output that are a page number on their own.
fn lone_numbers(out: &str) -> Vec<String> {
    out.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && l.chars().all(|c| c.is_ascii_digit()))
        .map(str::to_string)
        .collect()
}

#[test]
fn test_markdown_contents_numbers_with_leading_spaces_are_emitted_once() {
    let doc = PdfDocument::from_bytes(contents_page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("| Chapter 1"), "the contents are a table: {md}");
    assert!(
        lone_numbers(&md).is_empty(),
        "the page numbers are in the table, not repeated after it: {md}"
    );
}
