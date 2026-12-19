//! A band of a table that draws no vertical edges of its own does not divide
//! the table.
//!
//! A contents table shades its chapter rows as two filled cells — the title
//! and the page number — and leaves its paragraph rows unshaded. The column
//! boundaries are the same above and below the unshaded band; the band just
//! draws none. Read as section dividers, the band's two edges split the table
//! into pieces, and the piece holding only `Chapter 1` was too small to be a
//! table and dropped out of it (ISO 32000-1:2008 §8.5.3: a filled rectangle
//! paints an area; it does not end the columns either side of an unpainted
//! one).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn contents_page() -> Vec<u8> {
    let mut content = String::from("BT /F3 16 Tf 237.6 749.6 Td (Table Of Content) Tj ET\n");
    let mut top = 728.35f32;
    let chapter = |content: &mut String, top: f32, label: &str, num: &str| {
        *content += &format!("0.933 0.98 1 rg 42.52 {top:.2} 510.24 -15 re f\n");
        *content += &format!("0.933 0.98 1 rg 481.89 {top:.2} 70.87 -15 re f\n");
        *content += &format!("0.933 0.98 1 rg 42.52 {top:.2} 439.37 -15 re f\n");
        let base = top - 14.8;
        *content += &format!("0 g BT /F3 12 Tf 42.52 {base:.2} Td ({label}) Tj ET\n");
        *content += &format!("0 g BT /F5 12 Tf 523.96 {:.2} Td ({num}) Tj ET\n", base + 1.0);
    };
    chapter(&mut content, top, "Chapter 1", "2");
    top -= 15.0;
    for (label, num) in [
        ("Paragraph 1.1", "3"),
        ("Paragraph 1.2", "4"),
        ("Paragraph 1.3", "5"),
    ] {
        let base = top - 13.0;
        content += &format!("0 g BT /F6 11 Tf 56.69 {base:.2} Td ({label}) Tj ET\n");
        content += &format!("0 g BT /F5 11 Tf 526.4 {base:.2} Td ({num}) Tj ET\n");
        top -= 13.8;
    }
    for i in 2..=8 {
        chapter(&mut content, top, &format!("Chapter {i}"), &format!("{}", i + 4));
        top -= 15.0;
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
         /Resources << /Font << /F3 5 0 R /F5 6 0 R /F6 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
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

#[test]
fn test_the_first_chapter_stays_in_the_contents_table() {
    let doc = PdfDocument::from_bytes(contents_page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let row = md
        .lines()
        .find(|l| l.contains("Chapter 1"))
        .unwrap_or_default();
    assert!(
        row.starts_with('|') && row.contains('2'),
        "Chapter 1 is a row of the table with its page number: {md}"
    );
}
