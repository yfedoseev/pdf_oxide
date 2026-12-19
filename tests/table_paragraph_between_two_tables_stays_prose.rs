//! A paragraph between two ruled tables of the same columns is not a row of
//! either.
//!
//! The two tables draw their own vertical edges at the same x positions, and
//! the band between them draws none. A band without verticals is part of the
//! columns around it only while its text keeps to those columns — a contents
//! table's unshaded rows do; a paragraph's lines run across the column
//! boundaries, so it stays prose between the two tables.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let xs = [50.0f32, 200.0, 350.0, 500.0];
    let mut content = String::new();
    let table = |content: &mut String, top: f32, prefix: &str| {
        for r in 0..=3 {
            let y = top - r as f32 * 15.0;
            *content += &format!("0.5 w 50 {y} m 500 {y} l S\n");
        }
        for &x in &xs {
            *content += &format!("0.5 w {x} {top} m {x} {} l S\n", top - 45.0);
        }
        for r in 0..3 {
            let y = top - 11.0 - r as f32 * 15.0;
            for (c, &x) in xs[..3].iter().enumerate() {
                *content += &format!("BT /F1 9 Tf {} {y} Td ({prefix} r{r} c{c}) Tj ET\n", x + 4.0);
            }
        }
    };
    table(&mut content, 700.0, "First");
    let prose = [
        "The survey ran over two rounds, and the answers given in the first one",
        "were checked against the second before the totals below were worked out,",
        "so that a reader can see where the two rounds agree and where they do not.",
        "The second table below gives the same totals for the later round alone.",
    ];
    for (i, line) in prose.iter().enumerate() {
        content += &format!("BT /F1 9 Tf 50 {} Td ({line}) Tj ET\n", 640.0 - i as f32 * 12.0);
    }
    table(&mut content, 580.0, "Second");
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
fn test_a_paragraph_between_two_tables_is_not_a_table_row() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && l.contains("survey ran")),
        "the paragraph stays prose: {md}"
    );
    assert!(md.contains("| First r0 c0"), "{md}");
    assert!(md.contains("| Second r0 c0"), "{md}");
}
