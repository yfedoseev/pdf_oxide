//! Two ruled tables drawn one under the other stay tables.
//!
//! The tables share their column positions and stand a short, empty gap
//! apart. A band that draws no vertical edges joins the columns around it
//! only when it holds rows of text that keep to them (a contents table's
//! unshaded rows); an empty band is the gap between two tables, and read as
//! one table across it the pair was merged and then dropped.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(label: Option<&str>) -> Vec<u8> {
    let xs = [42.52f32, 212.6, 382.68, 552.76];
    let mut content = String::new();
    let mut top = 760.0f32;
    for name in ["First", "Second"] {
        for r in 0..=3 {
            let y = top - r as f32 * 15.0;
            content += &format!("0.5 w 42.52 {y} m 552.76 {y} l S\n");
        }
        for &x in &xs {
            content += &format!("0.5 w {x} {top} m {x} {} l S\n", top - 45.0);
        }
        for r in 0..3 {
            let y = top - 11.0 - r as f32 * 15.0;
            for (c, &x) in xs[..3].iter().enumerate() {
                content += &format!("BT /F1 9 Tf {} {y} Td ({name} r{r} c{c}) Tj ET\n", x + 4.0);
            }
        }
        if name == "First" {
            if let Some(label) = label {
                // A section label in the gap, inside the first column.
                content += &format!("BT /F1 9 Tf 46.52 {} Td ({label}) Tj ET\n", top - 53.0);
            }
        }
        top -= 45.0 + 12.0;
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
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
fn test_two_ruled_tables_stacked_with_a_gap_stay_tables() {
    let doc = PdfDocument::from_bytes(page(None)).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for name in ["First", "Second"] {
        assert!(
            md.lines()
                .any(|l| l.starts_with('|') && l.contains(&format!("{name} r0 c0"))),
            "{name} is a table: {md}"
        );
    }
    let tables = md.lines().filter(|l| l.starts_with("|---")).count();
    assert_eq!(tables, 2, "two tables, not one across the gap: {md}");
}

#[test]
fn test_two_tables_with_a_section_label_between_stay_two_tables() {
    // The gap holds one label, in one column: a heading between two tables,
    // not a row of either.
    let doc = PdfDocument::from_bytes(page(Some("Second part:"))).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let tables = md.lines().filter(|l| l.starts_with("|---")).count();
    assert_eq!(tables, 2, "two tables around the label: {md}");
}
