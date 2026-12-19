//! A column a table leaves unruled in its body is still a column where its
//! entries stand a column gap from their neighbours.
//!
//! A booktabs-style results table draws its column rules in the header rows
//! only. In the body band between them the rule between the method and type
//! columns is absent, and a long method name runs past where the header
//! drew it. That is not a spanning cell: on every line that holds both a
//! method and a type letter the two stand a column gap apart, and the type
//! letter must stay in its own column rather than be fused into the method
//! cell (`+ Skip T`).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Columns at x = 100 | 220 | 300 | 380. The header row (680..700) and the
/// footer row (580..600) draw every column rule; the body band (600..680)
/// only the outer ones.
fn booktabs_table() -> Vec<u8> {
    let mut content = String::from("0.5 w\n");
    for y in [700, 680, 600, 580] {
        content.push_str(&format!("100 {y} m 380 {y} l S\n"));
    }
    for x in [100, 380] {
        content.push_str(&format!("{x} 580 m {x} 700 l S\n"));
    }
    for x in [220, 300] {
        content.push_str(&format!("{x} 680 m {x} 700 l S {x} 580 m {x} 600 l S\n"));
    }
    let runs = [
        (105.0, 687.0, "Method"),
        (225.0, 687.0, "Type"),
        (305.0, 687.0, "Score"),
        // Runs past x = 220 on a line with no type letter.
        (105.0, 665.0, "Base model (Long et al., 2025)"),
        (105.0, 652.0, "+ Skip"),
        (225.0, 652.0, "T"),
        (305.0, 652.0, "26.1"),
        (105.0, 639.0, "+ Cache"),
        (225.0, 639.0, "T"),
        (305.0, 639.0, "27.3"),
        (105.0, 626.0, "+ Ours"),
        (225.0, 626.0, "S"),
        (305.0, 626.0, "28.9"),
        (105.0, 587.0, "Mean"),
        (225.0, 587.0, "-"),
        (305.0, 587.0, "27.4"),
    ];
    content.push_str("BT /F1 10 Tf\n");
    for (x, y, text) in runs {
        let text = text.replace('(', "\\(").replace(')', "\\)");
        content.push_str(&format!("1 0 0 1 {x} {y} Tm ({text}) Tj\n"));
    }
    content.push_str("ET");
    one_page_pdf(&content)
}

fn one_page_pdf(content: &str) -> Vec<u8> {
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
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_a_type_column_beside_long_method_names_is_not_spanned() {
    let doc = PdfDocument::from_bytes(booktabs_table()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let row = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .find(|r| r.cells.iter().any(|c| c.text.contains("Skip")))
        .expect("the table and its `+ Skip` row are found");
    let texts: Vec<&str> = row.cells.iter().map(|c| c.text.trim()).collect();
    assert_eq!(texts, ["+ Skip", "T", "26.1"], "{row:?}");
    assert!(row.cells.iter().all(|c| c.colspan == 1), "{row:?}");
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("| + Skip | T | 26.1 |"), "{md}");
}
