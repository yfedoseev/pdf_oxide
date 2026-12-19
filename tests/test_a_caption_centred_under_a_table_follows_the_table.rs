//! A caption set centred under a table is read right after the table, not
//! after the text that follows it.
//!
//! The page: the last rows of a ruled table, a caption centred under it,
//! then the header line of the next table. Read across the page, the
//! centred caption stands right of a gutter between the table's columns and
//! was read as a column of its own, after the next table's header: on a page
//! of two tables each with its caption under it, both captions came out
//! together after the second table.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Rule strokes (x0, y0, x1, y1), in points, 0.35 pt wide.
const RULES: &[(f32, f32, f32, f32)] = &[
    (311.81, 491.02, 538.58, 491.02),
    (538.58, 491.02, 538.58, 471.02),
    (311.81, 471.02, 311.81, 491.02),
    (198.43, 471.02, 198.43, 451.02),
    (198.43, 451.02, 84.79, 451.02),
    (85.04, 450.77, 85.04, 471.02),
    (198.43, 471.02, 311.81, 471.02),
];

/// Boxes (x, y, width, height, r, g, b, filled), in points.
const BOXES: &[(f32, f32, f32, f32, f32, f32, f32, bool)] = &[];

/// Text runs (x, baseline y, size, text), Helvetica.
const RUNS: &[(f32, f32, f32, &str)] = &[
    (315.06, 478.15, 10.5, "Yes."),
    (88.29, 458.15, 10.5, "P1.14"),
    (201.68, 458.15, 10.5, "Lamp 3"),
    (315.06, 458.15, 10.5, "Yes."),
    (270.83, 432.10, 10.5, "Table 2: First pin list"),
    (88.29, 395.55, 10.5, "Q2 signal"),
    (315.06, 395.55, 10.5, "Default state of Q2"),
];

fn page() -> Vec<u8> {
    let mut content = String::from("0.35 w\n");
    for (x, y, w, h, r, g, b, filled) in BOXES {
        let op = if *filled { "f" } else { "S" };
        content += &format!("{r} {g} {b} rg {x} {y} {w} {h} re {op}\n");
    }
    content += "0 g\n";
    for (x0, y0, x1, y1) in RULES {
        content += &format!("{x0} {y0} m {x1} {y1} l S\n");
    }
    content += "BT\n";
    for (x, y, size, text) in RUNS {
        content += &format!("/F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj\n");
    }
    content += "ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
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
fn test_a_caption_centred_under_a_table_follows_the_table() {
    let md = PdfDocument::from_bytes(page())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    let at = |needle: &str| {
        md.find(needle)
            .unwrap_or_else(|| panic!("{needle} in {md}"))
    };
    assert!(at("Lamp 3") < at("Table 2: First pin list"), "{md}");
    assert!(at("Table 2: First pin list") < at("Q2 signal"), "{md}");
    assert_eq!(md.matches("Table 2: First pin list").count(), 1, "{md}");
}

#[test]
fn test_a_caption_centred_under_a_table_follows_the_table_in_html() {
    let html = PdfDocument::from_bytes(page())
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap();
    let at = |needle: &str| {
        html.find(needle)
            .unwrap_or_else(|| panic!("{needle} in {html}"))
    };
    assert!(at("Lamp 3") < at("Table 2: First pin list"), "{html}");
    assert!(at("Table 2: First pin list") < at("Q2 signal"), "{html}");
}
