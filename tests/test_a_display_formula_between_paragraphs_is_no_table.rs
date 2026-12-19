//! A display formula set between two paragraphs, each paragraph line running
//! across the formula's pieces, is read as text and not as a table in
//! Markdown: three fractions side by side, the pieces of their tall brackets
//! above, their numerators, the formula's line and their denominators each
//! stand a fraction of an em from the next, and fill a grid of three columns
//! over four lines that a table's rows, set a line apart, would also fill.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A run: font (`F1` roman, `F2` italic), x, y, text; all at 10 pt.
const RUNS: [(&str, f32, f32, &str); 16] = [
    (
        "F1",
        72.0,
        720.0,
        "The force on the body follows from the three terms below, each a ratio of",
    ),
    (
        "F1",
        72.0,
        708.0,
        "the measured quantities, and the sum is the total we report here in full.",
    ),
    ("F1", 150.0, 688.0, "( !"),
    ("F1", 260.0, 688.0, "! !"),
    ("F1", 370.0, 688.0, "! ( !"),
    ("F2", 152.0, 680.0, "k 1"),
    ("F2", 262.0, 680.0, "1 1"),
    ("F2", 372.0, 680.0, "G 1"),
    ("F2", 140.0, 673.0, "M = 2 - - a"),
    ("F2", 250.0, 673.0, "+ kF a + - a"),
    ("F2", 360.0, 673.0, "+ + + a (39)"),
    ("F2", 152.0, 666.0, "2 2"),
    ("F2", 262.0, 666.0, "2 2"),
    ("F2", 372.0, 666.0, "k 2"),
    (
        "F1",
        72.0,
        646.0,
        "where the terms are as defined above and the sum runs over all of the states",
    ),
    (
        "F1",
        72.0,
        634.0,
        "of the system that the model admits under the stated constraints of the method.",
    ),
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (font, x, y, text) in RUNS {
        // A bracket of the formula is a string delimiter of the content.
        let text = text.replace('(', "\\(").replace(')', "\\)");
        c.push_str(&format!("BT /{font} 10 Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_a_display_formula_between_paragraphs_is_no_table_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('|')), "the formula is no table: {md}");
    let html = doc.to_html(0, &opts).expect("html");
    assert!(!html.contains("<table"), "the formula is no table: {html}");
    // Each run's words are kept (signs Markdown escapes left aside).
    for (_, _, _, text) in RUNS {
        for word in text
            .split_whitespace()
            .filter(|w| w.chars().all(char::is_alphanumeric))
        {
            assert!(md.contains(word), "{word} is kept: {md}");
        }
    }
}
