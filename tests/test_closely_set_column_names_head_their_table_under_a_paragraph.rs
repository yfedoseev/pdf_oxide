//! A table of five columns set close together — bold 7 pt column names
//! about as wide as the 46 pt pitch of the columns, a few points between one
//! name and the next — under a paragraph line and over a closing line keeps
//! its names as its header row, and neither line is a row of it, in
//! Markdown. The names stand where their columns' values stand; the lines
//! of prose run across the columns.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

const NAMES: [&str; 5] = [
    "Throughput",
    "Saturation",
    "Resistance",
    "Inductance",
    "Conductance",
];
const ABOVE: &str = "The measured values for each sample are listed below.";
const BELOW: &str = "The values were taken at room temperature over three days.";

fn page() -> Vec<u8> {
    let mut c = format!("BT /F1 10 Tf 72 740 Td ({ABOVE}) Tj ET\n");
    for (k, name) in NAMES.iter().enumerate() {
        c.push_str(&format!("BT /F2 7 Tf {} 712 Td ({name}) Tj ET\n", 72 + 46 * k));
    }
    for r in 0..4 {
        for k in 0..5 {
            let value = format!("{}.{r}", 10 + r * 7 + k * 3);
            c.push_str(&format!(
                "BT /F1 7 Tf {} {} Td ({value}) Tj ET\n",
                72 + 46 * k,
                700 - 10 * r
            ));
        }
    }
    c.push_str(&format!("BT /F1 10 Tf 72 640 Td ({BELOW}) Tj ET\n"));
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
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
fn test_closely_set_column_names_head_their_table_and_the_prose_is_no_row() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let rows: Vec<&str> = md
        .lines()
        .filter(|l| l.starts_with('|') && !l.contains("---"))
        .collect();
    assert_eq!(rows.len(), 5, "a header and four rows: {md}");
    for name in NAMES {
        assert!(rows[0].contains(name), "{name} heads its column: {md}");
    }
    assert!(
        !rows
            .iter()
            .any(|r| r.contains("measured") || r.contains("temperature")),
        "{md}"
    );
}
