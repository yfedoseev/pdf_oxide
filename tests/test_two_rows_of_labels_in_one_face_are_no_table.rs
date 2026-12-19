//! Two rows of four labels set in one face, a gutter between the columns —
//! a chart's legend under its panels, a strip of two-line link buttons — are
//! no table in Markdown: two rows read from text alone make a table only as
//! label and value pairs, a label in one face and its value in another. The
//! buttons' links are kept on their words.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// Two rows of four labels, each label at its column's x.
const XS: [f32; 4] = [72.0, 192.0, 312.0, 432.0];
const LEGEND: [[&str; 4]; 2] = [
    ["Alpha", "Beta", "Gamma", "Delta"],
    ["Kappa", "Lambda", "Sigma", "Omega"],
];
const BUTTONS: [[&str; 4]; 2] = [
    ["Product", "Sample", "Library", "Support"],
    ["Folder", "Order", "Notes", "Forum"],
];

/// A page: a paragraph line, the two rows at 10 pt, a paragraph line; with
/// `links`, a URI link annotation over each column's two labels.
fn page(rows: &[[&str; 4]; 2], links: bool) -> Vec<u8> {
    let mut c = String::from(
        "BT /F1 10 Tf 72 720 Td (A paragraph of running text sets the scene for the rows below.) Tj ET\n",
    );
    for (k, row) in rows.iter().enumerate() {
        let y = 690.0 - 12.0 * k as f32;
        for (x, label) in XS.iter().zip(row) {
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({label}) Tj ET\n"));
        }
    }
    c.push_str(
        "BT /F1 10 Tf 72 640 Td (Another paragraph of running text follows the rows here.) Tj ET\n",
    );
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        String::new(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut annots = Vec::new();
    if links {
        for (k, x) in XS.iter().enumerate() {
            annots.push(format!("{} 0 R", objects.len() + 1));
            objects.push(format!(
                "<< /Type /Annot /Subtype /Link /Rect [{} 674 {} 702] /Border [0 0 0] \
                 /A << /S /URI /URI (https://example.com/item{k}) >> >>",
                x - 1.0,
                x + 60.0
            ));
        }
    }
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [{}] >>",
        annots.join(" ")
    );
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

fn markdown(bytes: Vec<u8>) -> String {
    PdfDocument::from_bytes(bytes)
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown")
}

#[test]
fn test_a_legend_of_two_rows_in_one_face_is_no_table() {
    let md = markdown(page(&LEGEND, false));
    assert!(!md.lines().any(|l| l.starts_with('|')), "the legend is no table: {md}");
    for label in LEGEND.iter().flatten() {
        assert!(md.contains(label), "{label} is kept: {md}");
    }
}

#[test]
fn test_a_strip_of_link_buttons_keeps_its_links_and_is_no_table() {
    let md = markdown(page(&BUTTONS, true));
    assert!(!md.lines().any(|l| l.starts_with('|')), "the strip is no table: {md}");
    for k in 0..4 {
        assert!(md.contains(&format!("https://example.com/item{k}")), "link {k} is kept: {md}");
    }
}
