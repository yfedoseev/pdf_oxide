//! A diagram's labels — three boxes side by side, four labels stacked in
//! each — set between sentences that run across them are no tables in
//! Markdown. A block of aligned lines is cut only at its top and foot (a
//! paragraph or a title set close above or below a table); a sentence
//! between two stacks of labels is text the labels run through, and the
//! block is no table.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

const BOXES: [f32; 3] = [90.0, 250.0, 410.0];
const UPPER: [&str; 4] = ["Record", "Owner key", "Hash", "Signature"];
const LOWER: [&str; 4] = ["Block", "Prev hash", "Nonce", "Root"];
const SENTENCES: [(f32, &str); 3] = [
    (
        740.0,
        "The chain of records below links each record to the one before it by its hash.",
    ),
    (
        650.0,
        "Each block below holds the hash of the block before it and a nonce found by search.",
    ),
    (
        560.0,
        "The figure shows how a change to one record breaks every link after it in the chain.",
    ),
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (y, text) in SENTENCES {
        c.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({text}) Tj ET\n"));
    }
    for (top, labels) in [(712.0f32, UPPER), (630.0, LOWER)] {
        for x in BOXES {
            for (k, label) in labels.iter().enumerate() {
                let y = top - 13.0 * k as f32;
                c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({label}) Tj ET\n"));
            }
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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
fn test_labels_in_boxes_between_sentences_are_no_tables_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('|')), "the labels are no tables: {md}");
    for label in UPPER.iter().chain(LOWER.iter()) {
        assert!(md.contains(label), "{label} is kept: {md}");
    }
}
