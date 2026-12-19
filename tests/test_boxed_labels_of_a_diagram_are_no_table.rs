//! Boxes of a diagram, each holding one label, are no table.
//!
//! A block diagram draws a few boxes, a label set inside each, and lines
//! joining them. Their edges run beside the labels as a table's column
//! rules run beside its cells, and the boxes were read as a grid: the
//! labels came out as a Markdown table of mostly empty cells. A table's
//! columns are divided by rules that run down its rows; separate boxes with
//! a label each are figure content.
//! The page draws a block diagram, reduced from a data sheet: the blocks'
//! boxes, wires drawn as lines and as thin bars between them, and a label
//! in some of the boxes (`PGA2`, `DS` over `ADC2`, …).
//! Expected: no table, and each label read once in text and Markdown.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LABELS: [&str; 3] = ["PGA2", "DS", "ADC2"];

fn page() -> Vec<u8> {
    // A block diagram, reduced from a data sheet to what makes its boxes
    // look like a grid: the blocks' boxes, wires drawn as lines and as thin
    // bars between them, and a label in some of the boxes.
    let rects: [(f32, f32, f32, f32); 9] = [
        (458.9, 252.5, 28.9, 136.9),
        (156.5, 252.1, 24.8, 111.8),
        (499.2, 276.2, 20.3, 10.7),
        (292.7, 385.8, 41.7, 25.5),
        (415.1, 324.7, 35.4, 27.1),
        (200.0, 323.7, 107.1, 6.0),
        (190.3, 323.6, 25.3, 29.3),
        (200.0, 263.3, 227.1, 6.0),
        (190.3, 263.3, 25.3, 29.3),
    ];
    let lines: [(f32, f32, f32, f32); 14] = [
        (491.1, 295.2, 528.5, 295.2),
        (515.5, 286.9, 515.5, 295.2),
        (503.2, 286.9, 503.2, 311.2),
        (438.3, 356.0, 438.3, 401.0),
        (168.9, 193.4, 168.9, 248.5),
        (488.0, 270.7, 532.1, 270.7),
        (326.9, 349.8, 326.9, 385.8),
        (300.2, 326.6, 300.2, 385.8),
        (450.7, 338.3, 456.1, 338.3),
        (181.4, 328.1, 187.6, 328.1),
        (320.1, 349.8, 427.1, 349.8),
        (450.7, 278.0, 456.1, 278.0),
        (181.4, 287.8, 187.6, 287.8),
        (392.2, 193.4, 392.2, 289.6),
    ];
    let labels: [(&str, f32, f32, f32); 7] = [
        ("SPI", 506.5, 361.3, 4.8),
        ("MUX", 162.5, 306.3, 5.8),
        ("DS", 433.9, 279.5, 5.0),
        ("RESP", 502.7, 279.8, 4.8),
        ("PGA2", 193.8, 276.0, 4.8),
        ("ADC2", 430.2, 273.2, 5.0),
        ("Amplifier", 210.3, 216.3, 4.8),
    ];
    let mut c = String::from("0.5 w\n");
    for (x, y, w, h) in rects {
        c.push_str(&format!("{x} {y} {w} {h} re S\n"));
    }
    for (x0, y0, x1, y1) in lines {
        c.push_str(&format!("{x0} {y0} m {x1} {y1} l S\n"));
    }
    for (label, x, y, size) in labels {
        c.push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({label}) Tj ET\n"));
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
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_block_diagrams_boxes_are_no_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    assert!(
        doc.extract_tables(0).expect("tables").is_empty(),
        "the boxes were read as a table"
    );
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.contains('|'), "a table was written: {md}");
    let text = doc.extract_text(0).expect("text");
    for out in [&md, &text] {
        for label in LABELS {
            assert_eq!(out.matches(label).count(), 1, "{label} not read once: {out}");
        }
    }
}
