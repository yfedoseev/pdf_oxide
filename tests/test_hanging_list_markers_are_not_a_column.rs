//! A bulleted list set with hanging markers is read item by item, not as a
//! column of bullets followed by a column of text.
//!
//! A list whose markers hang in their own narrow column — a bullet at one x,
//! the item's text a few points to its right, every line — shows the same
//! gap at the same x on every line. The reading-order pass took that gap for
//! the gutter of two columns of prose and read every bullet first, then every
//! item. A column of prose fills its lines up to the gutter; a column of
//! markers holds one glyph per line.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const ITEMS: [&str; 14] = [
    "Contactless transmission of data and supply energy",
    "Operating frequency of 13.56 MHz",
    "Data transfer of 106 kbit per second",
    "Data integrity of 16-bit CRC and parity",
    "Operating distance up to 100 mm depending on field strength",
    "True anticollision for several tags in the field",
    "Unique serial number for each device",
    "Memory organised in pages of four bytes",
    "Field programmable read-only locking function",
    "Configurable password protection of the memory",
    "Data retention of ten years",
    "Write endurance of one hundred thousand cycles",
    "Counter function for read commands",
    "Signature for originality verification",
];

/// A page: a margin heading at x 50, fourteen items each drawn as a bullet
/// at x 150 and its text at x 165 on one baseline, a second margin heading,
/// and a footer.
fn page() -> Vec<u8> {
    let mut content = String::from("BT /F2 14 Tf 50 720 Td (2. Features and benefits) Tj ET\n");
    for (i, item) in ITEMS.iter().enumerate() {
        let y = 690.0 - 14.5 * i as f32;
        content.push_str(&format!(
            "BT /F1 10 Tf 150 {y} Td (\\225) Tj ET\nBT /F1 10 Tf 165 {y} Td ({item}) Tj ET\n"
        ));
    }
    content.push_str("BT /F2 14 Tf 50 460 Td (3. Applications) Tj ET\n");
    content
        .push_str("BT /F1 10 Tf 165 440 Td (Smart advertisement and goods authentication) Tj ET\n");
    content.push_str("BT /F1 6 Tf 50 60 Td (Product data sheet, revision 3) Tj ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

/// Every item follows its own bullet: in reading order each item's text
/// comes right after a bullet and before the next item.
fn assert_items_in_order(s: &str) {
    let mut at = 0;
    for item in ITEMS {
        let found = s[at..]
            .find(item)
            .unwrap_or_else(|| panic!("{item:?} after {at}:\n{s}"));
        let between = &s[at..at + found];
        assert!(
            between.contains('•') || between.contains("- "),
            "a bullet precedes {item:?}, not all bullets first:\n{s}"
        );
        at += found + item.len();
    }
}

#[test]
fn test_text_reads_each_item_after_its_bullet() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert_items_in_order(&doc.extract_text(0).unwrap());
}

#[test]
fn test_markdown_writes_each_item_as_a_list_item() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for item in ITEMS {
        assert!(md.lines().any(|l| l.trim() == format!("- {item}")), "`- {item}`:\n{md}");
    }
}
