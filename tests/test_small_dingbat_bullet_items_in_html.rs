//! Items marked by a small dingbat bullet drawn as its own run are list
//! items in HTML as in Markdown.
//!
//! A bullet set in ZapfDingbats at a smaller size than the item text is its
//! own run, followed on its line by the item's text. HTML opened a list for
//! the bullet, found the item empty once the marker was stripped, and wrote
//! the text that followed as a paragraph, `● Any…` included; Markdown wrote
//! the marker with a doubled space (`-  Any`).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const ITEMS: [&str; 2] = [
    "Any tolls you are paying that relate to that mooring",
    "A fair share of your other harbour tolls",
];

/// A page: a lead-in line, then two items, each a 6 pt ZapfDingbats `l`
/// (●) followed on its baseline by 10 pt Helvetica text starting with a
/// space.
fn page() -> Vec<u8> {
    let mut content =
        String::from("BT /F1 10 Tf 222 712 Td (Include on lines 2 through 5:) Tj ET\n");
    for (i, item) in ITEMS.iter().enumerate() {
        let y = 700.0 - 21.0 * i as f32;
        content.push_str(&format!(
            "BT /F2 6 Tf 222 {} Td (l) Tj ET\nBT /F1 10 Tf 228.4 {y} Td ( {item}) Tj ET\n",
            y + 1.1
        ));
    }
    content.push_str(
        "BT /F1 10 Tf 222 640 Td (Do not include deductions related to exempt income.) Tj ET",
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /ZapfDingbats >>".to_string(),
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
fn test_html_writes_each_item_as_a_list_item() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    for item in ITEMS {
        assert!(html.contains(&format!("<li>{item}</li>")), "<li>{item}</li>:\n{html}");
    }
    assert!(!html.contains('●'), "the marker is the list's, not text:\n{html}");
}

#[test]
fn test_markdown_writes_each_item_with_one_space_after_its_marker() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for item in ITEMS {
        assert!(md.lines().any(|l| l == format!("- {item}")), "`- {item}`:\n{md}");
    }
}
