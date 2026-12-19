//! An HTML ordered list keeps the number the page gives its first item.
//!
//! A line that begins `4. ` is written as an `<ol>` item, the marker removed
//! because the list element supplies it. An `<ol>` numbers from 1 unless its
//! `start` says otherwise, so a section heading `4. Embedded Toric
//! Resolution` — the fourth, not the first — was displayed as `1. Embedded
//! Toric Resolution`: the page's number replaced by one it does not show.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 11 Tf 72 720 Td (The previous section ends with this sentence.) Tj ET\n\
                   BT /F1 11 Tf 72 690 Td (4. Embedded Toric Resolution) Tj ET\n\
                   BT /F1 11 Tf 72 660 Td (The next section begins with this sentence.) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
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
fn test_an_ordered_list_keeps_the_number_its_first_item_is_given() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(html.contains("Embedded Toric Resolution"), "{html}");
    let numbered_four = html.contains("<ol start=\"4\">") || html.contains("4. Embedded Toric");
    assert!(numbered_four, "the item the page numbers 4 would display as 1: {html}");
}
