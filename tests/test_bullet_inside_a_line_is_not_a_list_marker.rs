//! A bullet glyph set inside a line of text is not a list marker.
//!
//! A bullet marks a list item only where it begins a line. Mathematical
//! writing uses the same glyph as an operator or a superscript (a graded
//! series `W•`), drawn after other text on its line; taking it for a marker
//! wrote `- ` into the middle of a sentence, or started the next line as a
//! list item. Such a bullet is text, and is written as the glyph it is.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page: a sentence with a raised bullet after its first words, wrapping
/// onto a second line; then a real bulleted item.
fn page() -> Vec<u8> {
    let content = "BT /F1 10 Tf 72 700 Td (the graded series W) Tj ET\n\
                   BT /F1 7 Tf 170 704 Td (\\225) Tj ET\n\
                   BT /F1 10 Tf 176 700 Td (records the tangent cones of sections) Tj ET\n\
                   BT /F1 10 Tf 72 688 Td (and is contained in a family of linear series.) Tj ET\n\
                   BT /F1 10 Tf 72 660 Td (\\225) Tj ET\n\
                   BT /F1 10 Tf 84 660 Td (A first item of a real list) Tj ET";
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
fn test_markdown_writes_no_marker_for_a_bullet_inside_a_line() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.contains("W - records") && !md.contains("- records"), "{md}");
    assert!(
        md.lines()
            .any(|l| l.contains("the graded series W") && l.contains("• records the tangent")),
        "the bullet stays in its line as text:\n{md}"
    );
    for line in md.lines() {
        if line.contains("contained in a family") || line.contains("the graded series") {
            assert!(!line.trim_start().starts_with("- "), "not a list item:\n{md}");
        }
    }
    // The bullet that begins its line still marks its item.
    assert!(
        md.lines()
            .any(|l| l.trim() == "- A first item of a real list"),
        "{md}"
    );
}
