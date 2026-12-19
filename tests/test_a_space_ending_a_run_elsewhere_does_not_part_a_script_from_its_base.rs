//! A run elsewhere on the page that ends in a space glyph, drawn in the
//! content stream between a base and the script set at the base's end,
//! does not put a space between the base and its script on any surface.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A ruled table of three columns. Its third row's label `(kN/m` has its
/// `2` set at its end, and the content stream draws a value of the row above,
/// which ends in a space, between the label and its script.
fn page() -> Vec<u8> {
    // "Load Per Area (kN/m" is 78.688 wide at 8 pt in bold: it ends at 150.688.
    let mut content = String::new();
    for x in [70, 200, 320, 440] {
        content.push_str(&format!("{x} 374 m {x} 444 l S "));
    }
    for y in [374, 388, 402, 416, 430, 444] {
        content.push_str(&format!("70 {y} m 440 {y} l S "));
    }
    let cell = |font: &str, x: f32, y: f32, text: &str| {
        format!("BT /{font} 8 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET ")
    };
    content.push_str(&cell("F2", 72.0, 434.0, "Measure"));
    content.push_str(&cell("F2", 202.0, 434.0, "First group"));
    content.push_str(&cell("F2", 322.0, 434.0, "Second group"));
    content.push_str(&cell("F2", 72.0, 420.0, "Count"));
    content.push_str(&cell("F2", 322.0, 420.0, "212 "));
    content.push_str(&cell("F2", 72.0, 406.0, "Age"));
    content.push_str(&cell("F2", 322.0, 406.0, "36.1 \\(5.4; 17-62\\) "));
    content.push_str(&cell("F1", 72.0, 392.0, "Load Per Area \\(kN/m"));
    // A value of the row above, drawn between the label and its script.
    content.push_str(&cell("F2", 202.0, 406.0, "27.5 \\(6.3; 18-59\\) "));
    content.push_str("BT /F1 6 Tf 1 0 0 1 150.7 394.9 Tm (2) Tj ET ");
    content.push_str(&cell("F1", 154.0, 392.0, "\\)"));
    content.push_str(&cell("F2", 202.0, 392.0, "24.9 "));
    content.push_str(&cell("F2", 322.0, 392.0, "26.3 "));
    content.push_str(&cell("F2", 72.0, 378.0, "Rate"));
    content.push_str(&cell("F2", 202.0, 378.0, "71 "));
    content.push_str(&cell("F2", 322.0, 378.0, "68 "));
    content.push_str(&cell("F2", 202.0, 420.0, "198 "));
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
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
fn test_a_script_stays_with_its_base_in_markdown_and_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        // The script continues its base's word, whatever markup a surface
        // puts at the seam.
        let flat = read
            .replace("</strong><strong>", "")
            .replace("****", "")
            .replace("<sup>", "")
            .replace("</sup>", "");
        assert!(flat.contains("kN/m2"), "{surface}: {read:?}");
    }
}

#[test]
fn test_a_script_is_not_parted_from_its_base_in_plain_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(!text.contains("kN/m 2"), "{text:?}");
}

#[test]
#[ignore = "open: a cell's text sets a space between a raised script and the run after it"]
fn test_a_script_and_the_run_after_it_are_one_word_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
    ] {
        assert!(read.contains("(kN/m2)"), "{surface}: {read:?}");
    }
}
