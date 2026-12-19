//! Two numbered items of a specification, each a bold label (`2.1 Kind`)
//! followed on its line by a regular value, are two lines of body text at
//! the body's size: they are not merged into one heading. Invented text.

use pdf_oxide::PdfDocument;

/// `2.1 Kind` in 10.45 pt Times-Bold at x 53 with `Sealed Nickel Spare Cell
/// Pack` in Times-Roman at x 101.4 on its baseline (678.65); 17 pt below,
/// `2.2 Make` with `SNC-401525` the same way.
fn page() -> Vec<u8> {
    let run = |font: &str, x: f32, y: f32, text: &str| {
        format!("BT /{font} 10.45 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content.push_str(&run("F2", 53.04, 678.65, "2.1 Kind"));
    content.push_str(&run("F1", 101.40, 678.65, "Sealed Nickel Spare Cell Pack"));
    content.push_str(&run("F2", 53.04, 661.61, "2.2 Make"));
    content.push_str(&run("F1", 101.40, 661.61, "SNC-401525"));
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_numbered_items_with_bold_labels_are_no_heading_in_html() {
    let html = PdfDocument::from_bytes(page())
        .expect("open")
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("html");
    assert!(
        !["<h1>", "<h2>", "<h3>", "<h4>"]
            .iter()
            .any(|h| html.contains(h)),
        "no heading: {html:?}"
    );
    assert!(!html.contains("Pack 2.2"), "the items stay apart: {html:?}");
}

/// Markdown already keeps the items apart as body lines; this guards it.
#[test]
fn test_numbered_items_with_bold_labels_are_no_heading_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('#')), "no heading: {md:?}");
    assert!(!md.contains("Pack 2.2") && !md.contains("Pack **2.2"), "{md:?}");
}
