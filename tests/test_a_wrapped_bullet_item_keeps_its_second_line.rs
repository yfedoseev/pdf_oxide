//! A bullet item that wraps keeps its continuation line inside the item on
//! every surface, however the producer drew the bullet (its own run, beside
//! the text).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn page() -> Vec<u8> {
    let items = [
        (
            "Fast conversion rate with low supply current over the whole",
            "operating range of the device",
        ),
        (
            "Wide input voltage range suited to battery operated systems",
            "and to regulated supply rails",
        ),
        ("Small package with an exposed pad for the heat of the part", "on the board"),
    ];
    let mut c = String::from("BT /F1 10 Tf 72 740 Td (Features) Tj ET\n");
    let mut y = 720.0_f32;
    for (first, rest) in items {
        c.push_str(&format!("BT /F1 10 Tf 74 {y} Td (\\225) Tj ET\n"));
        c.push_str(&format!("BT /F1 10 Tf 86 {y} Td ({first}) Tj ET\n"));
        y -= 12.0;
        c.push_str(&format!("BT /F1 10 Tf 86 {y} Td ({rest}) Tj ET\n"));
        y -= 16.0;
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

#[test]
fn test_a_wrapped_bullet_item_keeps_its_second_line_in_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains("over the whole operating range")
            || html.contains("over the whole\noperating range"),
        "the continuation stays in its item: {html}"
    );
    assert_eq!(html.matches("<li").count(), 3, "three items: {html}");
}

#[test]
fn test_a_wrapped_bullet_item_keeps_its_second_line_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(md.contains("over the whole operating range"), "continuation in the item: {md}");
    assert_eq!(md.lines().filter(|l| l.starts_with("- ")).count(), 3, "three items: {md}");
    assert!(!md.contains("- -"), "one marker per item: {md}");
}
