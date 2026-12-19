//! A section title set a point over the body, in bold and led by its number
//! (`1. Introduction`), is a heading in HTML as it was a heading before: the
//! number is no list marker when the line is a title.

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

fn article() -> Vec<u8> {
    let body = "The forcing that raises tides peaks when the Moon crosses the local meridian and the water of a basin answers late.";
    let mut c = String::new();
    c.push_str("BT /F2 17 Tf 54 723 Td (Why Tides Run Late) Tj ET\n");
    c.push_str("BT /F1 10 Tf 54 704 Td (A. Author, B. Author - Institute of Studies) Tj ET\n");
    c.push_str("BT /F2 12 Tf 54 680 Td (Abstract) Tj ET\n");
    for k in 0..4 {
        c.push_str(&format!("BT /F1 11 Tf 54 {} Td ({body}) Tj ET\n", 668 - 11 * k));
    }
    c.push_str("BT /F2 12 Tf 54 604 Td (1. Introduction) Tj ET\n");
    for k in 0..5 {
        c.push_str(&format!("BT /F1 11 Tf 54 {} Td ({body}) Tj ET\n", 592 - 11 * k));
    }
    c.push_str("BT /F2 12 Tf 54 520 Td (2. Resonance) Tj ET\n");
    for k in 0..5 {
        c.push_str(&format!("BT /F1 11 Tf 54 {} Td ({body}) Tj ET\n", 508 - 11 * k));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
    ])
}

#[test]
fn test_a_bold_numbered_section_title_is_an_html_heading_not_a_list() {
    let doc = PdfDocument::from_bytes(article()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(!html.contains("<ol"), "no list is drawn on this page: {html}");
    assert!(
        html.contains("1. Introduction</h") && html.contains("2. Resonance</h"),
        "the numbered titles are headings: {html}"
    );
}
