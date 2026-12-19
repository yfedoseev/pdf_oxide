//! A producer that draws a bullet twice a few points apart (a faux-bold
//! bullet) has one list marker, not a marker and a literal bullet.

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
    let mut c = String::new();
    c.push_str("BT /F1 9 Tf 74 740 Td (On the site you can do the following things:) Tj ET\n");
    for (k, item) in [
        "Find detailed information about the aid programs and the schools",
        "Learn about the whole process and the criteria of selection",
        "Open the other sites and the online publications of the office",
    ]
    .iter()
    .enumerate()
    {
        let y = 720 - 22 * k;
        c.push_str(&format!("BT /F1 9 Tf 74.2 {y} Td (\\225) Tj ET\n"));
        c.push_str(&format!("BT /F1 9 Tf 77.5 {y} Td (\\225) Tj ET\n"));
        c.push_str(&format!("BT /F1 9 Tf 85 {y} Td ({item}) Tj ET\n"));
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
fn test_a_doubled_bullet_is_one_marker() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(md.lines().any(|l| l.starts_with("- Find detailed")), "one marker: {md}");
    assert!(!md.contains("- •") && !md.contains("• Find"), "no literal bullet: {md}");
}
