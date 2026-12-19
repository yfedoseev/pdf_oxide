//! A bold title wrapped over two lines of one size and weight, a line pitch apart,
//! is one heading on every surface, whatever the case of its second line.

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

/// `lines`: (x, y, font size, bold, text).
fn pdf(lines: &[(f32, f32, f32, bool, &str)]) -> Vec<u8> {
    let mut c = String::new();
    for (x, y, size, bold, text) in lines {
        let f = if *bold { "F2" } else { "F1" };
        c.push_str(&format!("BT /{f} {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn md(lines: &[(f32, f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

fn html(lines: &[(f32, f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_html(0, &ConversionOptions::default()).expect("html")
}

fn page() -> Vec<(f32, f32, f32, bool, &'static str)> {
    vec![
        (72.0, 720.0, 20.0, true, "Quiet Harbour Lights"),
        (72.0, 696.0, 20.0, true, "Across Northern Waters"),
        (72.0, 650.0, 10.0, false, "The harbour of the north lies quiet under the long"),
        (72.0, 638.0, 10.0, false, "light of the summer, and the boats come in slowly"),
        (72.0, 626.0, 10.0, false, "with the catch of the day, one after the other, as"),
        (72.0, 614.0, 10.0, false, "they have done for as long as the town has stood."),
    ]
}

#[test]
fn test_markdown_joins_a_wrapped_title_into_one_heading() {
    let out = md(&page());
    let heads = out.lines().filter(|l| l.starts_with('#')).count();
    assert_eq!(heads, 1, "one heading: {out}");
    assert!(out.contains("Quiet Harbour Lights Across Northern Waters"), "joined: {out}");
}

#[test]
fn test_html_joins_a_wrapped_title_into_one_heading() {
    let out = html(&page());
    assert_eq!(out.matches("<h1").count(), 1, "one heading: {out}");
}
