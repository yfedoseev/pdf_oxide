//! A header block of two columns of label and value is a table of its rows; a
//! heading set under it, larger or bold and set apart, is no row of that table.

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
        (72.0, 740.0, 10.0, true, "REPORT NO:"),
        (150.0, 740.0, 10.0, false, "24-0178"),
        (330.0, 740.0, 10.0, true, "DATE:"),
        (380.0, 740.0, 10.0, false, "2024-05-17"),
        (72.0, 726.0, 10.0, true, "FCC ID:"),
        (150.0, 726.0, 10.0, false, "ABC123XYZ"),
        (330.0, 726.0, 10.0, true, "IC:"),
        (380.0, 726.0, 10.0, false, "1234A-ABC123"),
        (72.0, 704.0, 12.0, true, "SETUP DIAGRAM"),
        (
            72.0,
            680.0,
            10.0,
            false,
            "The equipment under test was set up as shown in the diagram below and",
        ),
        (
            72.0,
            668.0,
            10.0,
            false,
            "connected to the measuring instruments with the cables supplied with it,",
        ),
        (
            72.0,
            656.0,
            10.0,
            false,
            "and the tests were made in the order given in the plan for this report.",
        ),
    ]
}

#[test]
fn test_a_heading_under_a_header_block_is_not_a_row_of_its_table() {
    let out = md(&page());
    let rows: Vec<&str> = out.lines().filter(|l| l.starts_with('|')).collect();
    assert!(
        !rows.iter().any(|r| r.contains("SETUP DIAGRAM")),
        "the heading is outside the table: {out}"
    );
    assert!(
        out.lines()
            .any(|l| l.starts_with('#') && l.contains("SETUP DIAGRAM")),
        "the heading is a heading line: {out}"
    );
}

#[test]
fn test_the_header_block_itself_is_still_a_table() {
    let out = md(&page());
    assert!(out.contains("24-0178") && out.contains("2024-05-17"), "{out}");
    assert!(out.contains("ABC123XYZ") && out.contains("1234A-ABC123"), "{out}");
}

fn numbered_title_page() -> Vec<(f32, f32, f32, bool, &'static str)> {
    vec![
        (72.0, 704.0, 12.0, true, "1. SETUP DIAGRAM"),
        (
            72.0,
            680.0,
            10.0,
            false,
            "The equipment under test was set up as shown in the diagram below and",
        ),
        (
            72.0,
            668.0,
            10.0,
            false,
            "connected to the measuring instruments with the cables supplied with it,",
        ),
        (
            72.0,
            656.0,
            10.0,
            false,
            "and the tests were made in the order given in the plan for this report.",
        ),
    ]
}

/// A bold section title of the form `1. TITLE` a little over the body size is a
/// heading on both surfaces, not a list item and not a bold paragraph.
#[test]
fn test_markdown_and_html_agree_on_a_bold_numbered_title() {
    let (m, h) = (md(&numbered_title_page()), html(&numbered_title_page()));
    let md_head = m
        .lines()
        .any(|l| l.starts_with('#') && l.contains("SETUP DIAGRAM"));
    let html_head = h.contains("<h") && h.contains("SETUP DIAGRAM</h");
    assert_eq!(md_head, html_head, "md: {m}\nhtml: {h}");
    assert!(md_head, "a heading: {m}");
}
