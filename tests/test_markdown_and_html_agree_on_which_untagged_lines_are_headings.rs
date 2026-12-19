//! A heading is a property of the page, not of the output format: markdown and
//! html both make a line a heading or both leave it body text.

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

type Line = (f32, f32, f32, bool, &'static str);

fn long_title() -> Vec<Line> {
    vec![
        (
            72.0,
            720.0,
            13.0,
            false,
            "A long title of fourteen words that is set larger than the body here",
        ),
        (
            72.0,
            696.0,
            10.0,
            false,
            "The body of the page is set in a smaller size and runs on for",
        ),
        (
            72.0,
            684.0,
            10.0,
            false,
            "several lines so that the page has a clear body size under the",
        ),
        (
            72.0,
            672.0,
            10.0,
            false,
            "title, and the body goes on in the same way down the page until",
        ),
        (
            72.0,
            660.0,
            10.0,
            false,
            "the last line of the paragraph is reached and it ends right here.",
        ),
    ]
}

fn numbered_at_body_size() -> Vec<Line> {
    vec![
        (
            72.0,
            720.0,
            10.0,
            false,
            "The first paragraph sets out the scope of the study in plain",
        ),
        (
            72.0,
            708.0,
            10.0,
            false,
            "words and closes with a note on the method that was used.",
        ),
        (72.0, 672.0, 10.0, false, "2.1 Method"),
        (
            72.0,
            636.0,
            10.0,
            false,
            "The second paragraph describes how the pupils were chosen",
        ),
        (
            72.0,
            624.0,
            10.0,
            false,
            "for the study and how the groups were formed in the end.",
        ),
    ]
}

fn is_heading_md(out: &str) -> bool {
    out.lines().any(|l| l.starts_with('#'))
}

fn is_heading_html(out: &str) -> bool {
    out.contains("<h1") || out.contains("<h2") || out.contains("<h3") || out.contains("<h4")
}

#[test]
fn test_both_surfaces_agree_on_a_long_title() {
    let (m, h) = (md(&long_title()), html(&long_title()));
    assert_eq!(is_heading_md(&m), is_heading_html(&h), "md: {m}\nhtml: {h}");
}

#[test]
fn test_both_surfaces_agree_on_a_numbered_line_at_body_size() {
    let (m, h) = (md(&numbered_at_body_size()), html(&numbered_at_body_size()));
    assert_eq!(is_heading_md(&m), is_heading_html(&h), "md: {m}\nhtml: {h}");
}
