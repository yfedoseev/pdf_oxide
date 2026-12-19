//! A nested list takes its kind from its own first item: a bullet note under a
//! numbered item is a bullet list, a numbered sub-list under a bullet is numbered.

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

fn numbered_with_note() -> Vec<Line> {
    vec![
        (72.0, 720.0, 10.0, false, "1. Install the package"),
        (90.0, 696.0, 10.0, false, "\\225"),
        (102.0, 696.0, 10.0, false, "Needs a network connection"),
        (72.0, 672.0, 10.0, false, "2. Run the command"),
    ]
}

fn bullets_with_numbers() -> Vec<Line> {
    vec![
        (72.0, 720.0, 10.0, false, "\\225"),
        (84.0, 720.0, 10.0, false, "Prepare the site"),
        (90.0, 696.0, 10.0, false, "1. Clear the ground"),
        (90.0, 672.0, 10.0, false, "2. Mark the plots"),
        (72.0, 648.0, 10.0, false, "\\225"),
        (84.0, 648.0, 10.0, false, "Build the frame"),
    ]
}

#[test]
fn test_markdown_nests_a_bullet_note_under_a_numbered_item() {
    let out = md(&numbered_with_note());
    assert!(out.contains("1. Install the package\n   - Needs a network connection"), "{out}");
    assert!(out.contains("2. Run the command"), "{out}");
}

#[test]
fn test_html_nests_a_bullet_note_as_a_bullet_list() {
    let out = html(&numbered_with_note());
    assert!(out.contains("<ul>") && out.matches("<ol").count() == 1, "one ol, one ul: {out}");
}

#[test]
fn test_markdown_indents_a_numbered_sub_list_under_a_bullet() {
    let out = md(&bullets_with_numbers());
    assert!(
        out.contains("- Prepare the site\n  1. Clear the ground\n  2. Mark the plots"),
        "{out}"
    );
}

#[test]
fn test_html_keeps_the_numbers_of_a_numbered_sub_list_under_a_bullet() {
    let out = html(&bullets_with_numbers());
    assert!(out.matches("<ol").count() == 1 && out.matches("<ul").count() == 1, "{out}");
    assert!(!out.contains("<li>1. Clear"), "the ol draws the number: {out}");
}
