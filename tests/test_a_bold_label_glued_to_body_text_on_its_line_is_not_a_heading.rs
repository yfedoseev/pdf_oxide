//! A bold label run followed on the same line by body-size text is one line of
//! body text with a bold label, not a heading.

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
        (
            72.0,
            720.0,
            10.0,
            false,
            "The paper reports results for two groups of pupils in the",
        ),
        (
            72.0,
            708.0,
            10.0,
            false,
            "schools of the district over the three years of the study.",
        ),
        (72.0, 690.0, 10.5, true, "Papers And Answers"),
        (
            170.0,
            690.0,
            10.0,
            false,
            "above proficiency standards in reading and in mathematics",
        ),
        (
            72.0,
            678.0,
            10.0,
            false,
            "for each of the groups, with the gains largest in the later years.",
        ),
    ]
}

#[test]
fn test_a_bold_label_with_body_text_after_it_is_no_markdown_heading() {
    let out = md(&page());
    assert!(!out.lines().any(|l| l.starts_with('#')), "no heading: {out}");
    assert!(out.contains("Papers And Answers"), "{out}");
    assert!(!out.contains("Answersabove"), "label and body are set apart: {out}");
}

#[test]
fn test_a_bold_label_with_body_text_after_it_is_no_html_heading() {
    let out = html(&page());
    assert!(!out.contains("<h"), "no heading: {out}");
    assert!(!out.contains("Answersabove"), "label and body are set apart: {out}");
}

/// A title with a small note mark raised beside it stays a heading.
fn titled() -> Vec<(f32, f32, f32, bool, &'static str)> {
    vec![
        (72.0, 720.0, 20.0, true, "Quiet Harbour Lights"),
        (236.0, 728.0, 7.0, false, "1"),
        (
            72.0,
            690.0,
            10.0,
            false,
            "The harbour of the north lies quiet under the long light",
        ),
        (
            72.0,
            678.0,
            10.0,
            false,
            "of the summer, and the boats come in slowly with the catch.",
        ),
    ]
}

#[test]
fn test_a_title_with_a_raised_note_mark_stays_a_markdown_heading() {
    let out = md(&titled());
    assert!(
        out.lines()
            .any(|l| l.starts_with('#') && l.contains("Quiet Harbour Lights")),
        "{out}"
    );
}

#[test]
fn test_a_title_with_a_raised_note_mark_stays_an_html_heading() {
    let out = html(&titled());
    assert!(out.contains("<h1") && out.contains("Quiet Harbour Lights"), "{out}");
}
