//! A body paragraph whose first line opens with a decimal number is body text,
//! not a heading: the sentence runs on into the next line at the same size.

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
    let t = [
        "The first paragraph of the report sets out",
        "the scope of the study in plain words and",
        "closes with a note on the method that was used.",
        "2.5 Million parcels moved through northern",
        "depots during the quarter and the delays",
        "were short for nearly every one of them.",
        "The last paragraph gives the figures for the",
        "southern depots and compares them with the",
        "figures of the year before in the same terms.",
    ];
    let mut v = Vec::new();
    for (i, l) in t.iter().enumerate() {
        let gap = (i / 3) as f32 * 14.0;
        v.push((72.0, 720.0 - 12.0 * i as f32 - gap, 10.0, false, *l));
    }
    v
}

#[test]
fn test_a_decimal_opening_a_body_paragraph_is_not_a_markdown_heading() {
    let out = md(&page());
    assert!(!out.contains("# 2.5"), "body text, not a heading: {out}");
    assert!(
        out.contains("2.5 Million parcels moved through northern depots"),
        "one paragraph: {out}"
    );
}

#[test]
fn test_a_decimal_opening_a_body_paragraph_is_not_an_html_heading() {
    let out = html(&page());
    assert!(!out.contains("<h") || !out.contains("2.5 Million"), "no heading: {out}");
}

/// A numbered title standing alone, with a gap above and below it, is still
/// a heading when the page sets it in the body's size.
#[test]
fn test_a_numbered_title_standing_alone_is_still_a_heading() {
    let lines = [
        (72.0, 720.0, 10.0, false, "The first paragraph of the report sets out"),
        (72.0, 708.0, 10.0, false, "the scope of the study in plain words."),
        (72.0, 672.0, 10.0, false, "2.1 Study design"),
        (72.0, 636.0, 10.0, false, "The second paragraph describes how the"),
        (72.0, 624.0, 10.0, false, "pupils were chosen for the study."),
    ];
    let out = md(&lines);
    assert!(
        out.lines()
            .any(|l| l.starts_with('#') && l.contains("2.1 Study design")),
        "heading kept: {out}"
    );
}
