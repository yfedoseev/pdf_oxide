//! A title set well over the body size is a heading on layout evidence alone: a
//! leading section number, an abbreviation, or a closing preposition does not
//! make it body text.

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

fn page(title: &'static str) -> Vec<Line> {
    vec![
        (72.0, 720.0, 16.0, false, title),
        (
            72.0,
            690.0,
            10.0,
            false,
            "The body of the page is set in a smaller size and runs on for",
        ),
        (
            72.0,
            678.0,
            10.0,
            false,
            "several lines so that the page has a clear body size under",
        ),
        (
            72.0,
            666.0,
            10.0,
            false,
            "the title, which is the only line set larger than the rest of",
        ),
        (
            72.0,
            654.0,
            10.0,
            false,
            "the text, and the body goes on in the same way down the page",
        ),
        (
            72.0,
            642.0,
            10.0,
            false,
            "until the last line of the paragraph is reached and it ends.",
        ),
    ]
}

const TITLES: [&str; 5] = [
    "1 Introduction",
    "4.10 Summary",
    "3.2 UK Policy",
    "Who This Guide Is For",
    "U.S. Policy Overview",
];

#[test]
fn test_markdown_makes_a_large_title_a_heading() {
    let missing: Vec<&str> = TITLES
        .into_iter()
        .filter(|t| {
            !md(&page(t))
                .lines()
                .any(|l| l.starts_with('#') && l.contains(t))
        })
        .collect();
    assert!(missing.is_empty(), "not headings in markdown: {missing:?}");
}

#[test]
fn test_html_makes_a_large_title_a_heading() {
    let missing: Vec<&str> = TITLES
        .into_iter()
        .filter(|t| {
            let out = html(&page(t));
            !(out.contains("<h") && out.contains(&format!(">{t}</h")))
        })
        .collect();
    assert!(missing.is_empty(), "not headings in html: {missing:?}");
}

/// A value set large is data, not a title: what follows its number is a unit,
/// or it opens with a currency or percent sign.
#[test]
fn test_a_large_data_value_is_still_not_a_heading() {
    for v in ["4.2 days", "3.6 MHz", "$100", "23.5K", "+15% QoQ"] {
        let out = md(&page(v));
        assert!(!out.lines().any(|l| l.starts_with('#')), "{v} stays body text: {out}");
        let out = html(&page(v));
        assert!(!out.contains("<h"), "{v} stays body text in html: {out}");
    }
}
