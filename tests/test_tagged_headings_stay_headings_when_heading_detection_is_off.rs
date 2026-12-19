//! `detect_headings: false` switches off the font-size heuristic only. A
//! heading the structure tree itself tags (ISO 32000-1 §14.8.4.3, Table 335)
//! is the document's own structure and is written as a heading on every
//! surface.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A one-page tagged document: each `(tag, text, x, y, size)` is one
/// structure element with one marked-content sequence.
fn tagged(items: &[(&str, &str, f32, f32, f32)]) -> Vec<u8> {
    let mut content = String::new();
    for (i, (tag, text, x, y, size)) in items.iter().enumerate() {
        content.push_str(&format!(
            "/{tag} <</MCID {i}>> BDC BT /F1 {size} Tf {x} {y} Td ({text}) Tj ET EMC\n"
        ));
    }
    let first = 7usize;
    let kids: Vec<String> = (0..items.len())
        .map(|i| format!("{} 0 R", first + i))
        .collect();
    let mut objs: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>".into(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        format!("<< /Type /StructTreeRoot /K [{}] /ParentTree << /Nums [0 [{}]] >> >>", kids.join(" "), kids.join(" ")),
    ];
    for (i, (tag, ..)) in items.iter().enumerate() {
        objs.push(format!("<< /Type /StructElem /S /{tag} /P 6 0 R /Pg 3 0 R /K {i} >>"));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn page() -> Vec<u8> {
    tagged(&[
        ("H1", "Quarterly Report", 72.0, 720.0, 12.0),
        (
            "P",
            "The body of the report follows the title in the same size.",
            72.0,
            700.0,
            12.0,
        ),
    ])
}

fn off() -> ConversionOptions {
    ConversionOptions {
        detect_headings: false,
        ..Default::default()
    }
}

#[test]
fn test_markdown_keeps_a_tagged_heading_when_detection_is_off() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &off()).expect("md");
    assert!(md.lines().any(|l| l.starts_with("# Quarterly Report")), "{md}");
}

#[test]
fn test_html_keeps_a_tagged_heading_when_detection_is_off() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &off()).expect("html");
    assert!(html.contains("<h1>Quarterly Report</h1>") || html.contains("<h1"), "{html}");
}

#[test]
fn test_an_untagged_larger_line_is_not_a_heading_when_detection_is_off() {
    let doc = PdfDocument::from_bytes(tagged(&[
        ("P", "Quarterly Report", 72.0, 720.0, 24.0),
        (
            "P",
            "The body of the report follows the title in a smaller size.",
            72.0,
            690.0,
            12.0,
        ),
    ]))
    .expect("open");
    let md = doc.to_markdown(0, &off()).expect("md");
    let html = doc.to_html(0, &off()).expect("html");
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md}");
    assert!(!html.contains("<h"), "{html}");
}

/// A heading the structure tree tags stays a heading when body-size text of the
/// same size stands on its baseline: the tag is the document's own.
#[test]
fn test_a_tagged_heading_with_body_text_on_its_baseline_stays_a_heading() {
    let pdf = tagged(&[
        ("H1", "Quarterly Report", 72.0, 720.0, 12.0),
        ("P", "followed on the same line by body text of the page", 200.0, 720.0, 12.0),
        (
            "P",
            "The body of the report continues here in the same size.",
            72.0,
            700.0,
            12.0,
        ),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        md.lines().any(|l| l.starts_with("# ")),
        "markdown keeps the tagged heading: {md}"
    );
    assert!(html.contains("<h1"), "html keeps it: {html}");
}
