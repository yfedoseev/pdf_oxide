//! A ruled table of three rows, a run laid over one of its rows across a
//! column rule, and a footer at the foot of the page. The run is in the
//! table's region but no cell shows it as drawn, so the markdown surface
//! recovers it after the table; it wrote the recovered runs onto the text
//! before them and the footer, still being gathered, straight after the
//! last of them: `Part 11Sheet 7`. Recovered runs are a paragraph of their
//! own, as the HTML surface writes them, and the footer is another.
//!
//! The text is invented.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    let xs = [72.0, 200.0, 330.0, 460.0];
    for y in [700.0, 680.0, 660.0, 640.0] {
        c.push_str(&format!("72 {y} m 460 {y} l S\n"));
    }
    for x in xs {
        c.push_str(&format!("{x} 640 m {x} 700 l S\n"));
    }
    let text = |c: &mut String, x: f32, y: f32, t: &str, size: f32| {
        c.push_str(&format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"));
    };
    text(&mut c, 72.0, 720.0, "A short note on the parts below.", 10.0);
    for (r, y) in [686.0, 666.0, 646.0].into_iter().enumerate() {
        for (k, x) in xs[..3].iter().enumerate() {
            text(&mut c, x + 4.0, y, &format!("Part {r}{k}"), 10.0);
        }
    }
    text(&mut c, 180.0, 666.0, "spanning text here", 10.0);
    text(&mut c, 72.0, 600.0, "The body goes on after the table.", 10.0);
    text(&mut c, 500.0, 40.0, "Sheet 7 (2025)", 8.0);
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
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

#[test]
fn test_runs_a_table_did_not_show_are_a_markdown_paragraph_of_their_own() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(
        md.lines().any(|l| l.trim() == "Sheet 7 (2025)"),
        "the footer is a line of its own, not glued onto the recovered runs:\n{md}"
    );
    assert!(
        md.contains("spanning text here"),
        "the run the table did not show is still read:\n{md}"
    );
}

/// Guard: the HTML surface writes the recovered runs as their own paragraph.
#[test]
fn test_runs_a_table_did_not_show_are_an_html_paragraph_of_their_own() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(!html.contains("11Sheet"), "{html}");
}
