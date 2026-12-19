//! A contents page's numbered entries at the body's size, one of them naming
//! a symbol with a subscript (`K` with a lowered `5`) before its page number:
//! HTML made the words before the symbol a heading and cut the entry at the
//! symbol, where Markdown keeps the whole entry one line of body text.
//! Invented text, the geometry of a real contents page.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Entries in 10.91 pt Times-Roman at x 183.8, 13.55 pt apart, each with its
/// page number after it; the last names `K` (Times-Italic) with `5` in 7.97 pt
/// set 1.64 pt lower, then `and`, `K` and `3;3` the same way, then `546`.
fn page() -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut c = String::new();
    let entries = [
        (180.75, "13.1 Drawing Rivers on the Map", 349.03, "533"),
        (167.20, "13.2 Definitions of Flat Maps", 347.68, "533"),
        (153.65, "13.3 The Harbour Formula", 292.99, "544"),
        (140.10, "13.4 Counting the Bridges of a Flat Map", 440.69, "545"),
    ];
    for (y, text, px, num) in entries {
        c.push_str(&run("F1", 10.91, 183.82, y, text));
        c.push_str(&run("F1", 10.91, px, y, num));
    }
    c.push_str(&run("F1", 10.91, 183.82, 126.55, "13.5 Returning to"));
    c.push_str(&run("F2", 10.91, 268.67, 126.55, "K"));
    c.push_str(&run("F1", 7.97, 277.42, 124.91, "5"));
    c.push_str(&run("F1", 10.91, 285.31, 126.55, "and"));
    c.push_str(&run("F2", 10.91, 303.79, 126.55, "K"));
    c.push_str(&run("F1", 7.97, 312.54, 124.91, "3;3"));
    c.push_str(&run("F1", 10.91, 336.40, 126.55, "546"));
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_a_numbered_contents_line_with_a_subscript_is_no_html_heading() {
    let html = PdfDocument::from_bytes(page())
        .expect("open")
        .to_html(0, &ConversionOptions::default())
        .expect("html");
    assert!(
        !["<h1>", "<h2>", "<h3>", "<h4>", "<h5>", "<h6>"]
            .iter()
            .any(|h| html.contains(h)),
        "no heading: {html}"
    );
    let line = html
        .lines()
        .find(|l| l.contains("Returning"))
        .unwrap_or_default();
    assert!(line.contains("and"), "the entry is not cut at the symbol: {html}");
}

/// Markdown already reads the entry as one line of body text; this guards it.
#[test]
fn test_a_numbered_contents_line_with_a_subscript_is_no_markdown_heading() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('#')), "no heading: {md}");
    let line = md
        .lines()
        .find(|l| l.contains("Returning"))
        .unwrap_or_default();
    assert!(line.contains("and"), "the entry is not cut at the symbol: {md}");
}
