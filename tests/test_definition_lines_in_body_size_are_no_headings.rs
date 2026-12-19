//! Lines of a definition list, a bold term and its regular description on
//! one line at the body's size, are body text: a few smaller figures lower on
//! the page do not make them headings. Invented text.

use pdf_oxide::PdfDocument;

/// Two 12 pt lines, each a bold Helvetica term at x 71 followed on the same
/// baseline by its regular description, both runs padded with leading
/// spaces as some producers draw them; lower down, four 10 pt figures.
fn page() -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content.push_str(&run("F2", 12.0, 71.0, 654.3, "   ALK "));
    content.push_str(&run(
        "F1",
        12.0,
        136.1,
        654.3,
        "   Alkaline cell program, used for sealed ALK packs",
    ));
    content.push_str(&run("F2", 12.0, 71.0, 638.1, "   NiZn (NZ) "));
    content.push_str(&run(
        "F1",
        12.0,
        159.5,
        638.1,
        "   Nickel zinc program, used for the nickel zinc pack",
    ));
    content.push_str(&run("F1", 10.0, 490.7, 397.3, "1,25..1,30"));
    content.push_str(&run("F1", 10.0, 170.1, 347.9, "1.. 1,455"));
    content.push_str(&run("F1", 10.0, 259.2, 347.9, "1,560"));
    content.push_str(&run("F1", 10.0, 340.2, 347.9, "1,480"));
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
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
#[ignore = "open: definition lines at the body's size read as Markdown headings"]
fn test_definition_lines_in_body_size_are_no_headings_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('#')), "no heading: {md:?}");
    assert!(md.contains("Alkaline cell program"), "{md:?}");
    assert!(md.contains("Nickel zinc program"), "{md:?}");
}

/// HTML already reads the lines as body text; this guards it.
#[test]
fn test_definition_lines_in_body_size_are_no_headings_in_html() {
    let html = PdfDocument::from_bytes(page())
        .expect("open")
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("html");
    assert!(
        !["<h1>", "<h2>", "<h3>", "<h4>"]
            .iter()
            .any(|h| html.contains(h)),
        "no heading: {html:?}"
    );
}
