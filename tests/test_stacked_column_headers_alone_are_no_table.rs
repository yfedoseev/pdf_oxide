//! Two column headers of a borderless statement, each wrapped over three
//! short lines (`Harbor / Upkeep / (0718)` and `Ferry-to- / Dock / (0632)`),
//! with only a few scattered figures elsewhere on the page, are no table of
//! their own: the header's wrapped lines are not made rows, and a word broken
//! at its hyphen is not split across cells. Invented text.

use pdf_oxide::PdfDocument;

/// Two 8 pt Helvetica headers centred near x 348 and x 418, their lines at
/// y 656.7, 646.7 and 626.7; three figures far below.
fn page() -> Vec<u8> {
    let run = |font: &str, x: f32, y: f32, text: &str| {
        format!("BT /{font} 8 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content.push_str(&run("F1", 334.80, 656.69, "Harbor "));
    content.push_str(&run("F1", 398.91, 656.69, "Ferry-to-"));
    content.push_str(&run("F1", 331.02, 646.69, "Upkeep"));
    content.push_str(&run("F1", 409.35, 646.69, "Dock"));
    content.push_str(&run("F1", 336.57, 626.69, "(0718)"));
    content.push_str(&run("F1", 407.13, 626.69, "(0632)"));
    content.push_str(&run("F1", 496.82, 370.71, "2,071"));
    content.push_str(&run("F2", 417.38, 332.22, "177,134"));
    content.push_str(&run("F2", 291.83, 256.22, "---"));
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

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(page()).expect("open")
}

#[test]
#[ignore = "open: wrapped column headers alone are made a Markdown table"]
fn test_stacked_column_headers_alone_are_no_table_in_markdown() {
    let md = doc()
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(!md.contains("|---"), "no table from the headers alone: {md:?}");
    assert!(!md.contains("| Dock |"), "the hyphened word is not split: {md:?}");
}

#[test]
#[ignore = "open: wrapped column headers alone are made an HTML table"]
fn test_stacked_column_headers_alone_are_no_table_in_html() {
    let html = doc()
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("html");
    assert!(!html.contains("<table"), "no table from the headers alone: {html:?}");
}

/// Plain text reads every header line; this guards it.
#[test]
fn test_stacked_column_headers_read_in_text() {
    let t = doc().extract_text(0).expect("text");
    for w in ["Harbor", "Ferry-to-", "Upkeep", "Dock", "(0718)", "(0632)"] {
        assert!(t.contains(w), "{w} reads: {t:?}");
    }
}
