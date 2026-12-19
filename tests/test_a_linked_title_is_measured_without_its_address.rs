//! A short title set large and covered by a link with a long web address is
//! a heading: its length is the text a reader sees, not the link's address
//! that Markdown writes after it. Invented text.

use pdf_oxide::PdfDocument;

/// The address the link points to: 113 characters, longer than any heading.
const URL: &str = "http://www.example.org/learning/course_search.aspx?tab=0&key=310108&res=1&sf=0&course_no=310108&lang=en&view=full";

/// `Coastal Trails 201` in 14 pt Helvetica under a link annotation with
/// [`URL`], and 15 pt below it a long line of 9 pt body text.
fn page() -> Vec<u8> {
    let content = "BT /F1 14 Tf 1 0 0 1 72 646.25 Tm (Coastal Trails 201) Tj ET\n\
                   BT /F1 9 Tf 1 0 0 1 72 631.25 Tm (In these years of steady change on the coast, \
                   the people who look after the trails face new tasks every season. With the) Tj ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [72 643 176 660] /Border [0 0 0] \
             /A << /S /URI /URI ({URL}) >> >>"
        )
        .into_bytes(),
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
fn test_a_linked_title_is_a_heading_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Coastal Trails 201")),
        "the linked title is a heading: {md:?}"
    );
}

/// HTML already reads the title as a heading; this guards it.
#[test]
fn test_a_linked_title_is_a_heading_in_html() {
    let html = PdfDocument::from_bytes(page())
        .expect("open")
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("html");
    assert!(
        ["<h1>", "<h2>", "<h3>"].iter().any(|h| html.contains(h)),
        "the linked title is a heading: {html:?}"
    );
}
