//! Two internal links in one run keep the text between them as it was.
//!
//! ISO 32000-1 Table 173: each link has its own region. A citation such as
//! `[5, 6]` sets each number under its own link to a destination in the
//! document, and a justified line may set the space between them narrower
//! than the converters' word-gap bar. Internal links began to anchor their
//! glyphs for HTML, and the cut at the second region dropped that space as
//! an empty edge, in HTML and in markdown: `[5,6].`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page showing `site [5, 6]. The` at 10 pt Helvetica from x = 100, with a
/// link to page 2 over `5` and another over `6`.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 10 Tf -1.5 Tw 100 700 Td (site [5, 6]. The) Tj ET";
    // Helvetica advances: `site ` 18.34 pt, `[` 2.78, digits 5.56, `,` 2.78;
    // `Tw -1.5` sets each space 1.28 pt (0.128 em), as a typesetter's
    // justified line may. The regions cover `5` and `6`, the second reaching
    // back over the centre of the space before it, as link margins do.
    let link = |x0: f32, x1: f32| {
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [{x0} 697 {x1} 710] /Border [0 0 0] \
             /A << /S /GoTo /D [4 0 R /Fit] >> >>"
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 5 0 R \
         /Resources << /Font << /F1 6 0 R >> >> /Annots [7 0 R 8 0 R] >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        link(120.12, 127.12),
        link(129.8, 137.0),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(pdf()).unwrap()
}

#[test]
fn test_markdown_keeps_the_space_between_two_internal_links() {
    let md = doc().to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("site [5, 6]. The"), "{md}");
}

#[test]
fn test_html_keeps_the_space_between_two_internal_links() {
    let html = doc().to_html(0, &ConversionOptions::default()).unwrap();
    let text: String = {
        // The text with the tags removed.
        let mut out = String::new();
        let mut in_tag = false;
        for c in html.chars() {
            match c {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => out.push(c),
                _ => {},
            }
        }
        out
    };
    assert!(text.contains("site [5, 6]. The"), "{html}");
    assert!(html.contains("href=\"#page-2\""), "the links are kept: {html}");
}
