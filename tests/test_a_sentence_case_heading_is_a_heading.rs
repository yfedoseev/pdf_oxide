//! A heading set in sentence case is a heading.
//!
//! French, Spanish, Italian and many other languages set headings in
//! sentence case: only the first word and proper nouns capitalised. A rule
//! that demoted a long heading unless two in five of its words were
//! capitalised — English title case — turned such headings into body text.
//! The page has a large thirteen-word French heading over two body lines.
//! Expected: Markdown and HTML make it a heading. Headings are decided by
//! their typography and position, not by the case pattern of one language.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let heading = "Les effets de la nouvelle loi sur les petites entreprises de la ville";
    let body =
        "Ce texte est le corps de la page, compos\\351 dans une taille ordinaire sous le titre.";
    let content = format!(
        "BT /F1 20 Tf 72 720 Td ({heading}) Tj ET\n\
         BT /F1 10 Tf 72 690 Td ({body}) Tj ET\n\
         BT /F1 10 Tf 72 676 Td ({body}) Tj ET\n"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 900 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_long_sentence_case_heading_is_a_heading_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("markdown");
    let html = doc.to_html(0, &opts).expect("html");
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Les effets de la nouvelle loi")),
        "markdown: {md}"
    );
    assert!(
        html.split("<h").skip(1).any(|h| {
            h.starts_with(|c: char| c.is_ascii_digit())
                && h.split("</h")
                    .next()
                    .is_some_and(|t| t.contains("Les effets de la nouvelle loi"))
        }),
        "html: {html}"
    );
}
