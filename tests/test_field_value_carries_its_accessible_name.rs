//! A form field's value carries the field's accessible name in HTML.
//!
//! ISO 32000-1 §12.7.3.1, Table 220: /TU is the field's alternate name, the
//! one a reader shall use wherever the field is identified, accessibility
//! included (§14.9.3); /T is the partial name. HTML wrote a field's value as
//! bare text, so a reader heard `Ada` and whatever caption sat near it. It
//! now writes the value as an `<output>` labelled with /TU, else /T. The
//! visible text, and so markdown, is unchanged: neither name is on the page.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// An unrelated caption `Office`, a text field `given_name` named `Given
/// name` holding `Ada`, a field `city` with no alternate name holding
/// `Paris`, and a password field holding `secret`.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 9 Tf 100 730 Td (Office) Tj ET";
    let field = |extra: &str, y: u32| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx {extra} /DA (/Helv 11 Tf 0 g) \
             /Rect [100 {y} 300 {}] /P 3 0 R >>",
            y + 16
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 7 0 R 8 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R 8 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        field("/T (given_name) /TU (Given name) /V (Ada)", 700),
        field("/T (city) /V (Paris)", 650),
        field("/T (pin) /Ff 8192 /V (secret)", 600),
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
fn test_html_labels_a_value_with_tu_else_t() {
    let html = doc().to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("<output aria-label=\"Given name\">Ada</output>"), "{html}");
    assert!(html.contains("<output aria-label=\"city\">Paris</output>"), "{html}");
    assert!(!html.contains("secret"), "a password is not echoed: {html}");
}

/// **The control.** Markdown shows the page's text: the value, no name.
#[test]
fn test_markdown_shows_the_value_without_a_name() {
    let md = doc().to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Ada") && md.contains("Paris"), "{md}");
    assert!(!md.contains("Given name") && !md.contains("secret"), "{md}");
}
