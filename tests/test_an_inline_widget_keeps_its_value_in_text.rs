//! A widget written inline in `/Annots` keeps its value in extracted text.
//!
//! Table 30 asks `/Annots` for indirect references, but producers do write
//! annotation dictionaries inline and viewers draw them. The text and
//! markdown paths took only references, so an inline widget's value was
//! missing from the page's text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [] /DA (/Helv 12 Tf 0 g) \
         /DR << /Font << /Helv 5 0 R >> >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> \
         /Annots [<< /Type /Annot /Subtype /Widget /FT /Tx /T (city) /F 4 \
         /Rect [200 690 400 710] /DA (/Helv 12 Tf 0 g) /V (Springfield) >>] >>"
            .to_string(),
        {
            let content = "BT /F1 12 Tf 72 700 Td (City:) Tj ET";
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
        },
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_inline_widget_value_is_in_text_and_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Springfield"), "text lost the inline widget's value: {text:?}");
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Springfield"), "markdown lost the inline widget's value: {md:?}");
}
