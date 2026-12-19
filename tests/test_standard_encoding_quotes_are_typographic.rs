//! StandardEncoding's two quote codes in the ASCII range are typographic
//! quotes.
//!
//! ISO 32000-1 Annex D.2 gives StandardEncoding code 047 (0x27) the glyph
//! `quoteright` and code 140 (0x60) the glyph `quoteleft`: U+2019 and U+2018,
//! not the ASCII apostrophe and grave accent. The decoder mapped 0x27 to
//! U+2019 and passed 0x60 through as U+0060, so an opening quote came out as
//! a backtick.

use pdf_oxide::PdfDocument;

fn page_showing(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Times-Roman \
         /Encoding /StandardEncoding >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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
fn test_quoteleft_and_quoteright_decode_as_typographic_quotes() {
    let doc = PdfDocument::from_bytes(page_showing("`quoted'")).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("\u{2018}quoted\u{2019}"), "got {text:?}");
}
