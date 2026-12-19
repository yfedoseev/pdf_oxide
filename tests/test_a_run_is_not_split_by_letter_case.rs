//! Words are what the page draws, not what letter case or spelling suggests.
//!
//! Text post-processing split a run at a lowercase→uppercase seam
//! (`GreenLeaf` → `Green Leaf`) and joined words around `fi`/`fl`
//! (Romanian `a fi bine` → `afibine`), deciding word boundaries by spelling
//! where the geometry already decided them.

use pdf_oxide::PdfDocument;

/// One line, drawn as two show strings with a word space between:
/// `GreenLeaf` as one string, then `a fi bine` with its own spaces.
fn document() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (GreenLeaf) Tj ( a fi bine) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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

#[test]
fn test_text_processing_keeps_the_words_the_page_draws() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let text: String = doc
        .apply_intelligent_text_processing(spans)
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(text.contains("GreenLeaf"), "{text}");
    assert!(text.contains("a fi bine"), "{text}");
}

#[test]
fn test_extracted_text_keeps_the_words_the_page_draws() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(text.contains("GreenLeaf a fi bine"), "{text}");
}
