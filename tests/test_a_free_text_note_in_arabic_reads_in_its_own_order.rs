//! A free-text note's right-to-left contents are written as they are
//! stored, on every surface.
//!
//! A FreeText annotation's /Contents is a text string (ISO 32000-1 §12.5.6.6,
//! §7.9.2.2): characters in logical order, not glyphs on a page. Markdown and
//! HTML put a right-to-left note through the reversal meant for glyphs drawn
//! in visual order, and an Arabic note came out character-reversed while the
//! text surface read it right. The page has no content of its own and one
//! FreeText annotation, without an appearance stream, holding two Arabic
//! words.
//! Expected: text, Markdown and HTML hold the two words in stored order.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const NOTE: &str = "\u{0633}\u{0644}\u{0627}\u{0645} \u{0639}\u{0644}\u{064A}\u{0643}\u{0645}";

fn page() -> Vec<u8> {
    let hex: String = std::iter::once(0xFEFFu16)
        .chain(NOTE.encode_utf16())
        .map(|u| format!("{u:04X}"))
        .collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Annots [5 0 R] >>"
            .to_string(),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        format!(
            "<< /Type /Annot /Subtype /FreeText /Rect [72 600 400 640] /Contents <{hex}> \
             /DA (/Helv 12 Tf 0 g) >>"
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_arabic_free_text_note_keeps_its_stored_order() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(out.contains(NOTE), "{surface}: {out:?}");
    }
}
