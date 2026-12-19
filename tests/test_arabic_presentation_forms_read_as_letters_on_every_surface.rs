//! Arabic set in presentation forms reads as its letters on every surface.
//!
//! A producer whose ToUnicode maps glyphs to Arabic presentation forms
//! (U+FB50–U+FDFF, U+FE70–U+FEFF: a letter's initial, medial or final
//! shape) spells each word with shape code points. The text surface folds
//! them to the letters they stand for (their compatibility decomposition),
//! and Markdown and HTML did not, so a word read differently on each.
//! The page draws one word, `سلام`, in its four contextual shapes.
//! Expected: text, Markdown and HTML each hold `سلام`, and no shape code point.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Bytes `A`..`D` map to the initial seen, medial lam, final alef and the
/// isolated meem.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
4 beginbfchar\n<41> <FEB3>\n<42> <FEE0>\n<43> <FE8E>\n<44> <FEE1>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn page() -> Vec<u8> {
    // Drawn in visual order, right to left: meem, alef, lam, seen.
    let content = "BT /F1 14 Tf 300 700 Td (DCBA) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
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
fn test_presentation_forms_read_as_letters_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let word = "\u{0633}\u{0644}\u{0627}\u{0645}";
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let shapes = out
            .chars()
            .any(|c| matches!(c as u32, 0xFB50..=0xFDFF | 0xFE70..=0xFEFF));
        assert!(!shapes, "{surface} keeps shape code points: {out:?}");
        assert!(out.contains(word), "{surface}: {out:?}");
    }
}
