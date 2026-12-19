//! On an untagged page, two Devanagari words placed one em apart by the
//! text position, with no space glyph between them, are two words: the gap
//! is a word gap, as it would be in any other script.
//!
//! The page shows `कमल` and then, after a `Td` that leaves about 1 em of
//! empty space, `परन`, in a simple font whose ToUnicode maps single bytes to
//! Devanagari consonants. The document has no structure tree, so nothing
//! promises that word breaks are carried by space glyphs. Expected: the
//! text, the Markdown and the words read the two words apart.
//!
//! ISO 32000-1:2008 §9.4.4 places each run by the text matrix; the explicit
//! space rule of §14.8.2.5 is a Tagged PDF requirement (§14.8.1) and does
//! not apply to an untagged document.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
7 beginbfchar\n<41> <0915>\n<42> <092E>\n<43> <0932>\n<44> <092A>\n<45> <0930>\n\
<4E> <0928>\n<20> <0020>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
fn test_devanagari_words_one_em_apart_without_a_space_glyph_are_two_words() {
    // `ABC` is 24.67 pt wide at 12 pt (Helvetica A, B, C); the second word
    // starts 37 pt after the first, leaving 12.3 pt (about 1 em) of gap.
    let bytes = pdf("BT /F1 12 Tf 72 700 Td (ABC) Tj 37 0 Td (DEN) Tj ET");
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    let opts = ConversionOptions::default();
    let first = "\u{0915}\u{092E}\u{0932}";
    let second = "\u{092A}\u{0930}\u{0928}";
    let glued = format!("{first}{second}");
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
    ] {
        assert!(out.contains(first), "{surface}: first word lost: {out:?}");
        assert!(out.contains(second), "{surface}: second word lost: {out:?}");
        assert!(!out.contains(&glued), "{surface}: words glued: {out:?}");
    }
    let words = doc.extract_words(0).expect("words");
    for w in &words {
        assert!(
            !(w.text.contains('\u{0932}') && w.text.contains('\u{092A}')),
            "words: one word spans both: {:?}",
            w.text
        );
    }
}
