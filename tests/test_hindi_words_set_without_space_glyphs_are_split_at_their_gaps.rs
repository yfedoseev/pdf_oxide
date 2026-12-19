//! Hindi words a producer sets apart by position alone, with no space glyph
//! drawn, are read as separate words.
//!
//! Inside a word of an abugida a gap after a vowel sign is no word break:
//! the run's advances do not end where its ink does. But a producer that
//! draws no space glyph at all sets its words apart by position, and there
//! a gap clearly wider than the line's gaps inside words is the word space,
//! after a vowel sign as anywhere. The page sets three words, each as its
//! consonants then its vowel sign flush against them, 0.3 em apart, with no
//! U+0020 on the page.
//! Expected: three words.

use pdf_oxide::PdfDocument;

/// Bytes `A`..`F` map to क, म, ल, ा, ी, न.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
6 beginbfchar\n<41> <0915>\n<42> <092E>\n<43> <0932>\n<44> <093E>\n<45> <0940>\n<46> <0928>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn page() -> Vec<u8> {
    // Each word: its consonants, then its vowel sign at the consonants' end.
    // Helvetica widths at 12 pt stand in for the glyphs' advances.
    let words = [("AB", "D"), ("CA", "E"), ("FB", "D")];
    let width = |s: &str| -> f32 {
        s.chars()
            .map(|c| match c {
                'A' | 'B' | 'E' => 667.0,
                'C' => 722.0,
                'D' => 722.0,
                _ => 611.0,
            })
            .sum::<f32>()
            * 12.0
            / 1000.0
    };
    let mut content = String::new();
    let mut x = 72.0f32;
    for (consonants, sign) in words {
        content.push_str(&format!("BT /F1 12 Tf {x:.2} 700 Td ({consonants}) Tj ET\n"));
        x += width(consonants);
        content.push_str(&format!("BT /F1 12 Tf {x:.2} 700 Td ({sign}) Tj ET\n"));
        x += width(sign) + 0.3 * 12.0;
    }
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
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_hindi_words_without_space_glyphs_are_three_words() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert_eq!(
        text.split_whitespace().collect::<Vec<_>>(),
        [
            "\u{0915}\u{092E}\u{093E}",
            "\u{0932}\u{0915}\u{0940}",
            "\u{0928}\u{092E}\u{093E}"
        ],
        "{text:?}"
    );
}
