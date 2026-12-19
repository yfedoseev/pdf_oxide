//! A right-to-left word drawn one glyph per text object reads in logical
//! order on every surface.
//!
//! A producer that places each glyph on its own draws a Hebrew word right to
//! left: `ש` at x 300, `ל` at 292, `ו` at 284. The extractor joins touching
//! runs in x order, which for right-to-left letters is the visual order, and
//! here joined two of the three (`ל` and `ש`; `ו` overlaps `ל` and stays
//! apart). The pair was then taken for a word in logical order, and text and
//! `extract_words` gave `לשו` while Markdown gave `שלו`.
//! Expected: text, words and Markdown give `שלו`.

use pdf_oxide::PdfDocument;

/// Bytes `A`, `B`, `C` map to shin, lamed and vav.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
3 beginbfchar\n<41> <05E9>\n<42> <05DC>\n<43> <05D5>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 300 700 Td (A) Tj ET\n\
                   BT /F1 12 Tf 292 700 Td (B) Tj ET\n\
                   BT /F1 12 Tf 284 700 Td (C) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_string(),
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
fn test_a_hebrew_word_drawn_glyph_by_glyph_reads_in_logical_order() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let word = "\u{05E9}\u{05DC}\u{05D5}";
    let text = doc.extract_text(0).expect("text");
    assert_eq!(text.trim(), word, "text");
    let words: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .into_iter()
        .map(|w| w.text)
        .collect();
    assert_eq!(words, [word], "words");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    assert_eq!(md.trim(), word, "markdown");
}

/// Two Arabic words, each drawn one glyph per run from its first letter at
/// the right, a word gap apart: the line reads both words in logical order,
/// first the right-hand one.
#[test]
fn test_arabic_words_drawn_glyph_by_glyph_read_in_logical_order() {
    // الوحيد and its letters' codes: bytes A..F.
    let letters = [0x0627u32, 0x0644, 0x0648, 0x062D, 0x064A, 0x062F];
    let entries: String = letters
        .iter()
        .enumerate()
        .map(|(k, u)| format!("<{:02X}> <{u:04X}>\n", b'A' + k as u8))
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange <00> <FF> endcodespacerange\n\
         {} beginbfchar\n{entries}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        letters.len()
    );
    // Each glyph set by its own advance (Helvetica's widths of the codes
    // A..F at 12 pt) and 1.5 pt of tracking, leftward from the word's start.
    let widths = [667.0f32, 667.0, 722.0, 722.0, 667.0, 611.0];
    let mut content = String::new();
    for start in [300.0f32, 225.0] {
        let mut right = start;
        for (k, w) in widths.iter().enumerate() {
            let x = right - w * 12.0 / 1000.0;
            content.push_str(&format!(
                "BT /F1 12 Tf {x:.2} 700 Td ({}) Tj ET\n",
                (b'A' + k as u8) as char
            ));
            right = x - 1.5;
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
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
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let word: String = letters
        .iter()
        .map(|&u| char::from_u32(u).unwrap())
        .collect();
    let text = doc.extract_text(0).unwrap();
    assert_eq!(
        text.split_whitespace().collect::<Vec<_>>(),
        [word.as_str(), word.as_str()],
        "{text:?}"
    );
}
