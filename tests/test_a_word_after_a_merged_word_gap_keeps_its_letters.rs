//! A word after a gap the span merger closed keeps its letters in order.
//!
//! Two runs on one baseline a word gap apart — the end of one table cell's
//! line and the start of the next cell's — are merged into one span with a
//! space between them that the page does not draw. Matching the span's
//! glyphs to the drawn ones, that space searched ahead for a drawn space,
//! found the one after the next word and skipped the word: every later
//! glyph was placed a word late, and the word clusterer, reading the glyphs
//! by those places, wrote `sets distributed` as a scramble of its letters.
//! The page: `alpha bravo, or delta or gamma omega.` and, 3.4 pt after its
//! end, `sets distributed during`, both 6 pt Helvetica.
//! Expected: the second run's words, whole and in order, in text and words.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // The first run is 105.05 pt wide at 6 pt; the second starts 3.4 pt
    // after it.
    let c = "BT /F1 6 Tf 231.12 486 Td (alpha bravo, or delta or gamma omega.) Tj ET\n\
             BT /F1 6 Tf 339.57 486 Td (sets distributed during ) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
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
fn test_a_word_after_a_merged_word_gap_keeps_its_letters() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("sets distributed during"), "{text}");
    let words: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .into_iter()
        .map(|w| w.text)
        .collect();
    for w in ["omega.", "sets", "distributed", "during"] {
        assert!(words.iter().any(|x| x == w), "`{w}` not a word: {words:?}");
    }
}
