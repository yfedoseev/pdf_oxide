//! Small print set a little over the line of a larger label beside it is read
//! with that label. Where it stands on the page does not change: words, lines
//! and characters report one baseline for one glyph (ISO 32000-1 §9.4.4, the
//! text matrix places it).

use pdf_oxide::PdfDocument;

fn page(content: &str) -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in offsets {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("a well-formed page")
}

/// `(glyph, baseline)` of every inked character, by place on the line.
fn sorted(mut glyphs: Vec<(char, f32, f32)>) -> Vec<(char, f32)> {
    glyphs.retain(|g| !g.0.is_whitespace());
    glyphs.sort_by(|a, b| a.1.total_cmp(&b.1));
    glyphs.into_iter().map(|g| (g.0, g.2)).collect()
}

fn assert_one_baseline_for_one_glyph(doc: &PdfDocument) {
    let of = |c: &pdf_oxide::layout::TextChar| (c.char, c.bbox.x, c.origin_y);
    let chars = sorted(
        doc.extract_chars(0)
            .expect("chars")
            .iter()
            .map(of)
            .collect(),
    );
    let words = doc.extract_words(0).expect("words");
    let from_words = sorted(words.iter().flat_map(|w| &w.chars).map(of).collect());
    let lines = doc.extract_text_lines(0).expect("lines");
    let from_lines = lines.iter().flat_map(|l| &l.words).flat_map(|w| &w.chars);
    assert_eq!(from_words, chars, "words");
    assert_eq!(sorted(from_lines.map(of).collect()), chars, "lines");
    for word in words {
        for c in &word.chars {
            assert_eq!(c.bbox.y, c.origin_y, "{}", word.text);
            assert!(word.bbox.y <= c.bbox.y, "{}", word.text);
        }
    }
}

#[test]
fn test_small_print_beside_a_label_keeps_its_baseline() {
    let doc = page(
        "BT /F1 10 Tf 72 700 Td (HEADS) Tj ET\n\
         BT /F1 6.5 Tf 108 703.5 Td (fine print) Tj ET\n\
         BT /F1 6.5 Tf 200 703.5 Td (far away) Tj ET",
    );
    assert_one_baseline_for_one_glyph(&doc);
    let words = doc.extract_words(0).expect("words");
    let fine = words.iter().find(|w| w.text == "fine").expect("a word");
    assert_eq!(fine.bbox.y, 703.5);
}

#[test]
fn test_a_superscript_joined_to_its_word_keeps_its_baseline() {
    let doc = page(
        "BT /F1 10 Tf 72 700 Td (area) Tj ET\n\
         BT /F1 6.5 Tf 91.7 703.5 Td (note) Tj ET\n\
         BT /F1 10 Tf 110 700 Td (goes on) Tj ET",
    );
    assert_one_baseline_for_one_glyph(&doc);
}
