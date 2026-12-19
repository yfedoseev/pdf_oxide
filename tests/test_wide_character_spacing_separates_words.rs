//! Character spacing wide enough to leave a word-sized gap between two glyphs
//! of one string separates them.
//!
//! ISO 32000-1:2008 §9.3.2: `Tc` is added to every glyph's displacement, and
//! §9.4.4 moves the next glyph by it like any other displacement; §9.10
//! leaves word boundaries to the reader, which judges them from where glyphs
//! land. A table generator that draws a row's MIN, TYP, MAX and UNIT cells as
//! one string with `Tc` of about 41 pt, cancelling it with `TJ` offsets
//! inside each value, puts 40 pt between `-`, `2.3`, `3.3` and `V`. Those
//! gaps were never read as boundaries: the row came out `-2.33.3V`, which
//! reads as one number.

use pdf_oxide::PdfDocument;

/// A page drawing, at 7.98 pt with character spacing `tc` (in unscaled text
/// space units; 5.1524 is 41.1 pt of extra advance per glyph), the `TJ`
/// array `array`, after a label.
fn page_with(tc: f32, array: &str) -> Vec<u8> {
    let content = format!(
        "BT /F1 1 Tf {tc} Tc 7.98 0 0 7.98 300 700 Tm {array} TJ ET\n\
         BT /F1 7.98 Tf 0 Tc 100 700 Td (Forward voltage) Tj ET"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

fn page(array: &str) -> Vec<u8> {
    page_with(5.1524, array)
}

fn words(pdf: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    doc.extract_text(0)
        .unwrap()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

#[test]
fn test_values_spread_by_character_spacing_are_separate_words() {
    // `-`, then `2.3` and `3.3` with the spacing cancelled inside each, then
    // `V`: 41 pt between the cells.
    let w = words(page("[(-2) 5152 (.) 5152 (33) 5152 (.) 5152 (3V)]"));
    let row: Vec<&str> = w
        .iter()
        .map(String::as_str)
        .skip_while(|t| *t != "voltage")
        .skip(1)
        .collect();
    assert_eq!(row, ["-", "2.3", "3.3", "V"], "{w:?}");
}

#[test]
fn test_spacing_cancelled_inside_a_value_keeps_it_whole() {
    // `0.5` and `10` with the spacing cancelled inside each value.
    let w = words(page("[(0) 5152 (.) 5152 (51) 5152 (0) 0 (n) 5152 (A)]"));
    let row: Vec<&str> = w
        .iter()
        .map(String::as_str)
        .skip_while(|t| *t != "voltage")
        .skip(1)
        .collect();
    assert_eq!(row, ["0.5", "10", "nA"], "{w:?}");
}

#[test]
fn test_tracked_letters_stay_one_word_when_the_gap_is_small() {
    // Tc 0.1 at 7.98 pt is 0.8 pt of tracking: letters, not words.
    let w = words(page_with(0.1, "[(SPACED)]"));
    assert!(w.iter().any(|t| t == "SPACED"), "{w:?}");
}

#[test]
fn test_uniformly_letter_spaced_text_stays_one_word() {
    // The same wide spacing after every glyph (a heading spread to fill its
    // box) is tracking: no glyph pair is tight, so no gap stands out as a
    // word boundary.
    let w = words(page_with(1.0, "[(WASHINGTON)]"));
    assert!(w.iter().any(|t| t == "WASHINGTON"), "{w:?}");
}
