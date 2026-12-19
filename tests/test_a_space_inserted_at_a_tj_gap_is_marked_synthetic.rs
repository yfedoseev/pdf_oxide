//! A character that `extract_chars` inserts is marked, so a caller can tell it
//! from one the content stream draws.
//!
//! ISO 32000-1:2008 §9.4.3: a number in a `TJ` array moves the text position by
//! that many thousandths of a text-space unit; the standard says nothing of
//! word spaces. Where the move is large enough to be a word gap,
//! `extract_chars` adds a space character for it. That space and a space the
//! stream draws were alike in every field, so a caller that rebuilds words,
//! lines or columns from characters could not tell the library's from the
//! page's. `TextChar::synthetic` is `true` for the first and `false` for every
//! character shown by the content stream.
//!
//! The page: Helvetica as `/F1`; one line with two words set apart by one `TJ`
//! offset only, one with a drawn space between its words, one justified line
//! whose drawn spaces are widened by offsets (no second space is added).

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 10 Tf \
         1 0 0 1 72 700 Tm [(Opening) -2000 (Balance)] TJ \
         1 0 0 1 72 680 Tm (Drawn space) Tj \
         1 0 0 1 72 660 Tm [(Justified ) -400 (words ) -400 (with ) -400 (drawn)] TJ ET";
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

/// The characters of the line drawn at height `y`, left to right.
fn line(y: f32) -> Vec<pdf_oxide::layout::TextChar> {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let mut line: Vec<_> = doc
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .filter(|c| (c.origin_y - y).abs() < 1.0)
        .collect();
    line.sort_by(|a, b| a.origin_x.total_cmp(&b.origin_x));
    line
}

#[test]
fn test_a_space_inserted_at_a_tj_gap_is_marked_synthetic() {
    let chars = line(700.0);
    let spaces: Vec<_> = chars.iter().filter(|c| c.char == ' ').collect();
    assert_eq!(spaces.len(), 1, "one gap, one space: {chars:?}");
    assert!(spaces[0].synthetic, "the space the library inserted");
    assert!(
        chars.iter().filter(|c| c.char != ' ').all(|c| !c.synthetic),
        "every drawn glyph is not"
    );
}

#[test]
fn test_a_space_the_stream_draws_is_not_marked_synthetic() {
    let chars = line(680.0);
    let text: String = chars.iter().map(|c| c.char).collect();
    assert_eq!(text, "Drawn space");
    assert!(chars.iter().all(|c| !c.synthetic), "{chars:?}");
}

#[test]
fn test_a_justified_line_with_drawn_spaces_has_no_synthetic_character() {
    let chars = line(660.0);
    let text: String = chars.iter().map(|c| c.char).collect();
    assert_eq!(text, "Justified words with drawn");
    assert!(chars.iter().all(|c| !c.synthetic), "{chars:?}");
}
