//! A space inserted for a word gap in a `TJ` array reports the font's name,
//! as the characters drawn in that font do.
//!
//! ISO 32000-1:2008 §9.4.3: a number in a `TJ` array moves the text position
//! by that many thousandths of a text-space unit. Where the move is large
//! enough to be a word gap, `extract_chars` adds a space character for it.
//! That space reported the font's resource name from the page's
//! `/Resources` (`F1`) rather than its name (`Helvetica`, §9.6.2
//! `/BaseFont`), so one font appeared under two names on one page.
//!
//! A justified line draws its spaces and widens them with `TJ` offsets. A
//! space was inserted after the drawn one as well, so `extract_chars` gave
//! two spaces for one gap. A gap space is not inserted after a space the
//! same array has just drawn; a space ending an earlier line is not that.
//!
//! The page: Helvetica as `/F1`, one line with a drawn space and words set
//! apart by `TJ` offsets only, and one justified line whose drawn spaces are
//! widened by offsets.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    page_with(
        "BT /F1 10 Tf 1 0 0 1 72 700 Tm \
         [(Opening Balance) -2000 (12,500.00)] TJ \
         1 0 0 1 72 680 Tm [(Words) -400 (set) -400 (apart) -400 (by) -400 (offsets)] TJ \
         1 0 0 1 72 660 Tm [(Justified ) -400 (words ) -400 (with ) -400 (drawn ) -400 (spaces)] TJ ET",
    )
}

fn page_with(content: &str) -> Vec<u8> {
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

#[test]
fn test_a_space_inserted_at_a_tj_gap_reports_its_fonts_name() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let drawn: Vec<&str> = chars
        .iter()
        .filter(|c| c.char != ' ')
        .map(|c| c.font_name.as_str())
        .collect();
    assert!(drawn.iter().all(|f| *f == "Helvetica"), "{drawn:?}");
    let spaces: Vec<&str> = chars
        .iter()
        .filter(|c| c.char == ' ')
        .map(|c| c.font_name.as_str())
        .collect();
    assert!(spaces.len() >= 4, "the TJ gaps are spaces: {spaces:?}");
    assert!(spaces.iter().all(|f| *f == "Helvetica"), "one font, one name: {spaces:?}");
}

#[test]
fn test_a_drawn_space_widened_by_a_tj_offset_is_one_space() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let mut line: Vec<_> = doc
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .filter(|c| (c.origin_y - 660.0).abs() < 1.0)
        .collect();
    line.sort_by(|a, b| a.origin_x.total_cmp(&b.origin_x));
    let text: String = line.iter().map(|c| c.char).collect();
    assert_eq!(text, "Justified words with drawn spaces", "one space per gap");
}

#[test]
fn test_a_justified_line_reads_alike_in_chars_and_in_text() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Justified words with drawn spaces"), "{text:?}");
}

#[test]
fn test_a_gap_opening_an_array_is_not_taken_by_the_space_ending_the_line_before() {
    // The first line ends in a drawn space. The second line opens with a gap,
    // then a word: that gap is a word gap of its own.
    let doc = PdfDocument::from_bytes(page_with(
        "BT /F1 10 Tf 1 0 0 1 72 700 Tm [(Total: )] TJ \
         1 0 0 1 72 680 Tm [-2000 (Value)] TJ ET",
    ))
    .unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let before_value = chars
        .iter()
        .filter(|c| c.char == ' ' && (c.origin_y - 680.0).abs() < 1.0)
        .count();
    assert_eq!(before_value, 1, "the gap before the word on the second line: {chars:?}");
}
