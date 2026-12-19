//! A right-to-left page reads its right column first.
//!
//! A Hebrew or Arabic page is read from its right edge, and so are its columns:
//! the right column comes first (ISO 32000-1 §14.8.2.3 leaves reading order to
//! the content, and for these scripts it runs right to left). Every ordering
//! layer — the text extractor's column sort, the same-row sort and XY-cut —
//! placed columns left to right, so a two-column Hebrew newspaper came out
//! with its second column first. The page's direction is decided from its
//! letters, and on a right-to-left page columns are read right to left.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Codes A–E draw alef, bet, gimel, dalet, he (Adobe Glyph List names).
const FONT: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << \
     /Differences [65 /afii57664 /afii57665 /afii57666 /afii57667 /afii57668] >> >>";

/// Two columns: the right one (x 330) holds words of alef and bet, the left
/// one (x 72) words of gimel and dalet. Each line is a separate text object.
fn two_column_page() -> Vec<u8> {
    let mut content = String::new();
    for i in 0..12 {
        let y = 720 - i * 16;
        content.push_str(&format!("BT /F1 12 Tf 330 {y} Td (AAAA BBBB AAAA BBBB) Tj ET\n"));
        content.push_str(&format!("BT /F1 12 Tf 72 {y} Td (CCCC DDDD CCCC DDDD) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 {FONT} >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

/// Whether all of the right column's text (alef) comes before any of the
/// left column's (gimel) in `s`: the columns are read whole, right first, not
/// interleaved row by row.
fn right_column_first(s: &str) -> bool {
    match (s.rfind('\u{5D0}'), s.find('\u{5D2}')) {
        (Some(right_end), Some(left_start)) => right_end < left_start,
        _ => panic!("both columns must be extracted: {s:?}"),
    }
}

#[test]
fn test_plain_text_reads_the_right_column_first() {
    let doc = PdfDocument::from_bytes(two_column_page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(right_column_first(&text), "{text}");
}

#[test]
fn test_markdown_reads_the_right_column_first() {
    let doc = PdfDocument::from_bytes(two_column_page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(right_column_first(&md), "{md}");
}
