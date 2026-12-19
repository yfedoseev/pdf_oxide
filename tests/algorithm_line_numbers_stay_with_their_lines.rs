//! An algorithm's line numbers are read with the statements they number.
//!
//! The numbers are a right-aligned strip of `14:`-style labels set a size
//! smaller than the statements, and each statement is indented to its nesting
//! depth, so between the strip and the statements there is an empty corridor
//! some 5–50 pt wide on every row. Each statement is drawn by the same text
//! object as its number, on the same baseline (ISO 32000-1:2008 §9.4.4). That
//! corridor is the gap between a label and its line, not a gutter between two
//! columns: read as one, the numbers came out as a column of their own before
//! the statements (`14: 15: 16: 17: end procedure end for end for return …`).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT\n\
        1 0 0 1 135.48 600 Tm /F1 8 Tf (14:) Tj\n\
        /F2 10 Tf [-3490 (end for)] TJ\n\
        1 0 0 1 135.48 588 Tm /F1 8 Tf (15:) Tj\n\
        /F2 10 Tf [-1990 (end for)] TJ\n\
        1 0 0 1 135.48 576 Tm /F1 8 Tf (16:) Tj\n\
        /F2 10 Tf [-1990 (return)] TJ /F1 10 Tf [-250 (Trained model) -250 (M)] TJ \
        /F1 7 Tf -1.5 Ts (t) Tj 0 Ts /F1 10 Tf [-250 (and its key) -250 (W = \\050w)] TJ \
        /F1 7 Tf -1.5 Ts (k) Tj 0 Ts /F1 10 Tf (\\051) Tj /F1 7 Tf 3 Ts (m) Tj 0 Ts (k=1) Tj\n\
        1 0 0 1 135.48 564 Tm /F1 8 Tf (17:) Tj\n\
        /F2 10 Tf [-500 (end procedure)] TJ\n\
        ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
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

/// The text with markup removed and white space collapsed.
fn plain(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            },
            '*' | '#' if !in_tag => {},
            _ if !in_tag => out.push(c),
            _ => {},
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn assert_numbered_in_order(surface: &str, out: &str) {
    let t = plain(out);
    let at = |needle: &str| {
        t.find(needle)
            .unwrap_or_else(|| panic!("{surface}: {needle:?} missing from {t:?}"))
    };
    assert!(
        at("14: end for") < at("15: end for")
            && at("15: end for") < at("16: return")
            && at("16: return") < at("17: end procedure"),
        "{surface}: each number stays with its statement, in order: {t:?}"
    );
}

#[test]
fn test_algorithm_line_numbers_stay_with_their_lines_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_numbered_in_order("markdown", &md);
}

#[test]
fn test_algorithm_line_numbers_stay_with_their_lines_in_html() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert_numbered_in_order("html", &html);
}

#[test]
fn test_algorithm_line_numbers_stay_with_their_lines_in_text() {
    // The control: plain text already reads each number with its statement.
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert_numbered_in_order("text", &doc.extract_text(0).unwrap());
}
