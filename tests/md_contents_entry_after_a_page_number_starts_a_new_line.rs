//! A contents entry that follows an entry ending in its page number starts a
//! line of its own in Markdown.
//!
//! A contents page sets each entry's continuation lines at a hanging indent
//! and starts each entry left of it. An entry's last line closes on its page
//! number at the right margin, which is also how a wrapped line looks, and
//! the next entry's range label (`11-14.`) is no list marker — so the two
//! entries were joined into one line (`… house 18 11-14. Two friends …`).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    pdf_of(&[
        (54.0, 720.0, "9. A first visit to the cap-", None),
        (74.5, 711.7, "ital city", Some("15")),
        (51.0, 700.0, "10. A name day at the house", Some("18")),
        (37.6, 692.5, "11-14. Two friends meet", Some("20")),
        (51.0, 680.0, "15. A long road to the", None),
        (75.0, 670.0, "northern town", Some("26")),
    ])
}

/// One page of 8 pt lines, each `(x, y, text, page number at the right)`.
fn pdf_of(lines: &[(f32, f32, &str, Option<&str>)]) -> Vec<u8> {
    let mut content = String::new();
    for &(x, y, t, num) in lines {
        content += &format!("BT /F1 8 Tf {x} {y} Td ({t}) Tj ET\n");
        if let Some(n) = num {
            content += &format!("BT /F1 8 Tf 211 {y} Td ({n}) Tj ET\n");
        }
    }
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
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
fn test_md_contents_entry_after_a_page_number_starts_a_new_line() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        !md.lines()
            .any(|l| l.contains("house") && l.contains("friends")),
        "two entries are not one line: {md}"
    );
    assert!(
        md.lines()
            .any(|l| l.contains("visit") && l.contains("city")),
        "an entry's own wrap still joins: {md}"
    );
}

#[test]
fn test_md_reference_wrapped_onto_a_page_range_stays_one_paragraph() {
    // A reference's wrap that begins with its page range is no new entry:
    // the reference opens with a bracketed number, not a list number.
    let doc = PdfDocument::from_bytes(pdf_of(&[
        (
            72.0,
            700.0,
            "[8] A. Author (1961). Risk and doubt in choice, Journal 75(4),",
            None,
        ),
        (72.0, 690.0, "643-669. Online at the journal site.", None),
    ]))
    .unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        md.lines()
            .any(|l| l.contains("Journal") && l.contains("643-669")),
        "{md}"
    );
}
