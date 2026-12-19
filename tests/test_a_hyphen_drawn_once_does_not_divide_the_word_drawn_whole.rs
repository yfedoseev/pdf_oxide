//! A document that draws a hyphenated spelling once mid-line, and the same word
//! whole elsewhere, wraps that word at a hyphen that is no part of it. A compound
//! it draws only with its hyphen keeps the hyphen at a wrap.

use pdf_oxide::PdfDocument;

const OTHER_PAGE: &str = "BT /F1 10 Tf 72 700 Td (some other words set on a page) Tj ET";

fn page_pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        // A page of other words: the words of the first are drawn on it alone.
        format!("<< /Length {} >>\nstream\n{OTHER_PAGE}\nendstream", OTHER_PAGE.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn lines(lines: &[&str]) -> String {
    let mut content = String::new();
    for (k, line) in lines.iter().enumerate() {
        let y = 700 - 14 * k;
        content.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({line}) Tj ET\n"));
    }
    content
}

#[test]
fn test_a_word_drawn_whole_is_rejoined_at_a_wrap_despite_one_hyphenated_sighting() {
    let doc = PdfDocument::from_bytes(page_pdf(&lines(&[
        "the official under-standing or testimony given",
        "all the understanding held here today is kept",
        "and the more of it is asked for by the under-",
        "standing officer of the office",
    ])))
    .expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("by the understanding officer"), "{text:?}");
    let markdown = doc
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(markdown.contains("by the understanding officer"), "{markdown:?}");
}

#[test]
fn test_a_compound_drawn_only_with_its_hyphen_keeps_it_at_a_wrap() {
    let doc = PdfDocument::from_bytes(page_pdf(&lines(&[
        "made in good-faith by those who sign it here",
        "and the more of it is asked for by a good-",
        "faith officer of the office",
    ])))
    .expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("a good-faith officer"), "{text:?}");
}

/// Drawn again and again with its hyphen, a compound is no slip of the
/// printer's, whatever one other sighting of the letters run together says.
#[test]
fn test_a_compound_drawn_repeatedly_keeps_its_hyphen_at_a_wrap_though_drawn_whole_once() {
    let doc = PdfDocument::from_bytes(page_pdf(&lines(&[
        "they will co-operate here and they co-operate there",
        "and some will cooperate with those who stay on",
        "and the more of it is asked for the more co-",
        "operate with the office of the others",
    ])))
    .expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("more co-operate with"), "{text:?}");
}
