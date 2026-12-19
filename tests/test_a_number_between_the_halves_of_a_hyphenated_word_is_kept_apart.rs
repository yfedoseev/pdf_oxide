//! A number set between the two halves of a hyphenated word is kept, and the
//! word is joined.
//!
//! A word broken by a line-end hyphen continues on the next line of its
//! paragraph. A line holding only a number between the two halves is set
//! between the lines — a page number in a contents list, a line number, a
//! note marker — and is not part of the word. The page has a paragraph whose
//! first line ends `combi-` and whose next line begins `nation`, with a lone
//! `1` set in the left margin between them. Expected: `combination` is read
//! whole, and the `1` is still in the text.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 11 Tf 72 700 Td (state y) Tj ET\n\
                   BT /F1 11 Tf 110 700 Td (which state was chosen in every combi-) Tj ET\n\
                   BT /F1 7 Tf 50 693 Td (1) Tj ET\n\
                   BT /F1 11 Tf 72 686 Td (nation of the two runs, as before.) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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
fn test_the_word_is_joined_and_the_number_kept() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(text.contains("combination"), "the word is broken: {text:?}");
    assert!(
        text.lines().any(|l| l.split_whitespace().any(|w| w == "1")),
        "the number is lost: {text:?}"
    );
}
