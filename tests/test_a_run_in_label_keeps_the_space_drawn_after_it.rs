//! A word set larger than the text after it on its line, whose drawn space the
//! next run starts inside, is still a word: HTML must not run the two together.

use pdf_oxide::PdfDocument;

fn page_pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_string(),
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

#[test]
fn test_html_keeps_the_space_between_a_larger_first_word_and_the_rest_of_its_line() {
    // The second run starts 1 pt before the first run's drawn space ends.
    let mut content = String::from("BT /F1 18 Tf 72 700 Td (LABEL ) Tj ET\n");
    content.push_str("BT /F2 12 Tf 131 700 Td (body words follow it here) Tj ET\n");
    for line in 1..12 {
        let y = 700 - 16 * line;
        content.push_str(&format!(
            "BT /F2 12 Tf 72 {y} Td (and more body words of the page go on along here) Tj ET\n"
        ));
    }
    let doc = PdfDocument::from_bytes(page_pdf(&content)).expect("open");
    let options = pdf_oxide::converters::ConversionOptions::default();
    let html = doc.to_html(0, &options).expect("html");
    let plain: String = {
        let mut out = String::new();
        let mut in_tag = false;
        for c in html.chars() {
            match c {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => out.push(c),
                _ => {},
            }
        }
        out
    };
    assert!(plain.contains("LABEL body"), "{html}");
}
