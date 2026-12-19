//! A one-character sign set in a font of its own stays in Markdown.
//!
//! A paper sets `±` in a symbol font between numbers set in the text font, so
//! the sign reaches the converters as a span of its own one character long.
//! The Markdown emitter dropped any span that short with no letter or digit —
//! meant for a separator alone on its line — and so dropped every `±` the
//! page had, while text and HTML kept them.

use pdf_oxide::PdfDocument;

/// One line, `14.38 ± 3.61 kPa and 6.20 ± 1.45 kPa`, with each sign drawn in
/// Symbol (code 0xB1 is `plusminus` in its built-in encoding).
fn document() -> Vec<u8> {
    let content = "BT /F1 11 Tf 72 700 Td (The values were 14.38 ) Tj ET \
                   BT /F2 11 Tf 189.5 700 Td (\\261) Tj ET \
                   BT /F1 11 Tf 198 700 Td ( 3.61 kPa and 6.20 ) Tj ET \
                   BT /F2 11 Tf 291.5 700 Td (\\261) Tj ET \
                   BT /F1 11 Tf 300 700 Td ( 1.45 kPa for the groups.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>".to_string(),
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

fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_sign_in_its_own_font_stays_in_markdown() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let md = flat(&doc.to_markdown(0, &Default::default()).unwrap());
    assert_eq!(md.matches('±').count(), 2, "{md}");
    assert!(md.contains("14.38 ± 3.61 kPa"), "{md}");
    assert!(md.contains("6.20 ± 1.45 kPa"), "{md}");
}

#[test]
fn test_text_and_html_keep_the_same_signs() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let text = flat(&doc.extract_text(0).unwrap());
    let html = flat(&doc.to_html(0, &Default::default()).unwrap());
    for (surface, out) in [("text", text), ("html", html)] {
        assert_eq!(out.matches('±').count(), 2, "{surface}: {out}");
    }
}
