//! The last line of a code block stays inside its fence.
//!
//! A grammar in a specification is set in a monospace face, and the prose
//! after it often follows on the next line with no paragraph gap. Each
//! monospace line ended at the next only when that line was monospace too,
//! so the last line of code ran on into the prose: the fence held
//! `TEXT = <any OCTET except CTLs,` and `but including LWS> A CRLF is
//! allowed ...` was left outside it, a line of code inside a paragraph.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let runs = [
        ("F2", 700.0, "token = 1*<any CHAR except CTLs>"),
        ("F2", 686.0, "  | \"a\" | \"b\" | DIGIT"),
        ("F1", 672.0, "Many ferry ticket names consist of words separated by spaces."),
    ];
    let content: String = runs
        .iter()
        .map(|(f, y, t)| format!("BT /{f} 12 Tf 72 {y} Td ({t}) Tj ET\n"))
        .collect();
    let font = |base: &str| {
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>")
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        font("Helvetica"),
        font("Courier"),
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

#[test]
fn test_prose_after_the_last_code_line_is_outside_the_fence() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    let fence = md
        .split("```")
        .nth(1)
        .unwrap_or_else(|| panic!("the monospace lines were not fenced:\n{md}"));
    assert!(fence.contains("DIGIT"), "the last code line left its fence:\n{md}");
    assert!(!fence.contains("Many header"), "prose inside the fence:\n{md}");
    let prose = md.lines().find(|l| l.contains("Many header")).unwrap_or("");
    assert!(!prose.contains("DIGIT"), "code joined the prose:\n{md}");
}
