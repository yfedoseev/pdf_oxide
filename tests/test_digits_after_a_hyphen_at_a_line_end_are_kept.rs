//! A line that ends in a hyphenated name with a number and a comma
//! (`gpt-4,`, `class-2,`) followed by a line that starts with a lower-case
//! word keeps every glyph it draws: the digits and the comma are text on the
//! page, not a citation to be dropped while joining a wrapped word.
//!
//! The page holds a three-line paragraph in Helvetica. Expected: the text and
//! the Markdown both carry `gpt-4,` (and `class-2,`), never `gptwhich`.
//!
//! ISO 32000-1:2008 §9.10.1: text extraction reports the characters the
//! content stream shows; a hyphen at a line end may at most be removed
//! itself, never the characters after it.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf(content: &str) -> Vec<u8> {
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
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// A paragraph of three lines, 14 pt apart, left-aligned at 72 pt.
fn paragraph(lines: [&str; 3]) -> Vec<u8> {
    pdf(&format!(
        "BT /F1 12 Tf 14 TL 72 700 Td ({}) Tj T* ({}) Tj T* ({}) Tj ET",
        lines[0], lines[1], lines[2]
    ))
}

fn surfaces(bytes: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    let opts = ConversionOptions::default();
    vec![
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
    ]
}

#[test]
fn test_a_number_and_comma_after_a_hyphen_before_a_line_break_are_kept() {
    let page = paragraph([
        "the scores reported for the model gpt-4,",
        "which was tuned on a small set of",
        "examples, stay close to the baseline.",
    ]);
    for (surface, out) in surfaces(page) {
        assert!(!out.contains("gptwhich"), "{surface}: digits deleted: {out:?}");
        assert!(out.contains("gpt-4,"), "{surface}: `gpt-4,` not kept: {out:?}");
    }
}

#[test]
fn test_a_class_number_after_a_hyphen_before_a_line_break_is_kept() {
    let page = paragraph([
        "the samples were sorted into class-2,",
        "which holds the larger pieces, and",
        "the rest went into a second tray.",
    ]);
    for (surface, out) in surfaces(page) {
        assert!(!out.contains("classwhich"), "{surface}: digits deleted: {out:?}");
        assert!(out.contains("class-2,"), "{surface}: `class-2,` not kept: {out:?}");
    }
}
