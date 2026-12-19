//! A fenced code block holds the printed text, with no emphasis markers.
//!
//! Lines set entirely in a monospace face are fenced as code. Where some of
//! their runs were bold, the `**` markers were written into the line before
//! it was fenced, and a fence shows them as literal asterisks:
//! `**CHAPTER ONE:** Creators 21`. A monospace run is code, which Markdown
//! does not emphasise.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let runs = [
        ("F2", 72.0, 700.0, "PREFACE"),
        ("F1", 129.6, 700.0, "and a note on the text xiii"),
        ("F2", 72.0, 686.0, "CHAPTER ONE:"),
        ("F1", 165.6, 686.0, "Creators 21"),
        ("F1", 72.0, 672.0, "Recorded Music, on tape 55"),
    ];
    // Courier sets every glyph 7.2 pt wide at 12 pt: each run starts where
    // the one before it on its line ends, and the word starts differ from
    // line to line, so the lines are text and not a table's columns.
    let content: String = runs
        .iter()
        .map(|(f, x, y, t)| format!("BT /{f} 12 Tf {x} {y} Td ({t}) Tj ET\n"))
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
        font("Courier"),
        font("Courier-Bold"),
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
fn test_bold_monospace_runs_are_fenced_without_markers() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    let fence = md
        .split("```")
        .nth(1)
        .unwrap_or_else(|| panic!("the monospace lines were not fenced:\n{md}"));
    assert!(fence.contains("CHAPTER ONE: Creators 21"), "{md}");
    assert!(!fence.contains('*'), "emphasis markers inside the fence:\n{md}");
}
