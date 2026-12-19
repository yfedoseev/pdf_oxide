//! Markdown keeps a line of wide capitals whole.
//!
//! A line of mixed styles — `Body with BOLDWORD and ITALICWORD.` — above a
//! short list was torn in two, and the list was read between the halves:
//! `Body with **BOLDWORD**`, `- ITEMONE`, `and *ITALICWORD*.`. The column
//! finder saw an empty band where the list lines end, and asked whether the
//! body line runs across it word by word. It estimated each run's ink at no
//! more than 0.6 em a glyph, so bold capitals — 0.75 em a glyph — ended short
//! of where they do, a gap opened that the page does not have, and the line
//! was cut there. `extract_text` reads the line whole.

use pdf_oxide::PdfDocument;

/// The layout a markdown-to-PDF writer gave the page: each run placed at its
/// own position, as the spans it produced record.
fn page() -> Vec<u8> {
    let runs = [
        ("F2", 24.0, 72.0, 684.0, "HEADINGONE"),
        ("F1", 12.0, 72.0, 648.0, "Body with "),
        ("F2", 12.0, 132.0, 648.0, "BOLDWORD"),
        ("F1", 12.0, 204.0, 648.0, " and "),
        ("F3", 12.0, 232.0, 648.0, "ITALICWORD"),
        ("F1", 12.0, 308.7, 648.0, "."),
        ("F1", 12.0, 72.0, 612.0, "\\225 ITEMONE"),
        ("F1", 12.0, 72.0, 594.0, "\\225 ITEMTWO"),
        ("F1", 12.0, 72.0, 576.0, "\\225 ITEMTHREE"),
        ("F2", 18.0, 72.0, 531.0, "HEADINGTWO"),
        ("F4", 12.0, 72.0, 495.0, "CODEWORD"),
        ("F1", 12.0, 129.6, 495.0, " and a [LINKWORD]\\(https://example.org/\\)."),
    ];
    let content: String = runs
        .iter()
        .map(|(f, fs, x, y, t)| format!("BT /{f} {fs} Tf {x} {y} Td ({t}) Tj ET\n"))
        .collect();
    let font = |base: &str| {
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>")
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R /F4 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        font("Helvetica"),
        font("Helvetica-Bold"),
        font("Helvetica-Oblique"),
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
fn test_a_line_of_wide_capitals_above_a_list_stays_whole() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    let body = md.lines().find(|l| l.contains("Body with")).unwrap_or("");
    assert!(
        body.contains("BOLDWORD") && body.contains("ITALICWORD"),
        "the line was torn apart:\n{md}"
    );
    assert!(
        md.find("ITALICWORD") < md.find("ITEMONE"),
        "the list was read into the line:\n{md}"
    );
}
