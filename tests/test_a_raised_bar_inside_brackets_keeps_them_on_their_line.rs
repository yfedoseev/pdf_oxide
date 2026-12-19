//! A macron drawn 2.9 pt above the baseline just before a closing bracket
//! is an accent on its line: the opening bracket stays on the line with the
//! closing one and the sentence that follows, rather than being read as a
//! line of its own above them. Invented text.

use pdf_oxide::PdfDocument;

/// A short line ending `=` at the right margin; below it, 12.95 pt lower,
/// `(` at x 126.67, optionally `B, p,p` stretched to end under the bar, a
/// macron (WinAnsi 0xAF) at x 156.77 raised 2.88 pt, `)` at x 161.79, then
/// `, the next claims agree with each other:` in italic.
fn page(inner: bool) -> Vec<u8> {
    let run = |font: &str, tc: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} 10.91 Tf {tc:.3} Tc 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content.push_str(&run("F1", 0.0, 259.53, 593.81, "-Rule, [ABC95\\])"));
    content.push_str(&run("F1", 0.0, 479.38, 593.81, "="));
    content.push_str(&run("F1", 0.0, 126.67, 580.86, "\\("));
    if inner {
        content.push_str(&run("F2", 0.78, 131.52, 580.86, "B, p,p"));
    }
    content.push_str(&run("F1", 0.0, 156.77, 583.74, "\\257"));
    content.push_str(&run("F1", 0.0, 161.79, 580.86, "\\)"));
    content.push_str(&run("F2", 0.0, 166.64, 580.86, ", the next claims agree"));
    content.push_str(&run("F2", 0.0, 278.28, 580.86, " with each other:"));
    content.push_str(&run("F1", 0.0, 257.47, 145.94, "-shapes, see for example [Abc19]."));
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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

fn sentence_line(inner: bool) -> String {
    let t = PdfDocument::from_bytes(page(inner))
        .expect("open")
        .extract_text(0)
        .expect("text");
    t.lines()
        .find(|l| l.contains("the next claims"))
        .unwrap_or_else(|| panic!("the sentence reads: {t:?}"))
        .to_string()
}

#[test]
#[ignore = "open: a raised bar before a closing bracket strands the opening bracket on a line above"]
fn test_a_raised_bar_inside_brackets_keeps_the_opening_bracket_on_its_line() {
    let line = sentence_line(false);
    assert!(line.contains('('), "the opening bracket stays on the line: {line:?}");
}

/// With text inside the brackets the line already holds together; this
/// guards it.
#[test]
fn test_a_raised_bar_over_bracketed_text_keeps_the_text_on_its_line() {
    let line = sentence_line(true);
    assert!(line.contains("(B, p,p"), "{line:?}");
}
