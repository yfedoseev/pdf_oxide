//! A form's name set large (several letters and figures, `K-7`) beside two
//! smaller lines from one left edge, a small label before it. The large run
//! is no initial letter of the lines beside it: it keeps its size and its
//! box, so the gap it was set with still parts it from the next word, on
//! every surface. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let runs = [
        ("F1", 7.0, 36.0, 433.0, "Form"),
        ("F2", 24.0, 57.6, 432.86, "K-7"),
        ("F2", 11.0, 106.5, 437.45, "Summary of the Yearly Toll"),
        ("F1", 7.0, 106.5, 446.0, "Office of the River Board"),
        (
            "F1",
            9.0,
            36.0,
            400.0,
            "Keep this summary with the records of the lock for three years.",
        ),
    ];
    let content: String = runs
        .iter()
        .map(|(f, s, x, y, t)| format!("BT /{f} {s} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"))
        .collect();
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        off.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in off {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    buf
}

/// The character after `K-7` on a surface's line: a space, never a letter.
fn after_name(s: &str) -> Option<char> {
    let at = s.find("K-7")?;
    s[at + 3..].trim_start_matches('*').chars().next()
}

#[test]
fn test_a_large_name_beside_smaller_lines_keeps_its_word_gap() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    for (surface, s) in [("text", &text), ("markdown", &md)] {
        let next = after_name(s).unwrap_or_else(|| panic!("the name is read in {surface}: {s}"));
        assert!(
            !next.is_alphanumeric(),
            "the large name keeps its gap to the next word in {surface}: {s}"
        );
    }
}
