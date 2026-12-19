//! A superscript drawn directly above a subscript after a word, the
//! subscript starting a hair to the left of the superscript, reads in the
//! order the two start across the line: subscript first. Invented text.

use pdf_oxide::PdfDocument;

/// `output pieces of` and ` value` in 9.96 pt Times-Roman on baseline 654.15;
/// then in 6.97 pt Times-Italic a `y` at x 405.42 raised 4.44 pt and a `k` at
/// x 405.37 lowered 3.44 pt. A lone `]` sits higher up the page.
fn page() -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content.push_str(&run("F1", 9.96, 501.85, 680.05, "]"));
    content.push_str(&run("F1", 9.96, 299.02, 654.15, "output pieces of"));
    content.push_str(&run("F1", 9.96, 374.35, 654.15, " value"));
    content.push_str(&run("F2", 6.97, 405.42, 658.59, "y"));
    content.push_str(&run("F2", 6.97, 405.37, 650.71, "k"));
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

#[test]
#[ignore = "open: a stacked superscript is read before the subscript that starts left of it"]
fn test_stacked_scripts_read_in_drawn_order_in_text() {
    let t = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(t.contains("value ky"), "{t:?}");
}

/// The two scripts stay on the word's line, together; this guards it.
#[test]
fn test_stacked_scripts_stay_on_their_line_in_text() {
    let t = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let line = t.lines().find(|l| l.contains("value")).expect("the line");
    assert!(line.contains("ky") || line.contains("yk"), "{line:?}");
}
