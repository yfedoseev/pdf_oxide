//! A table-of-contents entry whose title holds subscripts (`K₅ and K₃;₃`)
//! is one line of the contents, ending in its page number: the subscript
//! does not cut it, and the stub before the subscript (`13.5 Returning to
//! K`) is no numbered heading. Invented text.

use pdf_oxide::PdfDocument;

/// Two contents entries at x 183.8 in 10.9 pt, 13.55 pt apart, each with its
/// page number, then `13.5 Returning to K₅ and K₃;₃ 546`: the `K`s in an
/// italic face and the subscripts 7.97 pt, 1.64 pt below the baseline.
fn page() -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content.push_str(&run("F1", 10.91, 183.82, 153.65, "13.3 A Formula for Faces "));
    content.push_str(&run("F1", 10.91, 316.82, 153.65, "544"));
    content.push_str(&run(
        "F1",
        10.91,
        183.82,
        140.10,
        "13.4 Bounding the Number of Sides in a Flat Shape ",
    ));
    content.push_str(&run("F1", 10.91, 431.82, 140.10, "545"));
    content.push_str(&run("F1", 10.91, 183.82, 126.55, "13.5 Returning to"));
    content.push_str(&run("F2", 10.91, 268.67, 126.55, "K"));
    content.push_str(&run("F1", 7.97, 277.42, 124.91, "5"));
    content.push_str(&run("F1", 10.91, 285.31, 126.55, "and"));
    content.push_str(&run("F2", 10.91, 303.79, 126.55, "K"));
    content.push_str(&run("F1", 7.97, 312.54, 124.91, "3;3"));
    content.push_str(&run("F1", 10.91, 336.40, 126.55, "546"));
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
fn test_a_contents_entry_with_a_subscript_is_no_heading_in_html() {
    let html = PdfDocument::from_bytes(page())
        .expect("open")
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("html");
    assert!(
        !html.contains("<h1>") && !html.contains("<h2>") && !html.contains("<h3>"),
        "no heading among contents entries: {html:?}"
    );
}

/// Markdown already reads the entry right; this guards it.
#[test]
fn test_a_contents_entry_with_a_subscript_is_no_heading_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(
        !md.lines().any(|l| l.starts_with('#')),
        "no heading among contents entries: {md:?}"
    );
}
