//! A portrait page with `/Rotate 90` whose content is drawn sideways so that it
//! displays upright (ISO 32000-1:2008 §7.7.3.3, Table 30) reads in its displayed
//! frame: the words of a displayed line stay one line, in order, however each
//! word was positioned.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Words as `(x, y, size, text)` in the displayed frame (792 wide, 612 high);
/// the content stream turns that frame into the unrotated page's.
fn page(words: &[(f32, f32, f32, &str)]) -> Vec<u8> {
    let mut c = String::from("q 0 1 -1 0 612 0 cm\n");
    for (x, y, size, text) in words {
        c.push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    c.push_str("Q\n");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 90 \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn words() -> Vec<(f32, f32, f32, &'static str)> {
    let mut v = vec![
        (72.0, 520.0, 17.0, "8"),
        (98.0, 520.0, 17.0, "Module"),
        (160.0, 520.0, 17.0, "Schematics"),
    ];
    let mut x = 72.0;
    for w in [
        "This",
        "is",
        "the",
        "reference",
        "design",
        "of",
        "the",
        "module.",
    ] {
        v.push((x, 490.0, 11.0, w));
        x += 6.1 * w.len() as f32 + 5.0;
    }
    v
}

#[test]
fn test_the_words_of_a_displayed_line_read_as_one_line() {
    let doc = PdfDocument::from_bytes(page(&words())).expect("open");
    let text = doc.extract_text(0).expect("text");
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains("8 Module Schematics"), "heading whole: {text:?}");
    assert!(
        flat.contains("This is the reference design of the module."),
        "sentence whole: {text:?}"
    );
    assert!(
        flat.find("Schematics").unwrap() < flat.find("This").unwrap(),
        "heading first: {text:?}"
    );
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        assert!(line.split_whitespace().count() >= 3, "no stray one-word lines: {text:?}");
    }
}

#[test]
fn test_markdown_keeps_the_displayed_lines_whole() {
    let doc = PdfDocument::from_bytes(page(&words())).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(md.contains("Module Schematics"), "{md}");
    assert!(md.contains("This is the reference design of the module."), "{md}");
}
