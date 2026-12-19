//! A backslash before a character with no escape meaning is dropped.
//!
//! §7.3.4.2: "If the character following the REVERSE SOLIDUS is not one of
//! those shown in Table 3, the REVERSE SOLIDUS shall be ignored." The decoder
//! for strings inside objects (titles, document information, annotation and
//! form values), so `(say \"hi\")` read as `say \"hi\"`; content streams,
//! decoded elsewhere, already dropped it. pdf.js and MuPDF drop it.

use pdf_oxide::PdfDocument;

fn page_with_outline(show: &str, title: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 700 Td {show} Tj ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Outlines /First 7 0 R /Last 7 0 R /Count 1 >>".to_string(),
        format!("<< /Title {title} /Parent 6 0 R /Dest [3 0 R /Fit] >>"),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_an_undefined_escape_drops_its_backslash_in_an_object_string() {
    let doc = PdfDocument::from_bytes(page_with_outline("(x)", r#"(say \"hi\" 50\%)"#)).unwrap();
    let outline = doc.get_outline().unwrap().expect("an outline");
    assert_eq!(outline[0].title, r#"say "hi" 50%"#);
}

#[test]
fn test_shown_text_and_object_strings_decode_alike() {
    let s = r#"(say \"hi\" 50\%)"#;
    let doc = PdfDocument::from_bytes(page_with_outline(s, s)).unwrap();
    assert_eq!(doc.extract_text(0).unwrap().trim(), r#"say "hi" 50%"#);
}

#[test]
fn test_defined_escapes_are_unchanged() {
    let doc = PdfDocument::from_bytes(page_with_outline("(x)", r"(a\\b \(c\) \101 \n)")).unwrap();
    assert_eq!(doc.get_outline().unwrap().unwrap()[0].title, "a\\b (c) A \n");
}
