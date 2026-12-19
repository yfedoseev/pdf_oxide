//! A word broken at a line end keeps its hyphen when the document itself
//! draws that word with the hyphen mid-line, and a genuine wrap still closes.
//!
//! Whether a line-end hyphen is a wrap marker or part of the word cannot be
//! read from the string: `single-` / `pass` and `infor-` / `mation` look
//! alike. The document's own spelling decides it — a paper that writes
//! `single-pass` mid-line elsewhere means the compound. Every wrap was closed
//! with the hyphen dropped (`singlepass`), on all three surfaces, while a
//! separate pass refused genuine wraps outside a list of English words.

use pdf_oxide::PdfDocument;

/// Two pages: the first draws `single-pass` mid-line, the second breaks it at
/// a line end and also wraps `infor-` / `mation`.
fn document() -> Vec<u8> {
    let page1 = "BT /F1 11 Tf 72 700 Td (We use a single-pass decoder throughout.) Tj ET";
    let page2 = "BT /F1 11 Tf 72 700 Td (The method is a single-) Tj 0 -13 Td \
                 (pass design that keeps the infor-) Tj 0 -13 Td (mation it needs.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page1}\nendstream", page1.len()),
        format!("<< /Length {} >>\nstream\n{page2}\nendstream", page2.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn surfaces() -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let opts = Default::default();
    vec![
        ("text", flat(&doc.extract_text(1).unwrap())),
        ("markdown", flat(&doc.to_markdown(1, &opts).unwrap())),
        ("html", flat(&doc.to_html(1, &opts).unwrap())),
    ]
}

#[test]
fn test_a_compound_drawn_elsewhere_keeps_its_hyphen_on_every_surface() {
    for (surface, out) in surfaces() {
        assert!(out.contains("single-pass design"), "{surface}: {out}");
        assert!(!out.contains("singlepass"), "{surface}: {out}");
    }
}

#[test]
fn test_a_genuine_wrap_still_closes_on_every_surface() {
    for (surface, out) in surfaces() {
        assert!(out.contains("information it needs"), "{surface}: {out}");
    }
}

#[test]
fn test_the_answer_does_not_depend_on_which_page_is_read_first() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let first = flat(&doc.extract_text(1).unwrap());
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let _ = doc.extract_text(0).unwrap();
    assert_eq!(flat(&doc.extract_text(1).unwrap()), first);
}
