//! Extracted text folds Arabic presentation forms from both Unicode ranges.
//!
//! A producer that pre-shapes Arabic writes contextual glyph forms, from
//! Presentation Forms-A (U+FB50–U+FDFF) or Forms-B (U+FE70–U+FEFF). Only
//! Forms-B was folded back to the base letters, so the same Persian word
//! read differently depending on which range the producer chose. And a
//! Lam-Alef ligature folded to its Lam alone: the Alef was lost.

use pdf_oxide::PdfDocument;

/// A page that shows each of `codes` as its own word, with a ToUnicode that
/// maps code `i + 1` to `targets[i]`.
fn document(targets: &[&str]) -> Vec<u8> {
    let entries: String = targets
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let hex: String = t.encode_utf16().map(|u| format!("{u:04X}")).collect();
            format!("<{:02X}> <{hex}>\n", i + 1)
        })
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         1 begincodespacerange <00> <FF> endcodespacerange\n\
         {} beginbfchar\n{entries}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        targets.len()
    );
    let content: String = (0..targets.len())
        .map(|i| format!("BT /F1 12 Tf {} 700 Td <{:02X}> Tj ET\n", 72 + 60 * i, i + 1))
        .collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len() + 1),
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

/// The letters of the extracted text, sorted: the fold is under test, not
/// the reading order of the words.
fn letters(targets: &[&str]) -> Vec<char> {
    let doc = PdfDocument::from_bytes(document(targets)).expect("open");
    let mut v: Vec<char> = doc
        .extract_text(0)
        .expect("text")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn test_forms_a_are_folded_like_forms_b() {
    // Keheh and Farsi Yeh, isolated, from Forms-A; Beh, isolated, from Forms-B.
    let got = letters(&["\u{FB8E}", "\u{FBFC}", "\u{FE8F}"]);
    let mut want = vec!['\u{06A9}', '\u{06CC}', '\u{0628}'];
    want.sort_unstable();
    assert_eq!(got, want);
}

#[test]
fn test_a_lam_alef_ligature_keeps_its_alef() {
    let got = letters(&["\u{FEFB}"]);
    assert_eq!(got, vec!['\u{0627}', '\u{0644}']);
}
