//! UTF-16 text strings decode as UTF-16 even when damaged or language-tagged.
//!
//! A text string with the U+FEFF byte-order mark is UTF-16BE (ISO 32000-1
//! §7.9.2.2). One with an unpaired surrogate read back as its raw bytes taken
//! for UTF-8, mark included; and a language escape (§7.9.2.2.1, ESC language
//! code ESC) was left in the decoded text.

use pdf_oxide::PdfDocument;

fn with_title(hex: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!("<< /Title <{hex}> >>"),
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
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

fn title(hex: &str) -> String {
    PdfDocument::from_bytes(with_title(hex))
        .unwrap()
        .document_info()
        .unwrap()
        .title
        .expect("title")
}

#[test]
fn test_unpaired_surrogate_becomes_a_replacement_character() {
    // FEFF, then a lone high surrogate D800, then "AB".
    assert_eq!(title("FEFFD80000410042"), "\u{FFFD}AB");
}

#[test]
fn test_language_escape_is_not_part_of_the_text() {
    // FEFF, ESC "en" ESC, then "Hi".
    assert_eq!(title("FEFF001B656E001B00480069"), "Hi");
}
