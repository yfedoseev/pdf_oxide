//! A font resource name written with `#xx` escapes finds its font.
//!
//! ISO 32000-1:2008 §7.3.5: any byte of a name other than null may be written
//! as `#` and two hexadecimal digits, and the escaped and plain spellings are
//! the same name. Acrobat writes font keys such as `/*Minion#20Pro-6939h`;
//! when the `Tf` operand kept its escapes it matched no key in `/Font`, the
//! characters lost their font name and fell back to default widths.

use pdf_oxide::PdfDocument;

/// `Hello` in Helvetica, with the font keyed and selected as `key`.
fn page(key: &str) -> Vec<u8> {
    let content = format!("BT {key} 24 Tf 72 700 Td (Hello) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << {key} 4 0 R >> >> /Contents 5 0 R >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

/// (font name, width of `H`) of the first character.
fn first_char(key: &str) -> (String, f32) {
    let doc = PdfDocument::from_bytes(page(key)).unwrap();
    let c = doc.extract_chars(0).unwrap().remove(0);
    (c.font_name, c.bbox.width)
}

#[test]
fn test_a_plain_key_resolves() {
    let (name, width) = first_char("/F1");
    assert_eq!(name, "Helvetica");
    assert!((width - 17.33).abs() < 0.05, "{width}");
}

#[test]
fn test_an_escaped_spelling_of_a_plain_key_resolves() {
    assert_eq!(first_char("/F#31"), first_char("/F1"));
}

#[test]
fn test_a_key_with_an_escaped_space_resolves() {
    assert_eq!(first_char("/F#201"), first_char("/F1"));
    assert_eq!(first_char("/*Minion#20Pro-6939h"), first_char("/F1"));
}
