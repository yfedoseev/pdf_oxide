//! PDFDocEncoding text strings decode by Annex D's table.
//!
//! PDFDocEncoding is not Latin-1 with a patch at 0x80–0x9F: ISO 32000-1:2008
//! Annex D.3, Table D.2 puts the spacing accents at 0x18–0x1F (breve, caron,
//! circumflex, dot above, double acute, ogonek, ring, tilde), the euro sign at
//! 0xA0, curly double quotes at 0x8D and 0x8E, and leaves 0x7F, 0x9F and 0xAD
//! undefined. The table mapped 0x00–0x7F and 0xA0–0xFF as identity and 0x8D
//! and 0x8E to the ASCII quote, so a bookmark titled `€ 5` read as a
//! no-break space and five, and every accent at 0x18–0x1F as a C0 control.

use pdf_oxide::PdfDocument;

/// One page and one outline item whose `/Title` is the hex string `title`.
fn outline_titled(title: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        "<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count 1 >>".to_string(),
        format!("<< /Title <{title}> /Parent 4 0 R /Dest [3 0 R /Fit] >>"),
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

fn title(hex: &str) -> String {
    let doc = PdfDocument::from_bytes(outline_titled(hex)).unwrap();
    doc.get_outline().unwrap().expect("an outline")[0]
        .title
        .clone()
}

#[test]
fn test_accents_at_0x18_to_0x1f() {
    assert_eq!(
        title("18191A1B1C1D1E1F"),
        "\u{2D8}\u{2C7}\u{2C6}\u{2D9}\u{2DD}\u{2DB}\u{2DA}\u{2DC}"
    );
}

#[test]
fn test_euro_at_0xa0_and_curly_quotes_at_0x8d_0x8e() {
    assert_eq!(title("A020358D418E"), "\u{20AC} 5\u{201C}A\u{201D}");
}

/// Undefined codes carry no character.
#[test]
fn test_undefined_codes_carry_no_character() {
    assert_eq!(title("417F42AD43"), "ABC");
}

/// **The control.** Latin-1 letters above 0xA0 are unchanged.
#[test]
fn test_latin1_letters_are_unchanged() {
    assert_eq!(title("E9E8FF"), "\u{E9}\u{E8}\u{FF}");
}
