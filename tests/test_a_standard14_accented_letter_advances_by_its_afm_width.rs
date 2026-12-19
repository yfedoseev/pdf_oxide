//! A Standard 14 font without `/Widths` advances an accented letter by the
//! letter's own AFM width.
//!
//! ISO 32000-1:2008 §9.6.2.2: the `/Widths` of the standard 14 fonts may be
//! omitted, and the reader then supplies the font's metrics. Annex D.2 puts
//! `eacute` at WinAnsi code 233 and `copyright` at 169. The reader's tables
//! ran over printable ASCII and a few punctuation codes, so every other code
//! above 127 advanced by a generic default and the glyphs after it drifted:
//! `é` in Helvetica is 556/1000 em, `©` in Times-Roman 760/1000.

use pdf_oxide::PdfDocument;

fn page(font: &str, show: &str) -> Vec<u8> {
    let content = format!("BT /F1 100 Tf 10 100 Td ({show}) Tj ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1000 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{font} /Encoding /WinAnsiEncoding >>"),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// The advance from the glyph `before` to the glyph after it, in 1/1000 em
/// at the 100 pt size the page uses.
fn advance_after(font: &str, show: &str, before: char) -> f32 {
    let doc = PdfDocument::from_bytes(page(font, show)).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let i = chars
        .iter()
        .position(|c| c.char == before)
        .unwrap_or_else(|| panic!("{before:?} not extracted: {chars:?}"));
    (chars[i + 1].bbox.x - chars[i].bbox.x) * 10.0
}

#[test]
fn test_a_standard14_accented_letter_advances_by_its_afm_width() {
    let e = advance_after("Helvetica", "caf\\351X", '\u{e9}');
    assert!((e - 556.0).abs() < 1.0, "é in Helvetica advanced {e}, the AFM width is 556");
    let c = advance_after("Times-Roman", "a\\251X", '\u{a9}');
    assert!((c - 760.0).abs() < 1.0, "© in Times-Roman advanced {c}, the AFM width is 760");
}
