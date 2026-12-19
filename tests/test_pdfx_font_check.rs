//! The PDF/X font check sees composite fonts, the Standard 14 and every
//! resource.
//!
//! PDF/X requires every font embedded, the Standard 14 included (ISO 15930-7
//! §6.3.5). The check looked for a font file on the font dictionary itself and
//! its descriptor, never following a Type 0 font's `/DescendantFonts` to the
//! CIDFont that carries the descriptor (§9.7.1) — so every embedded composite
//! font was reported unembedded — while it exempted the Standard 14, so an
//! unembedded Helvetica passed. It read only each page's own `/Resources`.

use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel, XErrorCode};
use pdf_oxide::PdfDocument;

fn pdf(page_extra: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /TrimBox [0 0 612 792] {page_extra} >>"),
    ];
    objects.extend_from_slice(extra);
    let mut out = b"%PDF-1.6\n".to_vec();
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

fn unembedded_reported(bytes: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    validate_pdf_x(&doc, PdfXLevel::X4)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == XErrorCode::FontNotEmbedded)
}

#[test]
fn test_an_embedded_composite_font_is_embedded() {
    let bytes = pdf(
        "/Resources << /Font << /F1 4 0 R >> >>",
        &[
            "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H /DescendantFonts [5 0 R] >>".to_string(),
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 6 0 R >>".to_string(),
            "<< /Type /FontDescriptor /FontName /X /Flags 4 /FontBBox [0 0 1 1] /ItalicAngle 0 /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile2 7 0 R >>".to_string(),
            "<< /Length 1 >>\nstream\nx\nendstream".to_string(),
        ],
    );
    assert!(!unembedded_reported(bytes));
}

#[test]
fn test_an_unembedded_standard_14_font_is_unembedded() {
    let bytes = pdf(
        "/Resources << /Font << /F1 4 0 R >> >>",
        &["<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string()],
    );
    assert!(unembedded_reported(bytes));
}

#[test]
fn test_a_font_used_in_a_form_is_checked() {
    let content = "BT /F1 9 Tf (a) Tj ET";
    let bytes = pdf(
        "/Resources << /XObject << /Fm1 4 0 R >> >>",
        &[
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{content}\nendstream",
                content.len()
            ),
            "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding >>".to_string(),
        ],
    );
    assert!(unembedded_reported(bytes));
}
