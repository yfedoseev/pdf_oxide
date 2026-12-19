//! A free text note with no appearance stream is drawn with the character
//! codes of its font's encoding, not the UTF-8 bytes of its text (ISO
//! 32000-1:2008 §12.5.6.6, §12.7.3.3, §9.4.3).
//!
//! The note `café` is the same marks on the page as the string `(caf\351)`
//! shown in Helvetica with WinAnsi: before, `é` was written as the two bytes
//! `C3 A9`, which WinAnsi reads as `Ã©`.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn build(objects: &[String]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// A page with the note `café` in a rectangle and no other content.
fn page_with_note() -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R] >>".to_string(),
        "<< /Type /Annot /Subtype /FreeText /Rect [10 10 190 90] /Border [0 0 0] \
         /DA (/Helv 12 Tf 0 g) /Contents (caf\\351) >>"
            .to_string(),
    ])
}

/// The same marks as page content: the note's first line sits 2 pt in from the
/// left of its rectangle and a baseline 0.8 of the size below its top less 2.
fn page_with_text() -> Vec<u8> {
    let content = "BT /F1 12 Tf 12 78.4 Td (caf\\351) Tj ET";
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ])
}

fn grey_pixels(pdf: Vec<u8>) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(144).as_raw()).unwrap();
    img.data.iter().step_by(4).copied().collect()
}

#[test]
fn test_a_note_without_an_appearance_is_drawn_with_the_winansi_code_of_its_letters() {
    let note = grey_pixels(page_with_note());
    let text = grey_pixels(page_with_text());
    assert_eq!(note.len(), text.len());
    let differing = note
        .iter()
        .zip(&text)
        .filter(|(a, b)| a.abs_diff(**b) > 48)
        .count();
    let inked = text.iter().filter(|&&v| v < 128).count();
    assert!(inked > 50, "the control draws the word: {inked}");
    assert!(
        differing * 20 < inked,
        "the note differs from the word on {differing} pixels of {inked} inked"
    );
}
