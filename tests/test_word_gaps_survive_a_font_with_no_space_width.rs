//! Word gaps survive a font whose widths do not cover the space.
//!
//! TeX subset fonts often have no space glyph: their `/Widths` start past
//! code 32 (here at 40), and the words of a line are placed by `Td` alone.
//! The space width the gap threshold is scaled by then fell back to the
//! font's default glyph width — half an em, where this font's space is a
//! third — and the intra-word kerning guard, at three quarters of it, took
//! every real word gap between lowercase letters for kerning:
//! `Hereisasampletext.`. A code the widths do not cover has no space width
//! to read, so the 0.25-em typographic default applies, as it does when the
//! font is not found at all.
//!
//! The widths, sizes and offsets are those of a pdfTeX page set in CMR12.

use pdf_oxide::PdfDocument;

/// CMR12's widths for codes 40..=121, as the page's font dictionary gives them.
const WIDTHS: &str = "380 380 489 761 272 326 272 489 489 489 489 489 489 489 489 489 489 489 \
    272 272 272 761 462 462 761 734 693 707 747 666 639 768 734 353 503 761 611 897 734 761 \
    666 761 720 544 707 734 734 1006 734 734 598 272 489 272 489 272 272 489 544 435 544 435 \
    299 489 544 272 299 516 272 816 544 489 544 516 380 386 380 544 516 707 516";

fn page() -> Vec<u8> {
    let content = "BT /F1 1 Tf 11.9552 0 0 11.9552 128.413 704.136 Tm (Here)Tj \
                   2.311 0 Td (is)Tj 0.985 0 Td (a)Tj 0.816 0 Td (sample)Tj \
                   3.269 0 Td (text.)Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /CMR12 /FirstChar 40 /LastChar 121 \
             /Widths [{WIDTHS}] /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
        ),
        "<< /Type /FontDescriptor /FontName /CMR12 /Flags 32 /FontBBox [-34 -251 988 750] \
         /ItalicAngle 0 /Ascent 694 /Descent -194 /CapHeight 683 /StemV 65 >>"
            .to_string(),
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

#[test]
fn test_td_placed_words_keep_their_spaces() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert_eq!(text.trim(), "Here is a sample text.");
}
