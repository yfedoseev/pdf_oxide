//! Word spacing applies to the space of a simple font whose name declares a
//! GB code page.
//!
//! ISO 32000-1:2008 §9.3.3: `Tw` is added to the displacement of every
//! single-byte character code 32. Span extraction decodes a simple font
//! named for a GB code page (`…-GBK`) through its own path, which added `Tc`
//! per byte and never `Tw`, so the space after a word fell short by the word
//! spacing the page applies.

use pdf_oxide::PdfDocument;

/// A page showing `A B` at 10 pt with `tw` word spacing in a simple font
/// named `SimSun-GBK`.
fn page(tw: u32) -> Vec<u8> {
    let content = format!("BT /F1 10 Tf {tw} Tw 72 700 Td (A B) Tj ET");
    let widths: Vec<String> = (32..=66).map(|_| "500".to_string()).collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /SimSun-GBK /FirstChar 32 /LastChar 66 \
             /Widths [{}] /Encoding /WinAnsiEncoding >>",
            widths.join(" ")
        ),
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

/// The width the extracted spans cover, from the first one's left edge to
/// the last one's right edge.
fn extent(pdf: Vec<u8>) -> f32 {
    let spans = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_spans(0)
        .unwrap();
    let left = spans.iter().map(|s| s.bbox.x).fold(f32::INFINITY, f32::min);
    let right = spans
        .iter()
        .map(|s| s.bbox.x + s.bbox.width)
        .fold(f32::NEG_INFINITY, f32::max);
    right - left
}

#[test]
fn test_word_spacing_widens_the_space() {
    let plain = extent(page(0));
    let spaced = extent(page(10));
    assert!((spaced - plain - 10.0).abs() < 0.1, "0 Tw {plain} vs 10 Tw {spaced}");
}
