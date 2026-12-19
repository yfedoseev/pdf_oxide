//! A rotated line drawn glyph by glyph under a flipped page matrix reads in
//! the order it is drawn.
//!
//! ISO 32000-1:2008 §9.4.2: the text rendering matrix is the text matrix
//! followed by the CTM, `Tm × CTM`. A drawing tool that flips the page
//! (`1 0 0 -1` scaled) and sets a text matrix per glyph, rotated and flipped
//! back (`0 41 41 0`), draws a line reading down the page. The direction was
//! taken from `CTM × Tm`, which for a flip and a rotation that do not
//! commute is the opposite one, so the glyphs were ordered up the page and
//! every word came out reversed ("et ad dna" for "and date").

use pdf_oxide::PdfDocument;

/// Helvetica advance widths, per 1000 em, for the glyphs used.
fn width(ch: char) -> f32 {
    match ch {
        'S' => 667.0,
        'i' => 222.0,
        ' ' | '.' | 't' => 278.0,
        _ => 556.0,
    }
}

/// A page under `cm` showing "Sign. and date" one glyph per text matrix,
/// each `glyph_matrix(offset along the line)`.
fn page(cm: &str, glyph_matrix: impl Fn(f32) -> String) -> Vec<u8> {
    let mut content = format!("{cm} BT /F1 1 Tf");
    let mut offset = 0.0;
    for ch in "Sign. and date".chars() {
        content.push_str(&format!(" {} Tm ({ch}) Tj", glyph_matrix(offset)));
        offset += width(ch) * 41.0 / 1000.0;
    }
    content.push_str(" ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 598 845] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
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

fn text(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    doc.extract_text(0)
        .unwrap()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// The page flipped, as a drawing tool's 0.24-scale output is.
const FLIPPED: &str = "0.24 0 0 -0.24 0 845 cm";

#[test]
fn test_line_reading_down_a_flipped_page_keeps_its_order() {
    let pdf = page(FLIPPED, |o| format!("0 41 41 0 150 {:.3}", 1000.0 + o));
    assert_eq!(text(pdf), "Sign. and date");
}

#[test]
fn test_line_reading_up_a_flipped_page_keeps_its_order() {
    let pdf = page(FLIPPED, |o| format!("0 -41 -41 0 150 {:.3}", 3000.0 - o));
    assert_eq!(text(pdf), "Sign. and date");
}

#[test]
fn test_sheared_line_reading_up_a_flipped_page_keeps_its_order() {
    // An oblique face's text matrix carries a shear across the line.
    let pdf = page(FLIPPED, |o| format!("0 -41 -41 -14.924 150 {:.3}", 3000.0 - o));
    assert_eq!(text(pdf), "Sign. and date");
}

#[test]
fn test_line_reading_down_an_upright_page_keeps_its_order() {
    // The same line with no flip, which already read correctly.
    let pdf = page("", |o| format!("0 -10 10 0 100 {:.3}", 700.0 - o / 4.1));
    assert_eq!(text(pdf), "Sign. and date");
}
