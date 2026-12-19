//! The standard 14 Symbol and ZapfDingbats fonts advance by their own glyph
//! widths when the font dictionary gives none.
//!
//! ISO 32000-1:2008 §9.6.2.2: for the standard 14 fonts a conforming reader
//! supplies the font metrics, so `/Widths` may be omitted. The built-in
//! metrics covered Times, Helvetica and Courier; a Symbol or ZapfDingbats
//! font without `/Widths` advanced every glyph by a default width. The
//! values here are those of Adobe's Core 14 metrics: Symbol `alpha` 631 and
//! `beta` 549, ZapfDingbats `a1` 974 and `a2` 961.

use pdf_oxide::PdfDocument;

fn page(base_font: &str, shown: &str) -> Vec<u8> {
    let content = format!("BT /F1 10 Tf 72 700 Td ({shown}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} >>"),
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

fn advances(base_font: &str, shown: &str) -> Vec<f32> {
    let chars = PdfDocument::from_bytes(page(base_font, shown))
        .unwrap()
        .extract_chars(0)
        .unwrap();
    chars
        .windows(2)
        .map(|w| w[1].origin_x - w[0].origin_x)
        .collect()
}

#[test]
fn test_symbol_glyphs_advance_by_their_own_widths() {
    // Symbol's built-in encoding: `a` is alpha, `b` beta.
    let a = advances("Symbol", "aba");
    assert_eq!(a.len(), 2, "{a:?}");
    assert!((a[0] - 6.31).abs() < 0.05, "alpha is 631/1000 em: {a:?}");
    assert!((a[1] - 5.49).abs() < 0.05, "beta is 549/1000 em: {a:?}");
}

#[test]
fn test_zapf_dingbats_glyphs_advance_by_their_own_widths() {
    // ZapfDingbats' built-in encoding: `!` is a1, `"` is a2.
    let a = advances("ZapfDingbats", "!\"!");
    assert_eq!(a.len(), 2, "{a:?}");
    assert!((a[0] - 9.74).abs() < 0.05, "a1 is 974/1000 em: {a:?}");
    assert!((a[1] - 9.61).abs() < 0.05, "a2 is 961/1000 em: {a:?}");
}

#[test]
fn test_helvetica_still_advances_by_its_widths() {
    // The control: Helvetica `A` is 667, `B` 667.
    let a = advances("Helvetica", "ABA");
    assert!((a[0] - 6.67).abs() < 0.05, "{a:?}");
}
