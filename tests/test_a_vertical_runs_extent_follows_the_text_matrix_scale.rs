//! A column of vertical writing set one glyph to a `Tm` is one run, and the run's
//! box is as tall as the glyphs it holds, whatever scale the text matrix and the
//! font size share between them (ISO 32000-1 §9.4.4, §9.7.4.3).

mod common;

use common::scripts::type0_page_from_stream;
use pdf_oxide::PdfDocument;

/// Three glyphs, 12 user-space units apart, in a vertical font of `size` under a
/// matrix scaled by `scale`; `size * scale` is 12.
fn column(size: f32, scale: f32) -> Vec<u8> {
    let mut s = format!("BT /F1 {size} Tf\n");
    for (i, g) in ["一", "二", "三"].iter().enumerate() {
        s.push_str(&format!(
            "{scale} 0 0 {scale} 300 {} Tm \u{27E8}{g}\u{27E9} Tj\n",
            700 - 12 * i
        ));
    }
    s.push_str("ET\n");
    type0_page_from_stream(&s, true)
}

fn height_of_column(size: f32, scale: f32) -> (usize, f32) {
    let doc = PdfDocument::from_bytes(column(size, scale)).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let s = spans
        .iter()
        .find(|s| s.text.contains('一'))
        .expect("the column");
    (s.text.chars().count(), s.bbox.height)
}

#[test]
fn test_a_column_under_a_doubled_matrix_is_as_tall_as_its_glyphs() {
    let (glyphs, height) = height_of_column(6.0, 2.0);
    assert_eq!(glyphs, 3);
    assert!((height - 36.0).abs() < 2.0, "three glyphs of 12 units: {height}");
}

#[test]
fn test_a_column_under_a_halved_matrix_is_as_tall_as_its_glyphs() {
    let (glyphs, height) = height_of_column(24.0, 0.5);
    assert_eq!(glyphs, 3);
    assert!((height - 36.0).abs() < 2.0, "three glyphs of 12 units: {height}");
}

#[test]
fn test_a_column_under_an_identity_matrix_is_as_tall_as_its_glyphs() {
    let (glyphs, height) = height_of_column(12.0, 1.0);
    assert_eq!(glyphs, 3);
    assert!((height - 36.0).abs() < 2.0, "three glyphs of 12 units: {height}");
}
