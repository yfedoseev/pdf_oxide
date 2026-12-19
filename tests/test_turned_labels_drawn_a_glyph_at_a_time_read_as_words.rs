//! Turned labels whose producer gives every glyph a text object of its own are
//! read as the words they spell, not as a scatter of single letters.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Helvetica advances, thousandths of an em.
fn width(c: char) -> f32 {
    match c {
        'S' => 667.0,
        'e' | 'p' | 'O' | 'c' | 't' | '0' | '1' | '2' | '3' => 556.0,
        ' ' => 278.0,
        _ => 556.0,
    }
}

/// Each glyph of `text` as its own text object, the text matrix turned by
/// `matrix_deg`, the origins stepping along `line_deg` by each glyph's advance.
fn glyph_by_glyph(text: &str, x: f32, y: f32, line_deg: f32, matrix_deg: f32, size: f32) -> String {
    let (ls, lc) = line_deg.to_radians().sin_cos();
    let (ms, mc) = matrix_deg.to_radians().sin_cos();
    let mut at = 0.0;
    let mut out = String::new();
    for c in text.chars() {
        if c != ' ' {
            out.push_str(&format!(
                "BT /F1 {size} Tf {mc:.4} {ms:.4} {:.4} {mc:.4} {:.3} {:.3} Tm ({c}) Tj ET\n",
                -ms,
                x + at * lc,
                y + at * ls
            ));
        }
        at += width(c) * size / 1000.0;
    }
    out
}

fn text_of(content: &str) -> String {
    let doc = PdfDocument::from_bytes(one_page(content)).unwrap();
    doc.extract_text(0).unwrap()
}

#[test]
fn test_labels_turned_sixty_degrees_and_drawn_a_glyph_at_a_time_read_as_words() {
    let mut content = String::new();
    for (i, label) in ["Sep 10", "Oct 10", "Nov 10"].iter().enumerate() {
        content.push_str(&glyph_by_glyph(label, 100.0 + 40.0 * i as f32, 300.0, 60.0, 60.0, 8.0));
    }
    let text = text_of(&content);
    for label in ["Sep 10", "Oct 10", "Nov 10"] {
        assert!(text.contains(label), "{label:?} is read whole: {text:?}");
    }
}

#[test]
fn test_digits_stacked_down_the_page_with_a_slightly_turned_matrix_read_as_a_number() {
    let mut content = String::new();
    content.push_str(&glyph_by_glyph("320", 300.0, 500.0, -90.0, 6.5, 11.0));
    content.push_str(&glyph_by_glyph("251", 360.0, 500.0, -90.0, 6.5, 11.0));
    let text = text_of(&content);
    for number in ["320", "251"] {
        assert!(text.contains(number), "{number:?} is read whole: {text:?}");
    }
}

#[test]
fn test_upright_glyphs_drawn_a_glyph_at_a_time_keep_their_reading() {
    let content = glyph_by_glyph("Sep 10", 100.0, 300.0, 0.0, 0.0, 8.0);
    let text = text_of(&content);
    assert!(text.contains("Sep 10"), "{text:?}");
}
