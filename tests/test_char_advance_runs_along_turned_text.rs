//! A character's advance is the distance to the next origin along the writing
//! direction (ISO 32000-1 §9.4.4), whichever way the text is turned.

mod common;
use common::raw_pdf::{one_page, HELVETICA};
use pdf_oxide::layout::TextChar;
use pdf_oxide::PdfDocument;

fn chars(content: &str) -> Vec<TextChar> {
    let pdf = one_page("/Resources << /Font << /F1 5 0 R >> >>", content, HELVETICA, Vec::new());
    PdfDocument::from_bytes(pdf)
        .expect("opens")
        .extract_chars(0)
        .expect("reads")
}

fn turned(degrees: f32, scale: f32, shown: &str) -> Vec<TextChar> {
    let (s, c) = (degrees.to_radians().sin() * scale, degrees.to_radians().cos() * scale);
    chars(&format!(
        "BT /F1 {:.5} Tf {c:.5} {s:.5} {:.5} {c:.5} 300 400 Tm {shown} ET",
        12.0 / scale,
        -s
    ))
}

fn char_of(chars: &[TextChar], wanted: char) -> TextChar {
    chars
        .iter()
        .find(|c| c.char == wanted)
        .expect("shown")
        .clone()
}

#[test]
fn test_the_advance_is_the_distance_between_origins_at_every_angle() {
    for degrees in [0.0, 30.0, 90.0, 135.0, 180.0, 270.0] {
        let shown = turned(degrees, 1.0, "(Wo) Tj");
        let (w, o) = (char_of(&shown, 'W'), char_of(&shown, 'o'));
        let distance = (o.origin_x - w.origin_x).hypot(o.origin_y - w.origin_y);
        assert!((distance - 11.328).abs() < 0.01, "{degrees}: {distance}");
        assert!((w.advance_width - distance).abs() < 0.01, "{degrees}: {}", w.advance_width);
        assert!(
            (w.rendered_advance - distance).abs() < 0.01,
            "{degrees}: {}",
            w.rendered_advance
        );
    }
}

#[test]
fn test_character_spacing_counts_in_the_rendered_advance_alone() {
    for degrees in [0.0, 90.0] {
        let w = char_of(&turned(degrees, 1.0, "3 Tc (Wo) Tj"), 'W');
        assert!((w.rendered_advance - w.advance_width - 3.0).abs() < 0.01, "{degrees}");
    }
}

#[test]
fn test_a_word_gap_made_by_an_offset_is_measured_on_the_page() {
    // 500 thousandths of a 12-point em, whether the size stands in `Tf` or
    // in the text matrix, and whichever way the line runs.
    for (degrees, scale) in [(0.0, 1.0), (0.0, 12.0), (90.0, 12.0)] {
        let gap = char_of(&turned(degrees, scale, "[(W) -500 (o)] TJ"), ' ');
        assert!((gap.rendered_advance - 6.0).abs() < 0.01, "{degrees} {scale}: {gap:?}");
    }
}

#[test]
fn test_vertical_writing_advances_a_positive_distance_down_the_page() {
    let font = "<< /Type /Font /Subtype /Type0 /BaseFont /Song /Encoding /UniGB-UTF16-V \
                /DescendantFonts [<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Song \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 4 >> \
                /DW2 [880 -500] >>] >>";
    let pdf = one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        "BT /F1 20 Tf 300 400 Td <4E004E8C> Tj ET",
        font,
        Vec::new(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let shown = doc.extract_chars(0).unwrap();
    assert_eq!(shown.len(), 2, "{shown:?}");
    assert!((shown[0].origin_y - shown[1].origin_y - 10.0).abs() < 0.01);
    assert!((shown[0].advance_width - 10.0).abs() < 0.01, "{}", shown[0].advance_width);
    assert!((shown[0].rendered_advance - 10.0).abs() < 0.01, "{}", shown[0].rendered_advance);
}
