//! Characters and words drawn with a quarter-turned text matrix get boxes
//! that cover their glyphs in page space.
//!
//! ISO 32000-1:2008 §9.4.4: a glyph's displacement runs along the writing
//! direction the text matrix sets, so at ±90° a glyph's advance runs along
//! the page's y axis and its height along x. Each character's box took the
//! advance from the matrix's horizontal component alone — zero at ±90° — and
//! its height as the font size up the page: a box of width 0 at the glyph's
//! origin. A rotated word took a horizontal box where nothing is drawn, so a
//! region over the drawn text found none of it.
//!
//! The page: `ACTIVE` upright at (72, 700), `CLOSED` at −90° from (200, 500)
//! and `ACTIVE` at +90° from (100, 400), Helvetica 12 pt.
//! Expected, with the library's convention (a box from the baseline up by the
//! font size, the advance along the baseline): `A` at +90° spans
//! [88, 400, 12, 8] and `C` at −90° [200, 491.34, 12, 8.66]; each rotated
//! word's box covers its characters; a region over the drawn text returns it.

use pdf_oxide::geometry::Rect;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 1 0 0 1 72 700 Tm (ACTIVE) Tj ET\n\
                   BT /F1 12 Tf 0 -1 1 0 200 500 Tm (CLOSED) Tj ET\n\
                   BT /F1 12 Tf 0 1 -1 0 100 400 Tm (ACTIVE) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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

fn near(r: &Rect, want: [f32; 4]) -> bool {
    [r.x, r.y, r.width, r.height]
        .iter()
        .zip(want)
        .all(|(g, w)| (g - w).abs() < 0.05)
}

#[test]
fn test_a_rotated_characters_box_covers_its_glyph() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let a_up = chars
        .iter()
        .find(|c| c.char == 'A' && (c.rotation_degrees - 90.0).abs() < 1.0)
        .expect("A at +90");
    assert!(near(&a_up.bbox, [88.0, 400.0, 12.0, 8.0]), "A at +90: {:?}", a_up.bbox);
    let c_down = chars
        .iter()
        .find(|c| c.char == 'C' && (c.rotation_degrees + 90.0).abs() < 1.0)
        .expect("C at -90");
    assert!(near(&c_down.bbox, [200.0, 491.34, 12.0, 8.66]), "C at -90: {:?}", c_down.bbox);
    // The upright word keeps its boxes.
    let a_upright = chars
        .iter()
        .find(|c| c.char == 'A' && c.rotation_degrees.abs() < 1.0)
        .unwrap();
    assert!(near(&a_upright.bbox, [72.0, 700.0, 8.0, 12.0]), "{:?}", a_upright.bbox);
}

#[test]
fn test_a_rotated_word_is_found_where_it_is_drawn() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let words = doc.extract_words(0).unwrap();
    let closed = words.iter().find(|w| w.text == "CLOSED").expect("CLOSED");
    // Drawn down the page from (200, 500): x 200..212, y 450.66..500.
    assert!(
        closed.bbox.x >= 199.0
            && closed.bbox.x + closed.bbox.width <= 213.0
            && closed.bbox.y <= 451.0
            && closed.bbox.y + closed.bbox.height >= 499.0,
        "CLOSED covers its glyphs: {:?}",
        closed.bbox
    );
    let region = Rect::new(195.0, 440.0, 25.0, 70.0);
    let in_region: String = doc
        .extract_chars(0)
        .unwrap()
        .iter()
        .filter(|c| {
            let b = &c.bbox;
            b.x < region.x + region.width
                && region.x < b.x + b.width
                && b.y < region.y + region.height
                && region.y < b.y + b.height
        })
        .map(|c| c.char)
        .collect();
    assert_eq!(in_region, "CLOSED", "a region over the drawn word finds it");
}

/// Upside down (180°) the advance runs leftward and the height downward:
/// the box lies left of and below the origin.
#[test]
fn test_an_upside_down_characters_box_lies_left_of_and_below_its_origin() {
    let content = "BT /F1 12 Tf -1 0 0 -1 300 300 Tm (A) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let a = doc
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .find(|c| c.char == 'A')
        .expect("A");
    assert!(near(&a.bbox, [292.0, 288.0, 8.0, 12.0]), "A at 180: {:?}", a.bbox);
}
