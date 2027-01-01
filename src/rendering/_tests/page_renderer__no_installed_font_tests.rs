//! A page whose fonts are neither embedded nor installed (ISO 32000-1:2008 §9.6.2.2: the
//! standard 14 fonts or suitable substitutes for them shall be available to the reader).

use super::tests::assemble_pdf;
use super::*;
use crate::rendering::text_rasterizer::add_stand_ins;

/// The page that shows `text` at (10, 10) in 100-point `font`, on a host with the fonts of `db`.
fn drawn(db: fontdb::Database, font: &str, text: &str) -> RenderedImage {
    let content = format!("BT /F1 100 Tf 10 10 Td ({text}) Tj ET");
    let doc = PdfDocument::from_bytes(assemble_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R /Resources << \
             /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /{font} >> >> >> >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ]))
    .unwrap();
    let mut renderer = PageRenderer::new(RenderOptions::with_dpi(72).as_raw());
    renderer.text_rasterizer = TextRasterizer::with_fontdb(Arc::new(db));
    renderer.render_page(&doc, 0).unwrap()
}

/// A host with no fonts.
fn bare() -> fontdb::Database {
    let mut db = fontdb::Database::new();
    add_stand_ins(&mut db);
    db
}

/// The first and last column of each stretch of ink in the row 20 points over the baseline.
fn strokes(image: &RenderedImage) -> Vec<(usize, usize)> {
    let row = image.width as usize * 70;
    let mut strokes: Vec<(usize, usize)> = Vec::new();
    for x in (0..image.width as usize).filter(|x| image.data[(row + x) * 4] < 128) {
        match strokes.last_mut() {
            Some((_, last)) if *last + 1 == x => *last = x,
            _ => strokes.push((x, x)),
        }
    }
    strokes
}

/// `H` is two stems, not a box, and `i` stands where Helvetica's widths put it.
#[test]
fn test_text_is_drawn_as_letters() {
    assert_eq!(strokes(&drawn(bare(), "Helvetica", "Hi")), [(19, 28), (63, 72), (90, 96)]);
    assert_eq!(strokes(&drawn(bare(), "Helvetica-Bold", "Hi")), [(18, 33), (58, 73), (89, 102)]);
}

/// The other families too, and Symbol by the characters its codes stand for: code 76 is lambda.
#[test]
fn test_each_family_is_drawn_as_letters() {
    assert_eq!(strokes(&drawn(bare(), "Times-Roman", "H")), [(19, 28), (63, 72)]);
    assert_eq!(strokes(&drawn(bare(), "Symbol", "L")), [(18, 27), (60, 69)]);
}

/// `m` is wider in the built-in font than a letter of Courier: it is drawn as wide as that.
#[test]
fn test_a_letter_is_no_wider_than_the_document_says() {
    assert_eq!(
        strokes(&drawn(bare(), "Courier", "mm")),
        [
            (15, 20),
            (37, 42),
            (59, 64),
            (75, 80),
            (97, 102),
            (119, 124)
        ]
    );
}

/// The built-in font is asked for last.
#[test]
fn test_an_installed_font_is_drawn_first() {
    let with_an_installed_font = |mut db: fontdb::Database| {
        db.load_font_data(
            include_bytes!("../../../tests/fixtures/fonts/DejaVuSansMono.ttf").to_vec(),
        );
        db
    };
    let installed = drawn(with_an_installed_font(fontdb::Database::new()), "Helvetica", "m");
    assert!(installed.data != drawn(bare(), "Helvetica", "m").data);
    assert!(installed.data == drawn(with_an_installed_font(bare()), "Helvetica", "m").data);
}
