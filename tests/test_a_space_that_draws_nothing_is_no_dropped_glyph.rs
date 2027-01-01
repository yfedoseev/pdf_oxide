//! A space has an advance and no outline (ISO 32000-1:2008 §9.4.4 moves the
//! pen by it all the same). The page it is on is drawn right, and rendering
//! it reported the space as a glyph that painted nothing, once for each font
//! of each page.
#![cfg(feature = "rendering")]

mod common;

#[path = "common/truetype.rs"]
mod truetype;

use common::raw_pdf::{one_page, stream_body};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{PageRenderer, RenderOptions};
use pdf_oxide::PdfDocument;
use truetype::Glyph;

/// The notices of rendering the codes `shown` in a font whose glyph 1 is
/// blank and reads as `text` (UTF-16BE, in hexadecimal), and whose glyph 2 is
/// a box that reads as `A`.
fn dropped_glyphs(text: &str, shown: &str) -> Vec<String> {
    let glyph = |name, ink| Glyph { name, ink };
    let program = truetype::font(&[glyph(".notdef", 0), glyph("c1", 0), glyph("c2", 400)], &[]);
    let to_unicode = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n/CMapName /X def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         2 beginbfchar\n<0001> <{text}>\n<0002> <0041>\nendbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    );
    let pdf = one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        &format!("BT /F1 24 Tf 72 700 Td <{shown}> Tj ET"),
        "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Box /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>",
        vec![
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Box \
              /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
              /FontDescriptor 7 0 R /DW 1000 /CIDToGIDMap /Identity >>"
                .to_vec(),
            b"<< /Type /FontDescriptor /FontName /ABCDEF+Box /Flags 4 \
              /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
              /CapHeight 700 /StemV 80 /FontFile2 9 0 R >>"
                .to_vec(),
            stream_body("", to_unicode.as_bytes()),
            stream_body("", &program),
        ],
    );
    let document = PdfDocument::from_bytes(pdf).unwrap();
    PageRenderer::new(RenderOptions::default())
        .render_page(&document, 0)
        .unwrap();
    document
        .take_structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::GlyphDropped)
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_a_blank_space_between_letters_is_not_reported() {
    for space in ["0020", "00A0", "3000"] {
        assert_eq!(dropped_glyphs(space, "000200010002"), Vec::<String>::new(), "U+{space}");
    }
}

/// A letter whose glyph is blank is a gap where the text has a letter.
#[test]
fn test_a_blank_letter_is_reported() {
    assert_eq!(
        dropped_glyphs("0042", "000200010002"),
        ["font 'ABCDEF+Box' painted nothing for 1 glyph(s) while advancing the cursor; first was \
          code 0x1 (glyph 1): no outline. The page renders with a gap that reads as whitespace \
          downstream."]
    );
}
