//! A simple font with an embedded CFF program (ISO 32000-1:2008 §9.9,
//! `/FontFile3 /Subtype /Type1C`) maps its codes to glyphs through the
//! program's charset and the font's encoding. The text reads a code through
//! its ToUnicode CMap or its encoding (§9.10.2); the code-to-glyph map is a
//! fallback for codes those leave without a sensible character, and is built
//! only when such a code is read.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// A bare CFF font program: the `CFF ` table of the tracked OpenType fixture.
fn cff_program() -> Vec<u8> {
    let otf = include_bytes!("fixtures/fonts/StandardSymbolsPS.otf");
    otf[188..188 + 19_436].to_vec()
}

const FONTS: u32 = 20;

/// One page drawing a word in each of `FONTS` embedded Type1C fonts whose
/// codes the WinAnsi encoding maps to letters.
fn page_of_cff_fonts() -> Vec<u8> {
    let program = cff_program();
    assert_eq!(&program[..3], &[1, 0, 4], "a CFF header");
    let first = 10u32;
    let names: String = (0..FONTS)
        .map(|i| format!("/F{i} {} 0 R ", first + 3 * i))
        .collect();
    let content: String = (0..FONTS)
        .map(|i| format!("BT /F{i} 12 Tf 72 {} Td (word{i}) Tj ET\n", 740 - 20 * i))
        .collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << {names}>> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
    ];
    for i in 0..FONTS {
        let id = first + 3 * i;
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /Cff{i} /FirstChar 32 /LastChar 126 \
                 /Widths [{}] /Encoding /WinAnsiEncoding /FontDescriptor {} 0 R >>",
                "500 ".repeat(95),
                id + 1
            )
            .into_bytes(),
        ));
        objects.push((
            id + 1,
            0,
            format!(
                "<< /Type /FontDescriptor /FontName /Cff{i} /Flags 32 /FontBBox [0 0 1000 1000] \
                 /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 \
                 /FontFile3 {} 0 R >>",
                id + 2
            )
            .into_bytes(),
        ));
        objects.push((id + 2, 0, common::stream_body("/Subtype /Type1C", &program)));
    }
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_a_page_of_cff_fonts_reads_its_text_without_building_their_glyph_maps() {
    let doc = PdfDocument::from_bytes(page_of_cff_fonts()).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    for i in 0..FONTS {
        assert!(text.contains(&format!("word{i}")), "font {i}'s word is read: {text:?}");
    }
    assert_eq!(
        pdf_oxide::work::count(pdf_oxide::work::Work::CffGidMapBuilds),
        0,
        "CFF glyph maps built for a page whose codes all read through their encoding"
    );
}
