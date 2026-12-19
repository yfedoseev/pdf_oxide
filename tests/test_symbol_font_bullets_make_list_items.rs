//! A bullet drawn from a Symbol or Wingdings font marks a list item.
//!
//! Symbol fonts with a Microsoft symbol cmap (3,0) map each byte `xx` to the
//! private-use code point U+F0xx, and a ToUnicode CMap written from them gives
//! the bullet as that code: Symbol's bullet is U+F0B7, Wingdings' ■, ● and ▪
//! are U+F06E, U+F06C and U+F0A7. Only the standard Unicode bullets were
//! recognised, so a list drawn with these lost its markers and its items ran
//! into one paragraph.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page with a heading and three items, each a one-glyph bullet run in a
/// Type0 symbol font whose ToUnicode gives `bullet`, then the item's text in
/// Helvetica, 14.5 pt apart.
fn page(bullet: u32, font: &str) -> Vec<u8> {
    let items = [
        "Contactless transmission of data",
        "Operating frequency of 13.56 MHz",
        "Data integrity of 16-bit CRC",
    ];
    let mut content = String::from("BT /F1 12 Tf 50 720 Td (2. Features and benefits) Tj ET\n");
    for (i, item) in items.iter().enumerate() {
        let y = 690.0 - 14.5 * i as f32;
        content.push_str(&format!(
            "BT /F2 10 Tf 150 {y} Td <0001> Tj /F1 10 Tf 15 0 Td ({item}) Tj ET\n"
        ));
    }
    content.push_str("BT /F1 10 Tf 50 600 Td (A closing paragraph follows the list.) Tj ET");
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
         /CMapName /Adobe-Identity-UCS def /CMapType 2 def \
         1 begincodespacerange <0000> <FFFF> endcodespacerange \
         1 beginbfchar <0001> <{bullet:04X}> endbfchar endcmap \
         CMapName currentdict /CMap defineresource pop end end"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /{font} /Encoding /Identity-H \
             /DescendantFonts [7 0 R] /ToUnicode 9 0 R >>"
        ),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthDings \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 750 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthDings /Flags 4 /FontBBox [0 -200 1000 800] \
         /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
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

fn assert_list(bullet: u32, font: &str) {
    let doc = PdfDocument::from_bytes(page(bullet, font)).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for item in [
        "Contactless transmission of data",
        "Operating frequency of 13.56 MHz",
        "Data integrity of 16-bit CRC",
    ] {
        assert!(
            md.lines().any(|l| l.trim() == format!("- {item}")),
            "U+{bullet:04X}: `- {item}` is a list item:\n{md}"
        );
    }
    assert!(
        !md.contains(char::from_u32(bullet).unwrap()),
        "the marker glyph is not text:\n{md}"
    );
}

#[test]
fn test_symbol_bullet_marks_list_items() {
    assert_list(0xF0B7, "ABCDEF+SymbolMT");
}

#[test]
fn test_wingdings_square_marks_list_items() {
    assert_list(0xF06E, "ABCDEF+Wingdings-Regular");
}

#[test]
fn test_wingdings_round_bullet_marks_list_items() {
    assert_list(0xF06C, "ABCDEF+Wingdings-Regular");
}

#[test]
fn test_a_symbol_font_letter_is_not_a_bullet() {
    // U+F06C is Wingdings' bullet but the Symbol font's lambda: drawn from
    // Symbol, it is a letter and the lines are not list items.
    let doc = PdfDocument::from_bytes(page(0xF06C, "ABCDEF+SymbolMT")).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.trim_start().starts_with("- ")), "{md}");
}

/// A page that draws only two Symbol bullets, their items not drawn as text.
fn bullets_only() -> Vec<u8> {
    let content = "BT /F2 10 Tf 150 690 Td <0001> Tj ET\nBT /F2 10 Tf 150 660 Td <0001> Tj ET";
    let page = String::from_utf8(page(0xF0B7, "ABCDEF+SymbolMT")).unwrap();
    // Swap in the bullets-only content, keeping every other object.
    let start = page.find("4 0 obj\n").unwrap();
    let end = start + page[start..].find("endobj\n").unwrap() + "endobj\n".len();
    let rebuilt = format!(
        "{}4 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n{}",
        &page[..start],
        content.len(),
        &page[end..]
    );
    rebuilt.into_bytes()
}

#[test]
fn test_a_bullet_with_no_item_text_writes_no_list_item() {
    // The xref offsets shift with the new content; the parser rebuilds them.
    let doc = PdfDocument::from_bytes(bullets_only()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.trim() == "-"), "no empty list item:\n{md:?}");
    assert!(!md.contains("```"), "no empty code block:\n{md:?}");
}

/// A page whose bullets are drawn much larger than their items, their
/// baselines several points below the text's (as a 29 pt bullet beside
/// 10 pt text sits), each followed by its item on the same line.
fn large_bullets() -> Vec<u8> {
    let items = [
        "Massive detector paradigms",
        "Technical efforts",
        "Open-source training code",
    ];
    let mut content = String::new();
    for (i, item) in items.iter().enumerate() {
        let y = 690.0 - 30.0 * i as f32;
        content.push_str(&format!(
            "BT /F1 29 Tf 140 {} Td (\\225) Tj ET\nBT /F1 10 Tf 160 {y} Td ({item}) Tj ET\n",
            y - 7.0
        ));
    }
    let page = String::from_utf8(page(0xF0B7, "ABCDEF+SymbolMT")).unwrap();
    let start = page.find("4 0 obj\n").unwrap();
    let end = start + page[start..].find("endobj\n").unwrap() + "endobj\n".len();
    format!(
        "{}4 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n{}",
        &page[..start],
        content.len(),
        &page[end..]
    )
    .into_bytes()
}

#[test]
fn test_items_beside_large_bullets_stay_list_items() {
    let doc = PdfDocument::from_bytes(large_bullets()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for item in [
        "Massive detector paradigms",
        "Technical efforts",
        "Open-source training code",
    ] {
        assert!(md.lines().any(|l| l.trim() == format!("- {item}")), "`- {item}`:\n{md}");
    }
}
