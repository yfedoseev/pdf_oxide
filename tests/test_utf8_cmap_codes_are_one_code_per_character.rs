//! Text under a UTF-8 CMap is one code, and one width, per character.
//!
//! ISO 32000-1:2008 §9.7.6.2: a CMap's codespace ranges decide how many
//! bytes each code takes, and every reader of a show string has to segment
//! it the same way. A Type 0 font whose embedded CMap takes UTF-8 sequences
//! — one byte for ASCII, two for Cyrillic — had its text decoded by lead
//! byte but its widths taken one byte at a time, so `Лит.` carried seven
//! widths for four characters and, once `/W` was looked up by CID,
//! each byte fragment took an unrelated width and the drawing frame's labels
//! assembled one word per line.
//!
//! The fixture is built in code: a CMap stream mapping `<20>`–`<7E>` to CIDs
//! 1–95 and the two-byte Cyrillic range `<D080>`–`<D0BF>` to CIDs 100–163,
//! `/W` giving the Cyrillic CIDs 700 and ASCII 400, `Лит.` shown at 20 pt.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let cmap = "%!PS-Adobe-3.0 Resource-CMap\n\
        /CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        /CIDSystemInfo << /Registry (Adobe) /Ordering (Test1) /Supplement 0 >> def\n\
        /CMapName /Test-UTF8-H def\n/CMapType 1 def\n\
        2 begincodespacerange\n<20> <7e>\n<d080> <d0bf>\nendcodespacerange\n\
        2 begincidrange\n<20> <7e> 1\n<d080> <d0bf> 100\nendcidrange\n\
        endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";
    // Л = D0 9B, и = D0 B8, т = D1 82 is outside the range, so use Лии.
    let content = "BT /Fz 20 Tf 10 30 Td <D09BD0B8D0B82E> Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /Fz 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /TestSans /Encoding 8 0 R \
         /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestSans \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Test1) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 1000 /W [1 95 400 100 163 700] >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /TestSans /Flags 32 /FontBBox [0 -200 1000 900] \
         /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!("<< /Type /CMap /CMapName /Test-UTF8-H /CIDSystemInfo << /Registry (Adobe) /Ordering (Test1) /Supplement 0 >> /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        {
            // The ToUnicode's codespace declares only the one-byte range —
            // the shape of the reporting document's — so nothing reads the
            // font as "all two-byte"; its two-byte mappings still resolve.
            let tu = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                1 begincodespacerange\n<20> <7e>\nendcodespacerange\n\
                1 beginbfrange\n<20> <7e> <0020>\nendbfrange\n\
                1 beginbfrange\n<d080> <d0bf> <0400>\nendbfrange\n\
                endcmap\nend\nend\n";
            format!("<< /Length {} >>\nstream\n{tu}\nendstream", tu.len())
        },
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_each_utf8_code_is_one_character_with_its_own_width() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let boxes: Vec<(char, f32, f32)> = chars
        .iter()
        .map(|c| (c.char, c.bbox.x, c.bbox.width))
        .collect();
    assert_eq!(boxes.len(), 4, "four codes, four characters: {boxes:?}");
    // Cyrillic CIDs are 700 wide (14 pt at 20 pt), the full stop 400 (8 pt),
    // laid end to end from x = 10.
    let near = |a: f32, b: f32| (a - b).abs() < 1.5;
    assert!(near(boxes[0].1, 10.0) && near(boxes[0].2, 14.0), "{boxes:?}");
    assert!(near(boxes[1].1, 24.0) && near(boxes[1].2, 14.0), "{boxes:?}");
    assert!(near(boxes[2].1, 38.0) && near(boxes[2].2, 14.0), "{boxes:?}");
    assert!(near(boxes[3].1, 52.0) && near(boxes[3].2, 8.0), "{boxes:?}");
}

#[test]
fn test_the_text_extracts_on_one_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(text.trim(), "Лии.", "{text:?}");
}
