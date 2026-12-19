//! Under Identity-H, CID 32 that a `/ToUnicode` leaves out is not read as a
//! space when its glyph draws ink.
//!
//! Input: a Type0 Identity-H font, CIDFontType2 with an embedded TrueType
//! subset of 34 glyphs, each a filled box with an advance (glyph 32
//! included), named with opaque names and with no `cmap` subtable. Its
//! `/ToUnicode` maps CIDs 1-4 to `s`, `u`, `e`, `r` and leaves CID 32 out.
//! The page shows CIDs 1, 2, 32, 32, 3, 4.
//!
//! Expected: no extracted character is a space; the two CID-32 glyphs are
//! U+FFFD, and the document reports the font's unmapped codes. ISO 32000-1:2008 §9.7.4.2 /
//! §9.10.2: under Identity-H a CID is a glyph index, and a `/ToUnicode` that
//! omits a code gives it no Unicode value. CID 32 is glyph 32 of a subset, an
//! arbitrary glyph; it is a space only if the glyph is blank and advances.
//! Emitting U+0020 for it splits a word, silently.
//!
//! The same font with glyph 32 blank — no outline, an advance — reads CID 32
//! as the space it is.

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;
use truetype::Glyph;

const GLYPHS: u16 = 34;

/// The subset, with glyph 32's box `glyph_32_ink` units wide (0 draws
/// nothing).
fn program(glyph_32_ink: i16) -> Vec<u8> {
    let glyphs: Vec<Glyph> = (0..GLYPHS)
        .map(|gid| {
            if gid == 0 {
                Glyph {
                    name: ".notdef",
                    ink: 0,
                }
            } else {
                // Opaque names: no glyph list, `uni`, or glyph-index form.
                let name: &'static str = Box::leak(format!("cust{gid}").into_boxed_str());
                let ink = if gid == 32 { glyph_32_ink } else { 400 };
                Glyph { name, ink }
            }
        })
        .collect();
    truetype::font(&glyphs, &[])
}

fn page(font_program: &[u8]) -> Vec<u8> {
    let content = "BT /F1 24 Tf 72 700 Td <000100020020002000030004> Tj ET";
    let tounicode = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                     /CMapName /Sample-UCS def\n/CMapType 2 def\n\
                     1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                     4 beginbfchar\n<0001> <0073>\n<0002> <0075>\n<0003> <0065>\n\
                     <0004> <0072>\nendbfchar\n\
                     endcmap CMapName currentdict /CMap defineresource pop end end";
    let stream = |data: &[u8]| {
        let mut s = format!("<< /Length {} >>\nstream\n", data.len()).into_bytes();
        s.extend_from_slice(data);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream(content.as_bytes()),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Sample /Encoding /Identity-H \
          /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Sample \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /FontDescriptor 7 0 R /DW 600 /CIDToGIDMap /Identity >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+Sample /Flags 4 \
          /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 9 0 R >>"
            .to_vec(),
        stream(tounicode.as_bytes()),
        stream(font_program),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

#[test]
fn test_an_inked_cid_32_left_out_of_the_tounicode_is_no_space() {
    let doc = PdfDocument::from_bytes(page(&program(400))).expect("parse");
    let chars: String = doc
        .extract_chars(0)
        .expect("chars")
        .iter()
        .map(|c| c.char)
        .collect();
    for mapped in ['s', 'u', 'e', 'r'] {
        assert!(chars.contains(mapped), "{mapped:?} is in the ToUnicode; got {chars:?}");
    }
    assert!(
        !chars.contains(' '),
        "glyph 32 draws ink and the ToUnicode does not map CID 32, so it has no \
         Unicode value; reading it as U+0020 splits the word. Got {chars:?}"
    );
    assert_eq!(
        chars, "su\u{FFFD}\u{FFFD}er",
        "each code with no Unicode value is one U+FFFD in its place"
    );
    // A U+FFFD in the text is reported, not left for the reader to find.
    let unmapped: Vec<String> = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.category == WarningCategory::ToUnicodeMissing)
        .map(|w| w.message.clone())
        .collect();
    assert!(
        unmapped
            .iter()
            .any(|m| m.contains("ABCDEF+Sample") && m.contains("U+FFFD")),
        "the font's unmapped codes are reported: {unmapped:?}"
    );
}

#[test]
fn test_a_blank_cid_32_left_out_of_the_tounicode_is_a_space() {
    let doc = PdfDocument::from_bytes(page(&program(0))).expect("parse");
    let chars: String = doc
        .extract_chars(0)
        .expect("chars")
        .iter()
        .map(|c| c.char)
        .collect();
    assert_eq!(
        chars, "su  er",
        "glyph 32 has no outline and advances: a space by construction. Got {chars:?}"
    );
    assert!(
        !doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("U+FFFD")),
        "every code has a value; none is reported unmapped"
    );
}
