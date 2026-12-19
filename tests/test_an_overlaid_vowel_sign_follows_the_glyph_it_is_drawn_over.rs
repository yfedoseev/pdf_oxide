//! A Bengali vowel sign a producer draws as its own zero-advance show,
//! over the last glyph of a word that includes a conjunct glyph read as
//! several characters, follows that last glyph in the text — not a
//! character inside the conjunct.
//!
//! Input: a Type0 Identity-H font whose /ToUnicode reads glyph 4 as the
//! three characters of a conjunct (consonant, virama, consonant). The page
//! first shows the sign (glyph 7, no advance) at the right end of the word's
//! last glyph, then the word `ক খ দ্ধ য` (glyphs 1, 2, 4, 5) and, after it,
//! a separate glyph `গ` (6). Invented text.
//!
//! Expected: `…দ্ধযুগ` — the sign after `য`, the glyph it is drawn on.

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::PdfDocument;
use truetype::Glyph;

/// Glyph advances in font units, glyphs 0-7.
const ADVANCES: [u16; 8] = [0, 682, 606, 0, 638, 505, 553, 0];

fn page() -> Vec<u8> {
    let names = [".notdef", "g1", "g2", "g3", "g4", "g5", "g6", "g7"];
    let glyphs: Vec<Glyph> = names
        .iter()
        .zip(ADVANCES)
        .map(|(&name, w)| Glyph {
            name,
            ink: w.max(1) as i16,
        })
        .collect();
    let program = truetype::font(&glyphs, &[]);
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /Test-UCS def /CMapType 2 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         6 beginbfchar <0001> <0995> <0002> <0996> <0004> <09A609CD09A7> \
         <0005> <09AF> <0006> <0997> <0007> <09C1> endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end";
    // 12 pt: the word starts at 100; য ends at 100 + 12 * (682 + 606 + 638
    // + 505) / 1000 = 129.172; the sign is drawn 0.5 pt before that.
    let word_end: f32 = 100.0 + 12.0 * 2431.0 / 1000.0;
    let content = format!(
        "BT /F1 12 Tf {:.3} 700 Td <0007> Tj ET\n\
         BT /F1 12 Tf 100 700 Td <0001000200040005> Tj ET\n\
         BT /F1 12 Tf {:.3} 700 Td <0006> Tj ET",
        word_end - 0.5,
        word_end + 0.4
    );
    let widths: String = ADVANCES.iter().map(|w| format!("{w} ")).collect();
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
          /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>"
            .to_vec(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Sample \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 7 0 R /W [0 [{widths}]] /CIDToGIDMap /Identity >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+Sample /Flags 4 \
          /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>"
            .to_vec(),
        stream(&program),
        stream(cmap.as_bytes()),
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
fn test_an_overlaid_vowel_sign_follows_the_last_glyph_after_a_conjunct() {
    let text = PdfDocument::from_bytes(page())
        .expect("parse")
        .extract_text(0)
        .expect("extract");
    assert!(
        text.contains("\u{09A6}\u{09CD}\u{09A7}\u{09AF}\u{09C1}\u{0997}"),
        "the sign follows the glyph it is drawn on: {text:?}"
    );
}
