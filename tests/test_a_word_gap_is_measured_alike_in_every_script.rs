//! A gap between two runs is a word gap or not by its width, in every
//! script, and never inside a syllable.
//!
//! Two runs of ideographs took no space however far apart they were set,
//! so a line whose second token stood a cell and a half away (a tab, a
//! cell of a table on one baseline) came out as one token. Two runs of
//! Devanagari took no space either, so an untagged line whose words were
//! set apart by a TJ adjustment, with no space glyph drawn, came out as one
//! word. Between words those gaps are separations; inside a syllable —
//! a vowel sign drawn with its own advance after its consonant — a gap is
//! not, in any script.
//! Expected: the ideograph runs and the Devanagari words come out as two
//! tokens each; the consonant and its vowel sign as one.

use pdf_oxide::PdfDocument;

/// A ToUnicode CMap mapping each two-byte code to the code point of the same
/// value, one range per block of 256 codes (a range's codes differ only in
/// their last byte).
fn to_unicode() -> String {
    let highs: Vec<u32> = [0x09..=0x09, 0x4E..=0x7F].into_iter().flatten().collect();
    let ranges: String = highs
        .iter()
        .map(|h| format!("<{h:02X}00> <{h:02X}FF> <{h:02X}00>\n"))
        .collect();
    format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {} beginbfrange\n{ranges}endbfrange\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        highs.len()
    )
}

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthWide /Encoding /Identity-H \
         /DescendantFonts [7 0 R] /ToUnicode 6 0 R >>"
            .to_string(),
        {
            let cmap = to_unicode();
            format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len())
        },
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthWide \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 1000 /W [2325 2361 600 2366 2380 300] \
         /CIDToGIDMap /Identity >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthWide /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn text(content: &str) -> String {
    PdfDocument::from_bytes(page(content))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// Two runs of two ideographs at 12 pt, the second a cell and a half after
/// the first ends.
#[test]
fn test_two_ideograph_runs_a_cell_and_a_half_apart_are_two_tokens() {
    let out =
        text("BT /F1 12 Tf 72 700 Td <4E2D6587> Tj ET\nBT /F1 12 Tf 114 700 Td <65875B57> Tj ET\n");
    assert!(out.contains("中文 文字"), "{out:?}");
}

/// Two words of Devanagari consonants at 12 pt, the second moved on by a
/// TJ adjustment of half an em with no space glyph drawn.
#[test]
fn test_devanagari_words_set_apart_by_an_adjustment_are_two_words() {
    // कम नय: KA MA, then NA YA.
    let out = text("BT /F1 12 Tf 72 700 Td [<0915092E> -500 <0928092F>] TJ ET\n");
    assert!(out.contains("\u{0915}\u{092E} \u{0928}\u{092F}"), "{out:?}");
}

/// A consonant, then its (post-base) vowel sign drawn with its own advance
/// 0.7 em later, then the next consonant: one word.
#[test]
fn test_a_vowel_sign_set_apart_from_its_consonant_stays_in_the_word() {
    // का न: KA, AA sign 0.7 em on, NA.
    let out = text("BT /F1 12 Tf 72 700 Td [<0915> -700 <093E0928>] TJ ET\n");
    assert!(out.contains("\u{0915}\u{093E}\u{0928}"), "{out:?}");
}
