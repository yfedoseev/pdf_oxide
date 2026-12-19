//! A vowel sign drawn with its own advance stays in its word, whatever the
//! script.
//!
//! The rule that keeps a dependent vowel sign, virama or tone mark with its
//! syllable was written per script, for Devanagari, Bengali, Tamil, Thai and
//! a few more; in Gujarati, Odia, Lao, Myanmar and Tibetan a mark drawn
//! with its own advance, a little apart from its consonant, was taken for a
//! word gap and the word was split. The property is the same in every one
//! of those scripts: a combining mark is not a word.
//! Expected: each word comes out whole.

use pdf_oxide::PdfDocument;

/// A ToUnicode CMap mapping each two-byte code to the code point of the same
/// value, one range per block of 256 codes (a range's codes differ only in
/// their last byte).
fn to_unicode() -> String {
    let highs: Vec<u32> = (0x0A..=0x10).collect();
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
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthIndic /Encoding /Identity-H \
         /DescendantFonts [7 0 R] /ToUnicode 6 0 R >>"
            .to_string(),
        {
            let cmap = to_unicode();
            format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len())
        },
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthIndic \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 600 /CIDToGIDMap /Identity >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthIndic /Flags 4 \
         /FontBBox [0 -300 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -300 \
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

/// A consonant, then its vowel sign (in Tibetan a subjoined consonant) 0.6
/// em on, then the next consonant, in each script; every word on its own
/// line.
#[test]
fn test_a_vowel_sign_set_apart_stays_in_its_word() {
    let words: [(&str, [u32; 3]); 5] = [
        ("Gujarati", [0x0A95, 0x0ABE, 0x0AA8]),
        ("Odia", [0x0B15, 0x0B3E, 0x0B28]),
        ("Lao", [0x0E81, 0x0EB4, 0x0E99]),
        ("Myanmar", [0x1000, 0x102D, 0x1014]),
        ("Tibetan", [0x0F40, 0x0FB1, 0x0F53]),
    ];
    let mut content = String::new();
    for (row, (_, [base, mark, next])) in words.iter().enumerate() {
        let y = 700 - 30 * row as i32;
        content.push_str(&format!(
            "BT /F1 12 Tf 72 {y} Td [<{base:04X}> -600 <{mark:04X}{next:04X}>] TJ ET\n"
        ));
    }
    let text = PdfDocument::from_bytes(page(&content))
        .expect("open")
        .extract_text(0)
        .expect("text");
    for (script, codes) in &words {
        let word: String = codes.iter().map(|&c| char::from_u32(c).unwrap()).collect();
        assert!(text.contains(&word), "{script} word split: {text:?}");
    }
}
