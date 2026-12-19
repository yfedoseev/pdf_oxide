//! Ideographs and kana set apart by letter-spacing are not separated by
//! word spaces.
//!
//! Chinese and Japanese are written without spaces between words, so the
//! gap between two ideographs is inter-character spacing, however wide it
//! is set. The space such text does use is the ideographic space, a full
//! em wide (U+3000), and is drawn as a glyph. A text layer that positions
//! every glyph on its own (`Td` then `Tj`, one glyph each) on a pitch wider
//! than the glyphs leaves a gap of a fraction of an em between each pair;
//! read against a Latin space of a quarter em, every such gap became a word
//! space. Glyph widths
//! here come from Table 117's default (`/DW` absent, so 1000).

use pdf_oxide::PdfDocument;

/// A page whose glyphs, codes 1, 2, …, are drawn one at a time at 7 pt, at
/// the x offsets in `xs`, in a CIDFont with no `/W` and no `/DW`, whose
/// ToUnicode maps code `i` to the `i`-th character of `chars`.
fn page(chars: &str, xs: &[f32]) -> Vec<u8> {
    let mut content = String::from("BT /F0 7 Tf 50 600 Td\n");
    let mut at = 0.0;
    for (i, x) in xs.iter().enumerate() {
        content.push_str(&format!("{} 0 Td <{:04X}> Tj\n", x - at, i + 1));
        at = *x;
    }
    content.push_str("ET");
    let mut bf = String::new();
    for (i, c) in chars.chars().enumerate() {
        bf.push_str(&format!("<{:04X}> <{:04X}>\n", i + 1, c as u32));
    }
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
         /CMapName /Adobe-Identity-UCS def /CMapType 2 def \
         1 begincodespacerange <0000> <FFFF> endcodespacerange \
         {} beginbfchar\n{bf}endbfchar endcmap \
         CMapName currentdict /CMap defineresource pop end end",
        chars.chars().count()
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthGothic /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthGothic \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthGothic /Flags 4 \
         /FontBBox [0 -141 1000 859] /ItalicAngle 0 /Ascent 859 /Descent -141 \
         /CapHeight 680 /StemV 80 >>"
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
        .trim()
        .to_string()
}

#[test]
fn test_ideographs_on_a_wide_pitch_read_as_one_run() {
    // 7 pt glyphs on a 9 pt pitch: 2 pt (0.29 em) between each pair.
    let xs = [0.0, 9.0, 18.0, 27.0, 36.0, 45.0];
    assert_eq!(text(page("流体力学を学", &xs)), "流体力学を学");
}

#[test]
fn test_kana_and_ideographic_punctuation_on_a_wide_pitch() {
    let xs = [0.0, 9.0, 18.0, 27.0, 36.0];
    assert_eq!(text(page("あった。元", &xs)), "あった。元");
}

#[test]
fn test_latin_after_ideographs_keeps_its_space() {
    // The rule is for a pair of such characters: the same 2 pt gap before a
    // Latin letter is a word space.
    let xs = [0.0, 9.0, 18.0, 25.0];
    assert_eq!(text(page("学会AB", &xs)), "学会 AB");
}
