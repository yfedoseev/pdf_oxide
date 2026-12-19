//! A line whose second run is set in a Windows core TrueType face the file
//! names but does not embed, under `/Identity-H` with no /ToUnicode: its
//! codes are the face's glyph indices, a space first, and read through the
//! face's standard glyph order the run is words, a word space after the
//! first run. Read as code points they spelled a shifted alphabet glued to
//! the word before. Invented text.

use pdf_oxide::PdfDocument;

/// `la presente` in 12 pt Helvetica at x 100 (59.36 pt wide), then, 1.25 pt
/// on (about a tenth of an em), ` demande au bout` in a CIDFontType2 named
/// TimesNewRoman: glyph 3 is the space, a letter's glyph its code less 29.
fn page() -> Vec<u8> {
    let glyphs: String = " demande au bout"
        .chars()
        .map(|c| format!("{:04X}", if c == ' ' { 3 } else { c as u32 - 29 }))
        .collect();
    let x2 = 100.0 + 59.364 + 1.25;
    let content = format!(
        "BT /F1 12 Tf 1 0 0 1 100 700 Tm (la presente) Tj ET\n\
         BT /F2 12 Tf 1 0 0 1 {x2:.3} 700 Tm <{glyphs}> Tj ET\n"
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /TimesNewRoman /Encoding /Identity-H \
          /DescendantFonts [7 0 R] >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TimesNewRoman \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /FontDescriptor 8 0 R /DW 500 >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /TimesNewRoman /Flags 34 \
          /FontBBox [-568 -216 2046 693] /ItalicAngle 0 /Ascent 891 /Descent -216 \
          /CapHeight 662 /StemV 82 >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(page()).expect("open")
}

#[test]
fn test_a_core_truetype_face_without_a_program_reads_its_words_in_text() {
    let t = doc().extract_text(0).expect("text");
    assert!(t.contains("la presente demande au bout"), "{t:?}");
}

#[test]
fn test_a_core_truetype_face_without_a_program_reads_its_words_in_markdown() {
    let md = doc()
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains("la presente demande au bout"), "{md:?}");
}

#[test]
fn test_a_core_truetype_face_without_a_program_reads_its_words_in_html() {
    let html = doc()
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("html");
    assert!(html.contains("la presente demande au bout"), "{html:?}");
}
