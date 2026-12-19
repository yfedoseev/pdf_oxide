//! An abbreviation whose last letter is drawn from a second font resource of
//! the same upright face (a producer splitting one typeface across two font
//! dictionaries), 0.146 em after the letters before it. Nothing changes on the
//! page but the resource: the letters are one word, as the plain gap test
//! reads them. A change of face is a word gap at a tenth of an em only where
//! the style or the script changes with it (a word meeting a mathematical
//! italic or a Greek letter), as the guards here pin. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Upright faces under two names, both with Times metrics for the letters used.
fn upright(name: &str) -> String {
    format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /{name} /FirstChar 32 /LastChar 122          /Widths [250 333 408 500 500 833 778 180 333 333 500 564 250 333 250 278 500 500 500 500          500 500 500 500 500 500 278 278 564 564 564 444 921 722 667 667 722 611 556 722 722 333          389 722 611 889 722 722 556 722 667 556 611 722 722 944 722 722 611 333 278 333 469 500          333 444 500 444 500 444 333 500 500 278 278 500 278 778 500 500 500 500 333 389 278 500          500 722 500 500 444] /Encoding /WinAnsiEncoding /FontDescriptor << /Type /FontDescriptor          /FontName /{name} /Flags 34 /FontBBox [-168 -218 1000 898] /ItalicAngle 0 /Ascent 683          /Descent -217 /CapHeight 662 /StemV 84 >> >>"
    )
}

/// `QX` at 53.98 is 1.444 em wide at 9.3 pt (13.43 pt); `Z` follows 1.36 pt
/// (0.146 em) after it from the second resource. The guards: `where` then an
/// italic `r`, and `band` then a Greek letter from a symbol font, each
/// 0.14 em apart.
fn page() -> Vec<u8> {
    let a = upright("TimesNewRomanMTStd");
    let b = upright("TimesNewRomanPSMT");
    let italic =
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>";
    let symbol = "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>";
    build(
        "BT /F1 9.3 Tf 1 0 0 1 53.98 358.95 Tm (QX) Tj ET\n         BT /F2 9.3 Tf 1 0 0 1 68.77 358.95 Tm (Z) Tj ET\n         BT /F1 9.3 Tf 1 0 0 1 108.00 358.95 Tm (Index of the third series) Tj ET\n         BT /F1 10 Tf 1 0 0 1 53.98 320 Tm (and the norm where) Tj ET\n         BT /F3 10 Tf 1 0 0 1 135.22 320 Tm (r) Tj ET\n         BT /F1 10 Tf 1 0 0 1 141.00 320 Tm (is the radius) Tj ET\n         BT /F1 10 Tf 1 0 0 1 53.98 290 Tm (the lowest band) Tj ET\n         BT /F4 10 Tf 1 0 0 1 117.92 290 Tm (wq) Tj ET\n         BT /F1 10 Tf 1 0 0 1 126.00 290 Tm (of the loop) Tj ET\n",
        &[&a, &b, italic, symbol],
    )
}

fn build(content: &str, fonts: &[&str]) -> Vec<u8> {
    let font_refs: String = (0..fonts.len())
        .map(|i| format!("/F{} {} 0 R ", i + 1, i + 5))
        .collect();
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << {font_refs}>> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend(fonts.iter().map(|f| f.to_string()));
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_letters_of_one_face_from_two_resources_read_as_one_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        assert!(read.contains("QXZ"), "{surface}: the word is split: {read:?}");
    }
}

#[test]
fn test_a_word_before_an_italic_or_a_greek_letter_keeps_its_space() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        assert!(
            !read.contains("wherer") && !read.contains("where*r") && !read.contains("where<em>r"),
            "{surface}: {read:?}"
        );
        assert!(!read.contains("bandωθ"), "{surface}: {read:?}");
    }
}
