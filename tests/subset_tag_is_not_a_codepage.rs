//! A font's subset tag says nothing about its codepage.
//!
//! ISO 32000-1:2008 §9.6.4: the PostScript name of a font subset begins with a
//! tag of exactly six uppercase letters, chosen arbitrarily, followed by a plus
//! sign. A tag such as `GBKQRS` is a random draw, not a declaration of the GBK
//! codepage. Reading it as one sent a Latin Type 1 font's show strings through
//! the GBK decoder, which passes the single-byte codes `\x02` and `\x03` through
//! as control characters; those were then dropped, and the `/fi` and `/fl`
//! glyphs they name went with them (`conflict` → `conict`).
//!
//! The font in the fixture has the shape of the report: Type 1, a
//! `/Differences` array that names `/fi` and `/fl` at codes 2 and 3, and a
//! `/ToUnicode` that maps them to the letter pairs (§9.10.3 EXAMPLE 2).

use pdf_oxide::PdfDocument;

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn pdf(objects: Vec<Vec<u8>>) -> Vec<u8> {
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

/// One page in a Type 1 font named `base_font` whose codes 2 and 3 are the
/// `/fi` and `/fl` ligatures, drawing `con<03>ict` and `coef<02>cient`.
fn ligature_page(base_font: &str) -> Vec<u8> {
    let tounicode = b"/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
        1 begincodespacerange <00> <FF> endcodespacerange\n\
        1 beginbfrange <61> <7A> <0061> endbfrange\n\
        3 beginbfchar\n<02> <00660069>\n<03> <0066006C>\n<20> <0020>\nendbfchar\n\
        endcmap CMapName currentdict /CMap defineresource pop end end";
    let content = b"BT /F1 10 Tf 72 700 Td [(an)-283(inherent)-283(con\\003ict)] TJ \
        0 -14 Td [(the)-283(coef\\002cient)] TJ ET";
    let widths: String = (2..=127)
        .map(|c| if c < 4 { "556 " } else { "500 " })
        .collect();
    pdf(vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", content),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} \
             /FirstChar 2 /LastChar 127 /Widths [{widths}] \
             /Encoding << /Type /Encoding /Differences [2 /fi /fl] >> /ToUnicode 6 0 R >>"
        )
        .into_bytes(),
        stream_obj("", tounicode),
    ])
}

/// The letters of a ligature, whether emitted as the pair or as U+FB01/U+FB02.
fn folded(text: &str) -> String {
    text.replace('\u{FB01}', "fi").replace('\u{FB02}', "fl")
}

#[test]
fn test_subset_tag_starting_gbk_keeps_ligature_codes() {
    let doc = PdfDocument::from_bytes(ligature_page("GBKQRS+SerifText-Regular")).unwrap();
    let text = folded(&doc.extract_text(0).unwrap());
    assert!(
        text.contains("conflict") && text.contains("coefficient"),
        "a subset tag is six arbitrary letters (§9.6.4), not a GBK declaration; \
         the /fl and /fi codes must survive. Extracted: {text:?}"
    );
}

#[test]
fn test_untagged_latin_font_keeps_ligature_codes() {
    // The same page with an ordinary tag: the control for the case above.
    let doc = PdfDocument::from_bytes(ligature_page("ABCDEF+SerifText-Regular")).unwrap();
    let text = folded(&doc.extract_text(0).unwrap());
    assert!(text.contains("conflict") && text.contains("coefficient"), "{text:?}");
}

#[test]
fn test_subset_tagged_gb2312_font_still_decodes_gbk() {
    // A tag in front of a name that does declare GB2312 changes nothing: the
    // declaration is in the name after the tag. `关于` in GBK is B9 D8 D3 DA.
    let widths: String = (0..=255).map(|_| "500 ").collect();
    let bytes = pdf(vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", b"BT /F1 12 Tf 40 700 Td <B9D8D3DA> Tj ET\n"),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+FangSong_GB2312 \
             /Encoding /WinAnsiEncoding /FirstChar 0 /LastChar 255 /Widths [{widths}] >>"
        )
        .into_bytes(),
    ]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("关于"), "{text:?}");
}
