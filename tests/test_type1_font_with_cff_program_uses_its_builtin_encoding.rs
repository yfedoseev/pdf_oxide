//! A `/Type1` font whose program is CFF reads codes through the CFF's own
//! encoding.
//!
//! A `/Subtype /Type1` font may embed a CFF program under `/FontFile3`
//! (ISO 32000-1 Table 126, `/Subtype /Type1C`). With no `/Encoding` and no
//! ToUnicode, a code is read through the program's built-in encoding
//! (§9.6.6.1). The parser for that encoding was chosen by the font's
//! subtype, so a CFF program under a Type 1 font went to the Type 1 parser,
//! which found nothing; a symbolic font then fell to a Symbol/ZapfDingbats
//! table and its glyphs came out as the wrong characters.
//!
//! The program is a minimal CFF built here: two glyphs, `angle` and
//! `alpha`, which its custom encoding puts at 0xD0 and 0x61. The base font
//! name gives no hint of a symbol set.

use pdf_oxide::PdfDocument;

/// A CFF INDEX with one-byte offsets.
fn index(items: &[&[u8]]) -> Vec<u8> {
    let mut out = (items.len() as u16).to_be_bytes().to_vec();
    if items.is_empty() {
        return out;
    }
    out.push(1);
    let mut off = 1u8;
    out.push(off);
    for it in items {
        off += it.len() as u8;
        out.push(off);
    }
    for it in items {
        out.extend_from_slice(it);
    }
    out
}

/// A DICT integer operand in its five-byte form.
fn int(v: i32) -> Vec<u8> {
    let mut out = vec![29];
    out.extend_from_slice(&v.to_be_bytes());
    out
}

/// A CFF whose built-in encoding maps 0xD0 to `angle` and 0x61 to `alpha`.
fn cff() -> Vec<u8> {
    let header = [1u8, 0, 4, 1];
    let name = index(&[b"GlyphSet"]);
    let strings = index(&[b"angle", b"alpha"]); // SIDs 391 and 392
    let gsubrs = index(&[]);
    let charset = [0u8, 0x01, 0x87, 0x01, 0x88]; // format 0: GIDs 1, 2
    let encoding = [0u8, 2, 0xD0, 0x61]; // format 0: codes of GIDs 1, 2
    let charstrings = index(&[&[14], &[14], &[14]]); // endchar
                                                     // The Top DICT has a fixed size, so the offsets can be worked out first.
    let top_len = 29;
    let top_index_len = 2 + 1 + 2 + top_len;
    let charset_at = header.len() + name.len() + top_index_len + strings.len() + gsubrs.len();
    let encoding_at = charset_at + charset.len();
    let charstrings_at = encoding_at + encoding.len();
    let private_at = charstrings_at + charstrings.len();
    let mut top = Vec::new();
    top.extend(int(charset_at as i32));
    top.push(15);
    top.extend(int(encoding_at as i32));
    top.push(16);
    top.extend(int(charstrings_at as i32));
    top.push(17);
    top.extend(int(0));
    top.extend(int(private_at as i32));
    top.push(18);
    assert_eq!(top.len(), top_len);
    let mut out = header.to_vec();
    out.extend(name);
    out.extend(index(&[&top]));
    out.extend(strings);
    out.extend(gsubrs);
    out.extend_from_slice(&charset);
    out.extend_from_slice(&encoding);
    out.extend(charstrings);
    out
}

fn page(cff: &[u8], encoding: &str, shown: &str) -> Vec<u8> {
    let content = format!("BT /F1 24 Tf 72 700 Td <{shown}> Tj ET\n");
    let content = content.as_bytes();
    let objects: Vec<(String, Option<&[u8]>)> = vec![
        ("<< /Type /Catalog /Pages 2 0 R >>".into(), None),
        ("<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(), None),
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
                .into(),
            None,
        ),
        ("<<".into(), Some(content)),
        (
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /GlyphSet-Regular \
                 {encoding} /FontDescriptor 6 0 R >>"
            ),
            None,
        ),
        (
            "<< /Type /FontDescriptor /FontName /GlyphSet-Regular /Flags 4 \
             /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
             /CapHeight 700 /StemV 80 /FontFile3 7 0 R >>"
                .into(),
            None,
        ),
        ("<< /Subtype /Type1C".into(), Some(cff)),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, (dict, data)) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        match data {
            None => pdf.extend_from_slice(format!("{} 0 obj\n{dict}\nendobj\n", i + 1).as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{} 0 obj\n{dict} /Length {} >>\nstream\n", i + 1, d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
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
fn test_codes_read_through_the_cff_builtin_encoding() {
    let doc = PdfDocument::from_bytes(page(&cff(), "", "D061")).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert_eq!(text.trim(), "\u{2220}\u{03B1}", "extracted {text:?}");
}

/// A CFF that declares StandardEncoding, with a charset naming glyphs 32..=64
/// `space`..`at` and glyph 65 `thorn`.
fn standard_encoded_cff() -> Vec<u8> {
    let header = [1u8, 0, 4, 1];
    let name = index(&[b"GlyphSet"]);
    let strings = index(&[]);
    let gsubrs = index(&[]);
    // Format 0: the SID of each glyph from 1. Glyphs 1..=31 are unnamed
    // (`.notdef`), 32..=64 are the standard strings `space`..`at` (SIDs
    // 1..=33), and 65 is `thorn` (SID 162).
    let mut charset = vec![0u8];
    for gid in 1u16..=65 {
        let sid: u16 = match gid {
            1..=31 => 0,
            32..=64 => gid - 31,
            _ => 162,
        };
        charset.extend_from_slice(&sid.to_be_bytes());
    }
    let glyphs: Vec<&[u8]> = vec![&[14]; 66];
    let charstrings = index(&glyphs);
    let top_len = 23;
    let top_index_len = 2 + 1 + 2 + top_len;
    let charset_at = header.len() + name.len() + top_index_len + strings.len() + gsubrs.len();
    let charstrings_at = charset_at + charset.len();
    let private_at = charstrings_at + charstrings.len();
    let mut top = Vec::new();
    top.extend(int(charset_at as i32));
    top.push(15);
    top.extend(int(charstrings_at as i32));
    top.push(17);
    top.extend(int(0));
    top.extend(int(private_at as i32));
    top.push(18);
    assert_eq!(top.len(), top_len);
    let mut out = header.to_vec();
    out.extend(name);
    out.extend(index(&[&top]));
    out.extend(strings);
    out.extend(gsubrs);
    out.extend_from_slice(&charset);
    out.extend(charstrings);
    out
}

#[test]
fn test_a_named_encoding_is_not_overlaid_with_glyph_indices() {
    // **The other side.** A font that names `/WinAnsiEncoding` reads code
    // 0x41 as `A`. The CFF declares StandardEncoding, and the only "built-in
    // encoding" to overlay would be a guess that codes are glyph indices —
    // which puts `thorn`, glyph 65, at 0x41.
    let pdf = page(&standard_encoded_cff(), "/Encoding /WinAnsiEncoding", "41");
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    assert_eq!(doc.extract_text(0).expect("text").trim(), "A");
}
