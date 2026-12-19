//! A `/Type1` font whose embedded CFF program declares StandardEncoding, and
//! whose dictionary has no `/Encoding`, reads each code through
//! StandardEncoding, finding the glyph by name in the charset.
//!
//! Input: a `/Subtype /Type1` font with a `/FontFile3 /Type1C` subset, no
//! `/Encoding` and no `/ToUnicode`. The CFF Top DICT has no `Encoding`
//! operator, so its encoding is the predefined StandardEncoding (offset 0).
//! Its charset is custom, as every subset's is: glyph 1 is `space`, glyph 2
//! `H`, glyph 3 `e`, and glyphs 4..=128 are other standard names, so glyph
//! 0x20, 0x48 and 0x65 are none of `space`, `H` and `e`. The page shows
//! `(He e) Tj`.
//!
//! Expected: `He e`. ISO 32000-1:2008 §9.6.6.1: with no `/Encoding` the
//! font program's built-in encoding is used, and a CFF whose encoding offset
//! is 0 has StandardEncoding built in (Annex D.2): code 0x48 is `H`, 0x65 is
//! `e`, 0x20 is `space`, each found in the charset by name. Reading the code
//! as a glyph index instead picks glyphs 0x48, 0x65 and 0x20, which are other
//! characters.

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

/// The highest glyph id of the subset.
const LAST_GLYPH: u16 = 128;

/// A CFF with no `Encoding` operator (StandardEncoding) and a format-0
/// charset: glyph 1 `space` (SID 1), glyph 2 `H` (SID 41), glyph 3 `e`
/// (SID 70), and glyphs 4..=128 the standard strings 96..=220, none of which
/// is `space`, `H` or `e`.
fn subset_cff() -> Vec<u8> {
    let header = [1u8, 0, 4, 1];
    let name = index(&[b"SubsetSerif"]);
    let strings = index(&[]);
    let gsubrs = index(&[]);
    let mut charset = vec![0u8];
    for gid in 1u16..=LAST_GLYPH {
        let sid: u16 = match gid {
            1 => 1,
            2 => 41,
            3 => 70,
            _ => 96 + (gid - 4),
        };
        charset.extend_from_slice(&sid.to_be_bytes());
    }
    let glyphs: Vec<&[u8]> = vec![&[14]; usize::from(LAST_GLYPH) + 1]; // endchar
    let charstrings = index(&glyphs);
    let top_len = 23;
    let top_index_len = 2 + 1 + 2 + top_len;
    let charset_at = header.len() + name.len() + top_index_len + strings.len() + gsubrs.len();
    let charstrings_at = charset_at + charset.len();
    let private_at = charstrings_at + charstrings.len();
    let mut top = Vec::new();
    top.extend(int(charset_at as i32));
    top.push(15); // charset
    top.extend(int(charstrings_at as i32));
    top.push(17); // CharStrings
    top.extend(int(0));
    top.extend(int(private_at as i32));
    top.push(18); // Private: size 0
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

fn page(cff: &[u8]) -> Vec<u8> {
    let content: &[u8] = b"BT /F1 24 Tf 72 700 Td (He e) Tj ET\n";
    let widths: String = (32..=127).map(|_| "500 ").collect();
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
                "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+SubsetSerif \
                 /FirstChar 32 /LastChar 127 /Widths [{widths}] /FontDescriptor 6 0 R >>"
            ),
            None,
        ),
        (
            "<< /Type /FontDescriptor /FontName /ABCDEF+SubsetSerif /Flags 32 \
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
fn test_codes_are_standard_encoding_positions_not_glyph_ids() {
    let doc = PdfDocument::from_bytes(page(&subset_cff())).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert_eq!(
        text.trim(),
        "He e",
        "a CFF with encoding offset 0 has StandardEncoding built in; codes 0x48, 0x65 \
         and 0x20 are `H`, `e` and `space` by name, not glyphs 72, 101 and 32. \
         Got {text:?}"
    );
}
