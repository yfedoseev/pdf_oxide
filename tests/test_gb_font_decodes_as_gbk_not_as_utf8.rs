//! A font that declares a GB codepage is decoded as GBK, not as UTF-8.
//!
//! A Chinese document draws its text through
//! `/Subtype /TrueType` fonts with `/Encoding /WinAnsiEncoding`, so a byte-wise
//! Latin-1 decode gives mojibake. poppler produces the same mojibake; **MuPDF
//! recovers the Chinese**, so the target here is MuPDF specifically rather than
//! a panel consensus — the panel is split, which `HARNESS.md` §5 says to record.
//!
//! The recovery works from the font's own name — an explicit `GB2312` / `GBK` /
//! `GB-EUC` tag, or a name whose own bytes are GBK — and it reached most of the
//! page. Twenty-three characters did not, and they share a property:
//!
//! | bytes | GBK | UTF-8 | we produced |
//! |---|---|---|---|
//! | `D5 BD` | 战 | ս (U+057D) | ս |
//! | `D2 BB` | 一 | һ (U+04BB) | һ |
//! | `D4 AD` | 原 | ԭ (U+052D) | ԭ |
//! | `D2 AA` | 要 | Ҫ (U+04AA) | Ҫ |
//!
//! GBK lead bytes `0xD1`–`0xD5` with trail bytes `0xA0`–`0xBF` are *also*
//! well-formed UTF-8 two-byte sequences, because UTF-8's lead range is
//! `0xC0`–`0xDF` and its trail range `0x80`–`0xBF`. The two encodings overlap
//! there, and whichever branch runs first wins.
//!
//! **The two branches ran in opposite orders in the two decode paths.** The
//! paint path (`TjBuffer::append`) tries the GB codepage first and falls back
//! to the UTF-8 guess; the advance path tries the UTF-8 guess first. So the
//! font's own declared evidence lost to a guess about the string — which is
//! the distinction the paint path already documents, in a comment written after
//! a guess about the string overrode an explicit `/Differences`.

use pdf_oxide::PdfDocument;

/// A one-page PDF drawing `hex` through a simple TrueType font named with an
/// explicit GB2312 tag and a `/WinAnsiEncoding` that does not describe its
/// content bytes — the shape the reported file uses.
fn page_with_gb_bytes(hex: &str) -> Vec<u8> {
    let content = format!("BT /F1 24 Tf 20 100 Td <{hex}> Tj ET\n").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /FangSong_GB2312 \
          /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn text_of(hex: &str) -> String {
    let doc = PdfDocument::from_bytes(page_with_gb_bytes(hex)).expect("fixture parses");
    doc.extract_text(0).expect("extract").trim().to_string()
}

/// Four GBK sequences that are valid in both encodings.
const AMBIGUOUS: &[(&str, char, char)] = &[
    ("D5BD", '战', '\u{057D}'),
    ("D2BB", '一', '\u{04BB}'),
    ("D4AD", '原', '\u{052D}'),
    ("D2AA", '要', '\u{04AA}'),
];

#[test]
fn test_fixture_bytes_really_are_ambiguous() {
    // The premise. If these were not valid UTF-8 the UTF-8 branch could not
    // have taken them, and the ordering would not matter — the test below would
    // pass against either order and prove nothing.
    for &(hex, _, utf8_char) in AMBIGUOUS {
        let bytes = [
            u8::from_str_radix(&hex[0..2], 16).unwrap(),
            u8::from_str_radix(&hex[2..4], 16).unwrap(),
        ];
        let as_utf8 = std::str::from_utf8(&bytes)
            .unwrap_or_else(|_| panic!("{hex} must be well-formed UTF-8 for this test to bite"));
        assert_eq!(
            as_utf8.chars().next(),
            Some(utf8_char),
            "{hex} as UTF-8 is the character the wrong branch produces"
        );
    }
}

#[test]
fn test_gb_named_font_decodes_its_bytes_as_gbk() {
    for &(hex, gbk_char, utf8_char) in AMBIGUOUS {
        let got = text_of(hex);
        assert_eq!(
            got,
            gbk_char.to_string(),
            "`{hex}` is {gbk_char} in GBK and {utf8_char} in UTF-8. The font's \
             name declares a GB codepage, which is evidence about this font; \
             that the bytes happen to be well-formed UTF-8 is a property of \
             these two bytes and evidence about nothing. The declared codepage \
             wins. Got {got:?}."
        );
    }
}

#[test]
fn test_run_mixing_ambiguous_and_unambiguous_sequences_decodes_wholly_as_gbk() {
    // 关于 (`B9D8 D3DA`) is not valid UTF-8, so it could only ever have come
    // from the GB branch; 战 (`D5BD`) is. Drawn in one run they must agree,
    // which is what says the branch is chosen per font rather than per byte.
    assert_eq!(text_of("B9D8D3DAD5BD"), "关于战");
}

#[test]
fn test_font_with_no_gb_evidence_still_takes_the_utf8_recovery() {
    // The counter-case, and the reason this is an ordering fix rather than a
    // deletion. An earlier report's UTF-8-in-a-simple-font recovery is real and must
    // survive: a font whose name says nothing about GB keeps it.
    let content = "BT /F1 24 Tf 20 100 Td <D0BFD180D0B8D0B2D0B5D182> Tj ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.as_bytes().to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /Arial \
          /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );

    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    assert_eq!(
        doc.extract_text(0).expect("extract").trim(),
        "привет",
        "a font with no GB evidence keeps the UTF-8 recovery"
    );
}
