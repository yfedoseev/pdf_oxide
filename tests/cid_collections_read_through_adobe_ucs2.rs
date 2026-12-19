//! A CID of a registered Adobe collection reads as its `Adobe-<Ordering>-UCS2`
//! value.
//!
//! ISO 32000-1:2008 §9.10.2: for a composite font whose descendant declares a
//! registered Adobe character collection and that has no `/ToUnicode`, a CID
//! is mapped to Unicode through the collection's `Adobe-<Ordering>-UCS2` CMap.
//! Each fixture is a non-embedded Type0 font drawn with `Identity-H`, so the
//! codes in the show string are the CIDs; the expected values are the ones
//! Adobe's CMaps give.

use pdf_oxide::PdfDocument;

fn page(ordering: &str, supplement: u32, cids: &[u16]) -> Vec<u8> {
    let hex: String = cids.iter().map(|c| format!("{c:04X}")).collect();
    let content = format!("BT /F0 12 Tf 72 700 Td <{hex}> Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SerifCJK-Regular /Encoding /Identity-H \
         /DescendantFonts [6 0 R] >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SerifCJK-Regular \
             /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement {supplement} >> \
             /FontDescriptor 7 0 R /DW 1000 >>"
        ),
        "<< /Type /FontDescriptor /FontName /SerifCJK-Regular /Flags 6 \
         /FontBBox [-170 -331 1024 903] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

fn text(ordering: &str, supplement: u32, cids: &[u16]) -> String {
    PdfDocument::from_bytes(page(ordering, supplement, cids))
        .unwrap()
        .extract_text(0)
        .unwrap()
}

fn assert_reads(ordering: &str, supplement: u32, cid: u16, expected: &str) {
    let got = text(ordering, supplement, &[cid]);
    assert!(
        got.contains(expected),
        "Adobe-{ordering} CID {cid} is {expected:?} in Adobe-{ordering}-UCS2; extracted {got:?}"
    );
}

#[test]
fn test_japan1_cids_read_as_adobe_ucs2() {
    assert_reads("Japan1", 7, 115, "\u{2020}"); // dagger
    assert_reads("Japan1", 7, 93, "\u{A6}"); // broken bar
    assert_reads("Japan1", 7, 20000, "\u{9A41}");
}

#[test]
fn test_japan1_variant_cid_keeps_its_variation_selector() {
    // CID 1133 is the U+9022 glyph variant registered as U+9022 U+E0100.
    assert_reads("Japan1", 7, 1133, "\u{9022}\u{E0100}");
}

#[test]
fn test_japan1_cid_past_the_collection_is_not_read_as_a_code_point() {
    // Adobe-Japan1-7 ends at CID 23059; CID 23060 (0x5A14) maps to nothing,
    // and reading it as U+5A14 would put an unrelated ideograph in the text.
    let got = text("Japan1", 7, &[23060]);
    assert!(!got.contains('\u{5A14}'), "{got:?}");
}

#[test]
fn test_gb1_cids_read_as_adobe_ucs2() {
    assert_reads("GB1", 5, 99, "\u{B7}"); // middle dot
    assert_reads("GB1", 5, 22048, "\u{20087}"); // Ext-B ideograph, not PUA
}

#[test]
fn test_gb1_supplement_6_cid_reads() {
    // CID 30571 is in Adobe-GB1-6, past the Supplement 5 UCS2 CMap.
    assert_reads("GB1", 6, 30571, "\u{2CE93}");
}

#[test]
fn test_cns1_cids_read_as_adobe_ucs2() {
    assert_reads("CNS1", 7, 548, "\u{590A}");
    assert_reads("CNS1", 7, 104, "\u{2027}"); // hyphenation point
}

#[test]
fn test_korea1_cids_read_as_adobe_ucs2() {
    assert_reads("Korea1", 2, 104, "\u{B7}"); // middle dot
    assert_reads("Korea1", 2, 176, "\u{226A}"); // much less-than
    assert_reads("Korea1", 2, 8637, "\u{2756}");
}

#[test]
fn test_kr_is_its_own_collection() {
    // Adobe-KR numbers its CIDs apart from Adobe-Korea1: 가 is CID 221 in KR
    // and CID 1086 in Korea1.
    assert_reads("KR", 9, 221, "\u{AC00}");
    assert_reads("KR", 9, 1000, "\u{B798}");
}
