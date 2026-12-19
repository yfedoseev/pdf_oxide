//! An embedded Encoding CMap decides how long each code is and which CID it
//! selects, `notdefrange` and unmapped codes included.
//!
//! ISO 32000-1:2008 §9.7.6.2: codes are one to four bytes long, as the
//! codespace ranges define. §9.7.6.3: a code no `cidchar` or `cidrange` maps
//! is mapped by `notdefchar` / `notdefrange`, and otherwise to CID 0. The
//! parser took a four-byte codespace for a two-byte one and split each code
//! in two, did not read `notdefrange`, and kept an unmapped code as its own
//! CID, which named an unrelated character.
//!
//! The fonts declare Adobe-Japan1 and have no ToUnicode, so each CID reads as
//! its Adobe-Japan1-UCS2 value: CID 1 is the space, 34–59 are `A`–`Z`, 843
//! is あ and 845 is い.

use pdf_oxide::PdfDocument;

fn page(cmap_body: &str, shown_hex: &str) -> Vec<u8> {
    let content = format!("BT /F0 12 Tf 72 700 Td <{shown_hex}> Tj ET");
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> def\n\
         /CMapName /Test-Codes def\n/CMapType 1 def\n{cmap_body}\nendcmap\n\
         CMapName currentdict /CMap defineresource pop\nend\nend"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SerifCJK-Regular /Encoding 8 0 R \
         /DescendantFonts [6 0 R] >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SerifCJK-Regular \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 1000 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SerifCJK-Regular /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!(
            "<< /Type /CMap /CMapName /Test-Codes \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
             /Length {} >>\nstream\n{cmap}\nendstream",
            cmap.len()
        ),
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

fn text(cmap_body: &str, shown_hex: &str) -> String {
    PdfDocument::from_bytes(page(cmap_body, shown_hex))
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_four_byte_codespace_reads_four_byte_codes() {
    let t = text(
        "1 begincodespacerange\n<00000000> <FFFFFFFF>\nendcodespacerange\n\
         2 begincidchar\n<00000001> 843\n<00010002> 845\nendcidchar",
        "0000000100010002",
    );
    assert!(t.contains("\u{3042}\u{3044}"), "{t:?}");
}

#[test]
fn test_three_byte_codes_in_a_mixed_codespace() {
    // One-byte codes 00–7F and three-byte codes 810000–81FFFF.
    let t = text(
        "2 begincodespacerange\n<00> <7F>\n<810000> <81FFFF>\nendcodespacerange\n\
         1 begincidrange\n<41> <5A> 34\nendcidrange\n\
         1 begincidchar\n<810001> 843\nendcidchar",
        "41810001",
    );
    assert!(t.contains("A\u{3042}"), "{t:?}");
}

#[test]
fn test_notdefrange_maps_its_codes_to_its_cid() {
    // a–z map to CID 1, the space, through notdefrange.
    let t = text(
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
         1 begincidrange\n<41> <5A> 34\nendcidrange\n\
         1 beginnotdefrange\n<61> <7A> 1\nendnotdefrange",
        "41614243",
    );
    assert!(t.contains("A BC"), "{t:?}");
    assert!(!t.contains('a'), "{t:?}");
}

#[test]
fn test_unmapped_code_is_cid_zero_not_the_code() {
    // 0x30 is in the codespace but in no range: it is CID 0, not CID 48
    // (which is `O` in Adobe-Japan1).
    let t = text(
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
         1 begincidrange\n<41> <5A> 34\nendcidrange",
        "413042",
    );
    assert!(t.contains('A') && t.contains('B'), "{t:?}");
    assert!(!t.contains('O'), "the unmapped code was read as CID 48: {t:?}");
}

/// Two documents read one after the other in one process, whose fonts match
/// in everything but the embedded CMap, each read through their own CMap.
/// The process-wide font cache once keyed them alike, and the second
/// document decoded its codes through the first one's CMap.
#[test]
fn test_two_documents_with_different_embedded_cmaps_read_their_own_codes() {
    let one_byte = text(
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
         1 begincidrange\n<41> <5A> 34\nendcidrange",
        "4142",
    );
    assert!(one_byte.contains("AB"), "{one_byte:?}");
    let mixed = text(
        "2 begincodespacerange\n<00> <7F>\n<810000> <81FFFF>\nendcodespacerange\n\
         1 begincidrange\n<41> <5A> 34\nendcidrange\n\
         1 begincidchar\n<810001> 843\nendcidchar",
        "41810001",
    );
    assert!(mixed.contains("A\u{3042}"), "{mixed:?}");
}
