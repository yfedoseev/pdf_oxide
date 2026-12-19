//! A show string longer than Annex C's 32,767 bytes is read whole.
//!
//! ISO 32000-1:2008 Annex C.2, Table C.1 (`pdf.md:41215`) gives 32,767 bytes as
//! the maximum length of a string in a content stream, and frames the table
//! as "the minimum architectural limits that should be accommodated by
//! conforming readers" (`:41178`): a floor for readers and a limit for
//! writers. A longer string is not malformed, and nothing has a reader
//! discard its tail. Text extraction cut every show string at 32,767 bytes
//! (at a code boundary) and reported the cut with a message written for the
//! form-XObject cap. A show string is a slice of the decoded content stream,
//! so it is bounded by that stream; it is now read whole.

use pdf_oxide::document::PdfDocument;

/// A page drawing `count` two-byte CIDs through an Identity-H font, so the
/// content-stream string is `2 * count` bytes long.
///
/// Each CID is the UTF-16 code unit of an ASCII letter, so a correctly
/// truncated run reads as letters and a mis-paired one does not.
fn page_with_two_byte_codes(count: usize) -> Vec<u8> {
    let letters: Vec<u16> = (0..count).map(|i| (b'a' + (i % 26) as u8) as u16).collect();
    let hex: String = letters.iter().map(|c| format!("{c:04X}")).collect();
    let content = format!("BT /F1 12 Tf 1 0 0 1 20 700 Tm <{hex}> Tj ET\n");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /AAAAAA+Test /Encoding /Identity-H \
           /DescendantFonts [6 0 R] >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /AAAAAA+Test \
           /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
           /CIDToGIDMap /Identity /FontDescriptor 7 0 R /DW 600 >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /AAAAAA+Test /Flags 4 \
           /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
           /CapHeight 700 /StemV 80 >>"
            .to_vec(),
    ])
}

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A page drawing `count` letters `a` in one Helvetica `Tj`.
fn page_with_one_byte_codes(count: usize) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 1 0 0 1 20 700 Tm ({}) Tj ET\n", "a".repeat(count));
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn no_cap_warning(doc: &PdfDocument) {
    let warnings = doc.structured_warnings();
    assert!(
        !warnings.iter().any(|w| w.message.contains("show-string")),
        "no cap is applied, so none is reported: {:?}",
        warnings.iter().map(|w| &w.message).collect::<Vec<_>>()
    );
}

#[test]
fn test_a_40000_byte_show_string_of_one_byte_codes_is_read_whole() {
    let doc = PdfDocument::from_bytes(page_with_one_byte_codes(40_000)).expect("open");
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.chars().filter(|&c| c == 'a').count(), 40_000);
    no_cap_warning(&doc);
}

#[test]
fn test_a_40000_byte_show_string_of_two_byte_codes_is_read_whole() {
    let doc = PdfDocument::from_bytes(page_with_two_byte_codes(20_000)).expect("open");
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.chars().filter(|c| c.is_ascii_lowercase()).count(), 20_000);
    no_cap_warning(&doc);
}

#[test]
fn test_a_short_show_string_is_read_whole() {
    let doc = PdfDocument::from_bytes(page_with_two_byte_codes(100)).expect("open");
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.chars().filter(|c| c.is_ascii_lowercase()).count(), 100);
}
