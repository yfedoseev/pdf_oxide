//! A non-embedded CIDFont whose CIDs nothing identifies paints nothing.
//!
//! ISO 32000-1:2008 §9.7.4.2: an Identity CID is a glyph selector, not a
//! character. A non-embedded CIDFont with Identity CIDs, no /ToUnicode and
//! no font descriptor (Table 117 requires one) names no face whose glyphs
//! the CIDs could select and no character to draw instead. Each CID was drawn
//! in a substitute face, painting letters ("Āā…") the page never named.
//! MuPDF, pdfium and poppler draw nothing; the advance still applies.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page showing CIDs 0x0100–0x0105 at 40 pt in a non-embedded Identity
/// CIDFont, with `extra` in the Type0 dictionary (a /ToUnicode, or nothing)
/// and `cid_extra` in the CIDFont dictionary (a /FontDescriptor, or nothing).
fn page(extra: &str, cid_extra: &str, tounicode: Option<&str>) -> Vec<u8> {
    let content = "BT /F1 40 Tf 10 80 Td <010001010102010301040105> Tj ET";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /Body /Encoding /Identity-H \
             /DescendantFonts [6 0 R] {extra} >>"
        ),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Body \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /DW 600 {cid_extra} >>"
        ),
        "<< /Type /FontDescriptor /FontName /Body /Flags 32 /FontBBox [0 -200 1000 900] \
         /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    if let Some(cmap) = tounicode {
        objects.push(format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()));
    }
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

/// Pixels darker than mid-grey on the page.
fn ink(pdf: Vec<u8>) -> usize {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    img.data
        .chunks(4)
        .filter(|p| p[0] < 128 && p[1] < 128 && p[2] < 128)
        .count()
}

#[test]
fn test_identity_cids_with_no_unicode_paint_nothing() {
    assert_eq!(ink(page("", "", None)), 0);
}

#[test]
fn test_identity_cids_named_by_tounicode_still_paint() {
    // The /ToUnicode names each CID's character, which the substitute draws.
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                1 begincodespacerange <0000> <FFFF> endcodespacerange \
                1 beginbfrange <0100> <0105> <0041> endbfrange \
                endcmap CMapName currentdict /CMap defineresource pop end end";
    assert!(ink(page("/ToUnicode 8 0 R", "", Some(cmap))) > 50);
}

#[test]
fn test_described_identity_font_still_paints_by_glyph_id() {
    // With a descriptor the font names a face, and its CIDs select glyphs in
    // the substitute, as other readers draw them.
    assert!(ink(page("", "/FontDescriptor 7 0 R", None)) > 50);
}
