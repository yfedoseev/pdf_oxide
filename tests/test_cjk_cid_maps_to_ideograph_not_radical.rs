//! A predefined CJK CIDFont extracts the ideograph, not a radical presentation
//! form.
//!
//! The Adobe-Japan1, GB1 and CNS1 CID-to-Unicode tables were built by inverting
//! *code-to-CID* CMaps, which collided entries and left common ideograph CIDs
//! pointing into the CJK Radicals Supplement block. Adobe's own CID-to-Unicode
//! CMaps say what these should be:
//!
//! | CID | was | Adobe-Japan1-UCS2 |
//! |---|---|---|
//! | 2664 | U+2ED8 ⻘ | **U+9752 青** |
//! | 2666 | U+2EEB | **U+6589 斉** |
//!
//! 473 entries across the three collections landed in the radical blocks and
//! have been corrected from the authoritative maps.
//!
//! The guard that was supposed to catch this normalized with NFKC, and **NFKC
//! does not do this job**: measured over the two blocks, it carries all 214
//! assigned Kangxi Radicals to their ideographs and exactly **2 of the 115**
//! assigned CJK Radicals Supplement codepoints. The bad entries were all in the
//! Supplement, so the guard silently no-opped for precisely the population it
//! existed to catch. It now uses `Equivalent_Unified_Ideograph`, the Unicode
//! property that means what the guard wants and covers both blocks.

use pdf_oxide::document::PdfDocument;

/// A page showing one glyph through an Adobe-Japan1 CIDFont with **no
/// `/ToUnicode`**, so the CID-to-Unicode table is the only thing that can
/// answer.
///
/// **`/Identity-H`, not `/UniJIS-UCS2-H`.** Under a UCS2 encoding the 2-byte
/// code *is* the Unicode value, so the extractor can answer from the code
/// itself and never consults the CID table — the first version of this fixture
/// did exactly that and passed on the unfixed tables. Under `/Identity-H` the
/// code is the CID (§9.7.4.2), so the table is the only route to a character.
///
/// CID 2664 is 青; Adobe-Japan1-UCS2 says U+9752, the tables said U+2ED8 (⻘).
fn page_showing_cid(cid: u16) -> Vec<u8> {
    let content = format!("BT /F1 24 Tf 1 0 0 1 60 700 Tm <{cid:04X}> Tj ET\n");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /KozMinPr6N-Regular \
           /Encoding /Identity-H /DescendantFonts [6 0 R] >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /KozMinPr6N-Regular \
           /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 6 >> \
           /FontDescriptor 7 0 R /DW 1000 >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /KozMinPr6N-Regular /Flags 4 \
           /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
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

#[test]
fn test_no_radical_presentation_form_reaches_the_output() {
    let doc = PdfDocument::from_bytes(page_showing_cid(2664)).expect("open fixture");
    let text = doc.extract_text(0).expect("extract");
    // Premise: something must come out, or "no radicals" is trivially true.
    assert!(
        !text.trim().is_empty(),
        "premise: the fixture must extract a glyph.\nGot: {text:?}"
    );
    let radicals: Vec<char> = text
        .chars()
        .filter(|c| matches!(*c as u32, 0x2E80..=0x2FDF))
        .collect();
    assert!(
        radicals.is_empty(),
        "a CJK radical presentation form reached the extracted text: {:?}. These \
         blocks hold dictionary glyphs and are never part of running text; the \
         document says an ideograph.\nGot: {text:?}",
        radicals
    );
}

#[test]
fn test_ideograph_itself_comes_back() {
    let doc = PdfDocument::from_bytes(page_showing_cid(2664)).expect("open fixture");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        text.contains('\u{9752}'),
        "expected 青 (U+9752), the value Adobe-Japan1-UCS2 gives for this CID.\n\
         Got: {text:?} ({:?})",
        text.chars()
            .map(|c| format!("U+{:04X}", c as u32))
            .collect::<Vec<_>>()
    );
}
