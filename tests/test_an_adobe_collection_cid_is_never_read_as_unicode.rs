//! §9.10.2's third method is disjunctive, and the `/Encoding` form must not
//! decide it.
//!
//! `docs/spec/pdf.md`:20597 — the third method applies where the font is a
//! composite font using one of the predefined CMaps **or** whose descendant
//! CIDFont uses Adobe-GB1, Adobe-CNS1, Adobe-Japan1 or Adobe-Korea1. Either
//! limb is enough, so a font in one of those collections is resolved through
//! its collection's CID→Unicode table whatever its `/Encoding` says.
//!
//! The hazard is specific. `parse_encoding` folds three different
//! things into `Encoding::Identity`: the names `/Identity-H` and `/Identity-V`,
//! a CMap **stream** whose `/CMapName` starts `Adobe-`, and a CMap stream
//! named `Identity-H`. If the CID→Unicode fallback took Identity-ness from
//! that enum variant, an Adobe-GB1 font arriving by the second route would be
//! read as CID-as-Unicode — plausible Latin text for Chinese CIDs, which is
//! the failure mode this project treats as worse than none.
//!
//! The discriminator is arithmetic, not a judgement call. Adobe-GB1 maps CID 1
//! to U+0020, so its ASCII run sits 31 above the CID; CID 65 is U+0060, a
//! backtick, where reading the CID as Unicode would give `A`.

mod common;

use pdf_oxide::PdfDocument;

/// A one-page document whose only font is a Type0 CIDFontType0 in the
/// Adobe-GB1 collection, with **no** `/ToUnicode` — so the fallback cascade is
/// the only thing that can answer — and whose `/Encoding` is whatever
/// `encoding` writes.
fn gb1_page(encoding: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 8];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    // CID 65 as a two-byte code. Adobe-GB1 says U+0060; the CID read as
    // Unicode would say `A`.
    common::stream(&mut buf, &mut off, 4, b"BT /F1 24 Tf 72 700 Td <0041> Tj ET\n");
    common::obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light \
             /Encoding {encoding} /DescendantFonts [6 0 R] >>"
        ),
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /STSong-Light \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> \
         /FontDescriptor 7 0 R /DW 1000 >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /FontDescriptor /FontName /STSong-Light /Flags 4 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

/// What the page's single glyph extracts as.
fn glyph_text(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    doc.extract_text(0).expect("extract").trim().to_string()
}

#[test]
fn test_the_identity_h_name_routes_gb1_through_its_collection() {
    let text = glyph_text(gb1_page("/Identity-H"));
    assert_eq!(
        text, "`",
        "Adobe-GB1 CID 65 is U+0060. Reading it as Unicode gives `A`, which is \
         plausible and wrong — the failure this cascade exists to avoid. Got {text:?}"
    );
}

/// The route the issue names: `/Encoding` is a CMap **stream**, not a name, so
/// `parse_encoding` reaches it through the `is_adobe_collection` branch and
/// also produces `Encoding::Identity`. The answer must not depend on which of
/// the two branches produced the variant.
#[test]
fn test_an_adobe_cmap_stream_routes_gb1_through_its_collection_too() {
    let cmap = b"%!PS-Adobe-3.0 Resource-CMap\n\
                 /CIDInit /ProcSet findresource begin\n\
                 begincmap\n\
                 /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> def\n\
                 /CMapName /Adobe-GB1-2 def\n\
                 /CMapType 1 def\n\
                 1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
                 endcmap\nend\nend\n";
    let mut cmap_object = Vec::new();
    cmap_object.extend_from_slice(
        format!(
            "8 0 obj\n<< /Type /CMap /CMapName /Adobe-GB1-2 \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> \
             /Length {} >>\nstream\n",
            cmap.len()
        )
        .as_bytes(),
    );
    cmap_object.extend_from_slice(cmap);
    cmap_object.extend_from_slice(b"\nendstream\nendobj\n");

    let pdf = gb1_page_with_cmap(&cmap_object);
    let text = glyph_text(pdf);
    assert_eq!(
        text, "`",
        "the collection is named by the descendant's /CIDSystemInfo, and an \
         /Encoding given as an Adobe CMap stream must reach the same answer as \
         the /Identity-H name. Got {text:?}"
    );
}

/// As `gb1_page`, with object 8 (the CMap stream) written in place so its xref
/// offset is right.
fn gb1_page_with_cmap(cmap_object: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 9];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"BT /F1 24 Tf 72 700 Td <0041> Tj ET\n");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light \
         /Encoding 8 0 R /DescendantFonts [6 0 R] >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /STSong-Light \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> \
         /FontDescriptor 7 0 R /DW 1000 >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /FontDescriptor /FontName /STSong-Light /Flags 4 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 >>",
    );
    off[8] = buf.len();
    buf.extend_from_slice(cmap_object);
    common::write_xref(&mut buf, &off);
    buf
}

/// The control. With no character collection to appeal to, CID-as-Unicode is
/// the documented last resort — §9.10.2 gives no answer, and MuPDF does the
/// same — so the guard must not fire where it does not apply.
#[test]
fn test_an_identity_ordering_still_falls_back_to_cid_as_unicode() {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 8];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"BT /F1 24 Tf 72 700 Td <0041> Tj ET\n");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /Arb /Encoding /Identity-H \
         /DescendantFonts [6 0 R] >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Arb \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 1000 >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /FontDescriptor /FontName /Arb /Flags 4 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 >>",
    );
    common::write_xref(&mut buf, &off);

    assert_eq!(
        glyph_text(buf),
        "A",
        "an Adobe-Identity ordering has no collection table, so CID 65 as \
         U+0041 is the documented last resort and must still be reached"
    );
}
