//! A Type0 CIDFontType2 resolves its codes through `CIDToGIDMap`, never through
//! the embedded font's own `cmap`.
//!
//! ISO 32000-1:2008 §9.7.4.2 gives the chain: a CIDFont's codes become CIDs
//! through the CMap, and CIDs become glyph indices through `CIDToGIDMap`. The
//! sfnt `cmap` is TrueType's own separate mechanism for mapping "character
//! codes to glyph indices" and has no part in that chain.
//!
//! The trap is that a TrueType CIDFont naturally carries a `cmap` table, so a
//! dispatch keyed on "does the embedded font have a Unicode cmap" sends CIDs
//! through a Unicode lookup, where they resolve to glyph 0 and paint nothing.
//! The renderer already guarded CIDFontType0 against exactly this; CIDFontType2
//! needed the same guard.
//!
//! Observed on pdf.js's `issue9262_reduced.pdf` — Identity-H, Identity
//! `CIDToGIDMap`, an MS Mincho TrueType Collection. All eight of its CIDs have
//! real outlines in the embedded font and seven painted nothing: the page inked
//! 0.0034 against MuPDF's 0.0898 and pdfium's 0.1070.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

fn be16(v: u16) -> [u8; 2] {
    v.to_be_bytes()
}

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// A minimal TrueType with three glyphs: 0 and 1 empty, 2 a filled box. Its
/// `cmap` maps only `'A'` (0x41) to glyph 1 — so it HAS a Unicode cmap, and
/// that cmap maps nothing to the code this test shows. Rendering CID 2 through
/// the cmap therefore paints nothing, while rendering it as GID 2 paints the
/// box. That difference is the whole test.
fn font_whose_cmap_disagrees_with_its_gids() -> Vec<u8> {
    // Glyph 2: one square contour.
    let mut glyf: Vec<u8> = Vec::new();
    glyf.extend(be16(1)); // numberOfContours
    glyf.extend(be16(50)); // xMin
    glyf.extend(be16(0)); // yMin
    glyf.extend(be16(450)); // xMax
    glyf.extend(be16(700)); // yMax
    glyf.extend(be16(3)); // endPtsOfContours[0]
    glyf.extend(be16(0)); // instructionLength
    glyf.extend([0x01, 0x01, 0x01, 0x01]); // flags: on-curve, long deltas
    for dx in [50i16, 400, 0, -400] {
        glyf.extend(dx.to_be_bytes());
    }
    for dy in [0i16, 0, 700, 0] {
        glyf.extend(dy.to_be_bytes());
    }

    // loca (short, offset/2): glyphs 0 and 1 empty, glyph 2 is all of glyf.
    let mut loca: Vec<u8> = Vec::new();
    loca.extend(be16(0));
    loca.extend(be16(0));
    loca.extend(be16(0));
    loca.extend(be16((glyf.len() / 2) as u16));

    let mut head: Vec<u8> = Vec::new();
    head.extend(be32(0x0001_0000));
    head.extend(be32(0));
    head.extend(be32(0));
    head.extend(be32(0x5F0F_3CF5)); // magicNumber
    head.extend(be16(0));
    head.extend(be16(1000)); // unitsPerEm
    head.extend([0u8; 16]);
    head.extend(be16(0));
    head.extend(be16(0));
    head.extend(be16(450));
    head.extend(be16(700));
    head.extend(be16(0));
    head.extend(be16(8));
    head.extend(be16(2));
    head.extend(be16(0)); // indexToLocFormat: short
    head.extend(be16(0));

    let mut hhea: Vec<u8> = Vec::new();
    hhea.extend(be32(0x0001_0000));
    hhea.extend(be16(800));
    hhea.extend((-200i16).to_be_bytes());
    hhea.extend(be16(0));
    hhea.extend(be16(500));
    hhea.extend(be16(0));
    hhea.extend(be16(0));
    hhea.extend(be16(450));
    hhea.extend(be16(1));
    hhea.extend(be16(0));
    hhea.extend(be16(0));
    hhea.extend([0u8; 8]);
    hhea.extend(be16(0));
    hhea.extend(be16(3)); // numberOfHMetrics

    let mut hmtx: Vec<u8> = Vec::new();
    for _ in 0..3 {
        hmtx.extend(be16(500));
        hmtx.extend(be16(0));
    }

    let mut maxp: Vec<u8> = Vec::new();
    maxp.extend(be32(0x0001_0000));
    maxp.extend(be16(3)); // numGlyphs
    maxp.extend([0u8; 26]);

    // cmap: a WINDOWS/Unicode (platform 3, encoding 1) format-4 subtable
    // mapping only U+0041 to glyph 1 (which is EMPTY). The platform matters:
    // the dispatch under test only prefers the cmap when a Unicode or Windows
    // subtable is present, so a Macintosh-Roman table would leave that branch
    // untaken and the test would prove nothing.
    let mut sub: Vec<u8> = Vec::new();
    sub.extend(be16(4)); // format
    sub.extend(be16(32)); // length: 14 header + 18 for two segments
    sub.extend(be16(0)); // language
    sub.extend(be16(4)); // segCountX2 (segCount = 2)
    sub.extend(be16(4)); // searchRange
    sub.extend(be16(1)); // entrySelector
    sub.extend(be16(0)); // rangeShift
    sub.extend(be16(0x0041)); // endCode[0]
    sub.extend(be16(0xFFFF)); // endCode[1]: required terminator segment
    sub.extend(be16(0)); // reservedPad
    sub.extend(be16(0x0041)); // startCode[0]
    sub.extend(be16(0xFFFF)); // startCode[1]
    sub.extend(be16(0xFFC0)); // idDelta[0]: 0x41 + (-64) = glyph 1
    sub.extend(be16(1)); // idDelta[1]: 0xFFFF + 1 = glyph 0
    sub.extend(be16(0)); // idRangeOffset[0]
    sub.extend(be16(0)); // idRangeOffset[1]

    let mut cmap: Vec<u8> = Vec::new();
    cmap.extend(be16(0)); // version
    cmap.extend(be16(1)); // numTables
    cmap.extend(be16(3)); // platformID: Windows
    cmap.extend(be16(1)); // encodingID: Unicode BMP
    cmap.extend(be32(12)); // subtable offset
    cmap.extend_from_slice(&sub);

    let tables: [(&[u8; 4], &Vec<u8>); 7] = [
        (b"cmap", &cmap),
        (b"glyf", &glyf),
        (b"head", &head),
        (b"hhea", &hhea),
        (b"hmtx", &hmtx),
        (b"loca", &loca),
        (b"maxp", &maxp),
    ];
    let num_tables = tables.len() as u16;
    let mut font: Vec<u8> = Vec::new();
    font.extend(be32(0x0001_0000));
    font.extend(be16(num_tables));
    let entry_selector = 15 - num_tables.leading_zeros() as u16;
    let search_range = (1u16 << entry_selector) * 16;
    font.extend(be16(search_range));
    font.extend(be16(entry_selector));
    font.extend(be16(num_tables * 16 - search_range));
    let mut offset = 12 + 16 * tables.len();
    for (tag, data) in &tables {
        font.extend_from_slice(*tag);
        font.extend(be32(0));
        font.extend(be32(offset as u32));
        font.extend(be32(data.len() as u32));
        offset += data.len().div_ceil(4) * 4;
    }
    for (_, data) in &tables {
        font.extend_from_slice(data);
        font.extend(std::iter::repeat_n(0u8, data.len().div_ceil(4) * 4 - data.len()));
    }
    font
}

/// Identity-H Type0 over a CIDFontType2 descendant with `/CIDToGIDMap
/// /Identity`, showing the single code 0x0002.
fn identity_cid_pdf() -> Vec<u8> {
    let font = font_whose_cmap_disagrees_with_its_gids();
    let content = b"BT /F1 40 Tf 10 10 Td <0002> Tj ET";

    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offs: Vec<usize> = Vec::new();
    let obj = |pdf: &mut Vec<u8>, offs: &mut Vec<usize>, body: &[u8]| {
        offs.push(pdf.len());
        pdf.extend_from_slice(body);
    };
    obj(&mut pdf, &mut offs, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    obj(
        &mut pdf,
        &mut offs,
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 60] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
    );
    let mut o4 = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o4);
    obj(
        &mut pdf,
        &mut offs,
        b"5 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /Test \
          /Encoding /Identity-H /DescendantFonts [6 0 R] >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"6 0 obj\n<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Test \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /FontDescriptor 7 0 R /DW 500 /W [2 [500]] /CIDToGIDMap /Identity >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"7 0 obj\n<< /Type /FontDescriptor /FontName /Test /Flags 4 \
          /FontBBox [0 0 450 700] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>\nendobj\n",
    );
    let mut o8 = format!("8 0 obj\n<< /Length {} /Length1 {} >>\nstream\n", font.len(), font.len())
        .into_bytes();
    o8.extend_from_slice(&font);
    o8.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o8);

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offs.len() + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f\r\n");
    for off in &offs {
        pdf.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offs.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_cid_paints_its_own_glyph_not_a_cmap_lookup() {
    let doc = PdfDocument::from_bytes(identity_cid_pdf()).expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8();
    let ink = px.pixels().filter(|p| p[0] < 128).count();
    assert!(
        ink > 100,
        "CID 2 must paint glyph 2's box; got {ink} inked pixels. The font's own \
         cmap maps nothing to U+0002, so a cmap lookup resolves to glyph 0 and \
         paints nothing — which is what an empty page here means"
    );
}

#[test]
fn test_fixture_font_really_does_carry_a_cmap() {
    // Guards the test above from passing vacuously. It only discriminates the
    // two dispatch paths while the embedded font HAS a Unicode cmap — that is
    // what makes the wrong branch attractive. If this font ever loses its cmap
    // table, the test above proves nothing.
    let font = font_whose_cmap_disagrees_with_its_gids();
    assert!(
        font.windows(4).any(|w| w == b"cmap".as_slice()),
        "the fixture font must carry a cmap table"
    );
    // And the encoding record must be Windows / Unicode-BMP (platform 3,
    // encoding 1). A Macintosh-Roman table does not make the dispatch prefer
    // the cmap, so the test above would reach the right branch for the wrong
    // reason and pass whether or not the defect is present.
    assert!(
        font.windows(4)
            .any(|w| w == [0x00, 0x03, 0x00, 0x01].as_slice()),
        "the fixture's cmap must declare platform 3 / encoding 1"
    );
}
