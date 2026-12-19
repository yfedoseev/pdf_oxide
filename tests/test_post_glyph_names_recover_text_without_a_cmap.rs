//! An embedded subset's `post` glyph names recover a CID's Unicode when the
//! font carries no `cmap` at all (§9.10.2 Priority 3c).
//!
//! The Priority 3c fallback — embedded `post`/charset glyph name → Adobe
//! Glyph List — exists, by its own comment, for "PowerPoint/Acrobat-exported
//! Type0 Identity-H subset fonts that strip the Unicode `cmap` but keep
//! `post` Format 2 names". It sat inside `if let Some(tt_cmap) = …`, so it ran
//! only when the font *had* a cmap and that cmap missed: the cmap-stripped
//! subset it was written for never reached it, and its bullets and ligatures
//! fell through to CID-as-Unicode — U+0001 and U+0002, which are dropped.
//!
//! A three-glyph TrueType built in code with a `post` 2.0 table naming glyph 1
//! `bullet` and glyph 2 `fi`, and no `cmap`; an Identity-H Type0 shows CIDs 1
//! and 2. The extraction must read `•` and `fi`.

use pdf_oxide::document::PdfDocument;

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
fn truetype_with_post_names_and_no_cmap() -> Vec<u8> {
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

    // post format 2.0: glyph 0 is the standard `.notdef` (index 0), glyph 1
    // and 2 carry custom names `bullet` and `fi` (indices 258 and 259). No
    // cmap table at all — the shape of a PowerPoint/Acrobat subset that
    // strips the Unicode cmap but keeps the names.
    let mut post: Vec<u8> = Vec::new();
    post.extend(be32(0x0002_0000)); // version 2.0
    post.extend(be32(0)); // italicAngle
    post.extend(be16(0)); // underlinePosition
    post.extend(be16(0)); // underlineThickness
    post.extend(be32(0)); // isFixedPitch
    post.extend([0u8; 16]); // min/max mem
    post.extend(be16(3)); // numGlyphs
    post.extend(be16(0)); // glyph 0 -> .notdef
    post.extend(be16(258)); // glyph 1 -> first custom name
    post.extend(be16(259)); // glyph 2 -> second custom name
    post.push(6);
    post.extend_from_slice(b"bullet");
    post.push(2);
    post.extend_from_slice(b"fi");

    let tables: [(&[u8; 4], &Vec<u8>); 7] = [
        (b"glyf", &glyf),
        (b"head", &head),
        (b"hhea", &hhea),
        (b"hmtx", &hmtx),
        (b"loca", &loca),
        (b"maxp", &maxp),
        (b"post", &post),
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

fn identity_cid_pdf() -> Vec<u8> {
    let font = truetype_with_post_names_and_no_cmap();
    let content = b"BT /F1 40 Tf 10 10 Td <00010002> Tj ET";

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
          /FontDescriptor 7 0 R /DW 500 /CIDToGIDMap /Identity >>\nendobj\n",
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
fn test_post_names_recover_text_when_the_cmap_is_stripped() {
    let doc = PdfDocument::from_bytes(identity_cid_pdf()).expect("parses");
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(
        text.contains('\u{2022}'),
        "glyph 1 is named `bullet` in the embedded post table; with no cmap that name is \
         the only route to U+2022.\nGot: {text:?}"
    );
    assert!(
        text.contains("fi") || text.contains('\u{FB01}'),
        "glyph 2 is named `fi`; got {text:?}"
    );
}

#[test]
fn test_fixture_font_really_has_no_cmap() {
    let font = truetype_with_post_names_and_no_cmap();
    assert!(
        !font.windows(4).any(|w| w == b"cmap".as_slice()),
        "the fixture must carry no cmap, or the test proves nothing"
    );
    assert!(font.windows(4).any(|w| w == b"post".as_slice()));
}
