//! An Identity CIDFont's own glyph names come before reading a CID as Unicode.
//!
//! ISO 32000-1 §9.10.2: with no ToUnicode and no predefined CMap, "there is
//! no way to determine what the character code represents"; any reading is
//! the reader's guess. For an Adobe-Identity CIDFont whose embedded program
//! has no Unicode cmap, the CID was read as a code point before the
//! program's own glyph names were consulted, so a subset's CID 0x24 named
//! `A` read `$`. The names now come first, and a font read by the guess is
//! reported.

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
fn truetype_without_cmap(named: bool) -> Vec<u8> {
    const N: u16 = 0x26;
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

    // loca (short, offset/2): every glyph empty but the last, which is all
    // of glyf.
    let mut loca: Vec<u8> = Vec::new();
    for _ in 0..N {
        loca.extend(be16(0));
    }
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
    hhea.extend(be16(N)); // numberOfHMetrics

    let mut hmtx: Vec<u8> = Vec::new();
    for _ in 0..N {
        hmtx.extend(be16(500));
        hmtx.extend(be16(0));
    }

    let mut maxp: Vec<u8> = Vec::new();
    maxp.extend(be32(0x0001_0000));
    maxp.extend(be16(N)); // numGlyphs
    maxp.extend([0u8; 26]);

    // post: version 2.0 naming glyphs 0x24 and 0x25 `A` and `B` (custom name
    // indices 258 and 259), every other glyph `.notdef`; or, unnamed, version
    // 3.0, which carries no names at all.
    let mut post: Vec<u8> = Vec::new();
    post.extend(be32(if named { 0x0002_0000 } else { 0x0003_0000 }));
    post.extend(be32(0)); // italicAngle
    post.extend(be16(0)); // underlinePosition
    post.extend(be16(0)); // underlineThickness
    post.extend(be32(0)); // isFixedPitch
    post.extend([0u8; 16]); // min/max mem
    if named {
        post.extend(be16(N));
        for g in 0..N {
            post.extend(be16(match g {
                0x24 => 258,
                0x25 => 259,
                _ => 0,
            }));
        }
        post.push(1);
        post.extend_from_slice(b"A");
        post.push(1);
        post.extend_from_slice(b"B");
    }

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

fn identity_cid_pdf(named: bool) -> Vec<u8> {
    let font = truetype_without_cmap(named);
    let content = b"BT /F1 40 Tf 10 10 Td <00240025> Tj ET";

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
fn test_embedded_glyph_names_come_before_the_cid_guess() {
    let doc = PdfDocument::from_bytes(identity_cid_pdf(true)).expect("parses");
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.trim(), "AB", "{text:?}");
}

/// **The control.** A program with no names leaves only the guess, which is
/// read as before and reported.
#[test]
fn test_a_font_read_by_the_cid_guess_is_reported() {
    let doc = PdfDocument::from_bytes(identity_cid_pdf(false)).expect("parses");
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.trim(), "$%", "{text:?}");
    let reported = doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("/Test") && w.spec_section == Some("9.10.2"));
    assert!(reported, "{:?}", doc.structured_warnings());
}
