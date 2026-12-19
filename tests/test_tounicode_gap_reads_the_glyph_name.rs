//! A composite font's glyph that its ToUnicode CMap leaves out reads by the
//! embedded program's glyph name.
//!
//! ISO 32000-1 §9.10.2 gives its methods in priority order. A Type0 font
//! whose ToUnicode CMap omits one code (a producer that left the line-break
//! hyphen out), under a CMap that is not a registered collection's, read that
//! code as U+FFFD. The embedded program still names the glyph: `hyphen`
//! through the Adobe Glyph List is `-`, which is how pdf.js reads it.

use pdf_oxide::document::PdfDocument;

fn be16(v: u16) -> [u8; 2] {
    v.to_be_bytes()
}

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// A minimal TrueType of 0x26 glyphs, its `post` table naming glyph 0x24
/// `A` and glyph 0x25 `hyphen`, with no Unicode cmap.
fn truetype_with_names() -> Vec<u8> {
    let named = true;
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
        post.push(6);
        post.extend_from_slice(b"hyphen");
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

/// Codes `<01>` and `<02>` select CIDs 0x24 and 0x25 through an embedded
/// CMap; the ToUnicode CMap maps `<01>` alone.
fn pdf() -> Vec<u8> {
    let font = truetype_with_names();
    let encoding = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
/CIDSystemInfo << /Registry (Adobe) /Ordering (Test) /Supplement 0 >> def \
/CMapName /Test-H def /CMapType 1 def \
1 begincodespacerange <01> <02> endcodespacerange \
1 begincidrange <01> <02> 36 endcidrange \
endcmap CMapName currentdict /CMap defineresource pop end end";
    let to_unicode = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
/CMapName /Test-UCS def /CMapType 2 def \
1 begincodespacerange <01> <02> endcodespacerange \
1 beginbfchar <01> <0041> endbfchar \
endcmap CMapName currentdict /CMap defineresource pop end end";
    let content = b"BT /F1 40 Tf 10 10 Td <010201> Tj ET";

    let streams: [(&str, &[u8]); 4] = [
        ("", content),
        ("/Length1 LEN ", &font),
        ("/Type /CMap /CMapName /Test-H /CIDSystemInfo << /Registry (Adobe) /Ordering (Test) /Supplement 0 >> ", encoding),
        ("", to_unicode),
    ];
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 60] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        Vec::new(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Test /Encoding 9 0 R \
          /DescendantFonts [6 0 R] /ToUnicode 10 0 R >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Test \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Test) /Supplement 0 >> \
          /FontDescriptor 7 0 R /DW 500 /CIDToGIDMap /Identity >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /Test /Flags 4 \
          /FontBBox [0 0 450 700] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>"
            .to_vec(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    for (slot, (extra, data)) in [4usize, 8, 9, 10].into_iter().zip(streams) {
        let extra = extra.replace("LEN", &data.len().to_string());
        let mut o = format!("<< {extra}/Length {} >>\nstream\n", data.len()).into_bytes();
        o.extend_from_slice(data);
        o.extend_from_slice(b"\nendstream");
        objects[slot - 1] = o;
    }
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

#[test]
fn test_a_code_the_tounicode_leaves_out_reads_by_its_glyph_name() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let chars: String = doc
        .extract_chars(0)
        .unwrap()
        .iter()
        .map(|c| c.char)
        .collect();
    assert_eq!(chars, "A-A");
    assert!(doc.extract_text(0).unwrap().contains("A-A"));
}
