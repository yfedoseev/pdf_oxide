//! A `/Differences` name that is a glyph index (`/g3`) is read through the
//! embedded TrueType's own `cmap`, so the word separator it encodes survives.
//!
//! pdf.js's `TAMReview.pdf` page 2 encodes the space of its diagram
//! labels as code 0x02 with `/Differences [2 /g3 …]`. `g3` is not an Adobe
//! Glyph List name and carries no `uniXXXX` codepoint, so the code decoded
//! to nothing and vanished; the two words it separated abut exactly in page
//! space, so no geometric gap remained for the separator rule to find, and
//! `System Features` read `SystemFeatures` — four token types MuPDF,
//! pdfminer, pypdf and poppler all report.
//!
//! The name is not opaque. `gN`, `glyphN`, `GN` and `indexN` are the glyph-
//! index names TrueType subsetters write when a glyph has no PostScript
//! name, and glyph N's meaning is whatever the font's own `cmap` maps to it:
//! §9.6.6.4 (`docs/spec/pdf.md`) has the reader resolve a simple TrueType
//! font's codes through that table when the name route fails. Here glyph 3
//! is the font's space.
//!
//! The fixture is a four-glyph TrueType built in code whose `cmap` maps
//! U+0020 to glyph 3; the control shows the same string through a font
//! whose `/Differences` names `/space` outright.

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
fn truetype_with_space_at_glyph_3(map_b: bool) -> Vec<u8> {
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
    // loca (short, offset/2): glyphs 0, 1 and 3 empty, glyph 2 the box.
    let mut loca: Vec<u8> = Vec::new();
    loca.extend(be16(0));
    loca.extend(be16(0));
    loca.extend(be16(0));
    loca.extend(be16((glyf.len() / 2) as u16));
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
    hhea.extend(be16(4)); // numberOfHMetrics

    let mut hmtx: Vec<u8> = Vec::new();
    for _ in 0..4 {
        hmtx.extend(be16(500));
        hmtx.extend(be16(0));
    }

    let mut maxp: Vec<u8> = Vec::new();
    maxp.extend(be32(0x0001_0000));
    maxp.extend(be16(4)); // numGlyphs
    maxp.extend([0u8; 26]);

    // cmap: a WINDOWS/Unicode (platform 3, encoding 1) format-4 subtable
    // mapping only U+0041 to glyph 1 (which is EMPTY). The platform matters:
    // the dispatch under test only prefers the cmap when a Unicode or Windows
    // subtable is present, so a Macintosh-Roman table would leave that branch
    // untaken and the test would prove nothing.
    // cmap: a Windows/Unicode format-4 subtable mapping U+0020 -> glyph 3,
    // U+0041 -> glyph 1 and U+0042 -> glyph 2: the space is the font's third
    // glyph, which is what `/g3` in a `/Differences` array names.
    let mut sub: Vec<u8> = Vec::new();
    sub.extend(be16(4)); // format
    sub.extend(be16(16 + 8 * 4)); // length: 16 header + 4 segments x 4 arrays x 2
    sub.extend(be16(0)); // language
    sub.extend(be16(8)); // segCountX2 (segCount = 4)
    sub.extend(be16(8)); // searchRange
    sub.extend(be16(2)); // entrySelector
    sub.extend(be16(0)); // rangeShift
    for end in [0x0020u16, 0x0041, 0x0042, 0xFFFF] {
        sub.extend(be16(end)); // endCode
    }
    sub.extend(be16(0)); // reservedPad
    for start in [0x0020u16, 0x0041, 0x0042, 0xFFFF] {
        sub.extend(be16(start)); // startCode
    }
    // idDelta: code + delta = glyph (mod 65536)
    sub.extend((3i16 - 0x20).to_be_bytes()); // U+0020 -> 3
    sub.extend((1i16 - 0x41).to_be_bytes()); // U+0041 -> 1
                                             // With `map_b` false, U+0042 maps to glyph 0: glyph 2 is then a drawn
                                             // glyph the cmap gives no meaning to.
    sub.extend(if map_b {
        (2i16 - 0x42).to_be_bytes()
    } else {
        (0i16 - 0x42).to_be_bytes()
    });
    sub.extend(be16(1)); // terminator -> glyph 0
    for _ in 0..4 {
        sub.extend(be16(0)); // idRangeOffset
    }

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

fn pdf_with(differences: &str, map_b: bool) -> Vec<u8> {
    let font = truetype_with_space_at_glyph_3(map_b);
    let content = b"BT /F1 24 Tf 20 100 Td (A\x02B) Tj ET\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            content.as_slice(),
            b"\nendstream",
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Synth /FirstChar 2 /LastChar 66 \
             /Widths [500 {} 500 500] /FontDescriptor 6 0 R \
             /Encoding << /Type /Encoding /Differences [{differences}] >> >>",
            "0 ".repeat(62).trim_end()
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+Synth /Flags 4 /FontBBox [0 0 500 700] \
           /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", font.len()).as_bytes(),
            font.as_slice(),
            b"\nendstream",
        ]
        .concat(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn text_of(differences: &str) -> String {
    text_of_font(differences, true)
}

fn text_of_font(differences: &str, map_b: bool) -> String {
    let doc = PdfDocument::from_bytes(pdf_with(differences, map_b)).expect("open");
    doc.extract_text(0).unwrap_or_default()
}

#[test]
fn test_a_glyph_index_name_reads_through_the_fonts_cmap() {
    let text = text_of("2 /g3 65 /A /B");
    assert!(
        text.contains("A B"),
        "code 2 is /g3, glyph 3 is the font's space, so the words are separated.\nGot: {text:?}"
    );
}

#[test]
fn test_a_named_space_is_the_control() {
    let text = text_of("2 /space 65 /A /B");
    assert!(text.contains("A B"), "Got: {text:?}");
}

#[test]
fn test_a_blank_glyph_that_advances_is_a_space_even_without_a_cmap_entry() {
    // Glyph 0 has no outline and a 500-unit advance, and no code maps to it
    // in the cmap. A glyph that marks nothing and moves the pen is a space by
    // construction — the CFF case, where there is no cmap to ask at all.
    let text = text_of("2 /g0 65 /A /B");
    assert!(text.contains("A B"), "Got: {text:?}");
}

#[test]
fn test_a_drawn_glyph_the_cmap_does_not_map_still_yields_nothing() {
    // Glyph 2 is the box, and this cmap maps no code to it: the name names a
    // glyph the font gives no character for, and it draws, so it is not a
    // space either. Inventing a character would be the old defect in reverse.
    let text = text_of_font("2 /g2 65 /A /B", false);
    assert!(text.contains("AB"), "Got: {text:?}");
}
