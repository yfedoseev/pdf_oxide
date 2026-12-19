//! A symbolic TrueType subset whose codes have no Unicode is not read as
//! Latin text.
//!
//! Quartz writes a figure label's font as a symbolic TrueType subset
//! (`/Flags 4`, no `/Encoding`) whose only `cmap` subtable is a Macintosh
//! (1,0) table assigning codes 33, 34, 35 … to glyphs in order of first
//! use, whose `post` table carries no names, and whose `/ToUnicode` CMap
//! declares a codespace and no `bfchar` or `bfrange` — the producer saying
//! it knows no Unicode for these codes. §9.10.2's three methods all fail on
//! such a font: the ToUnicode maps nothing, a symbolic font's `/Encoding` is
//! absent by design and its built-in encoding is the (1,0) table, which
//! yields glyph indices and not names, and there are no names to look up.
//! The extractor then read each code as the Latin character of its byte
//! value and a page of pdf.js's `comments.pdf` carried
//! `?>9@AJ.D<F@-<>2.@A:0>#3$4,56#` — a substitution cipher of the labels —
//! interleaved with its body text, where poppler and MuPDF emit nothing.
//!
//! When no method yields a mapping the byte is not a character. The run is
//! not extracted, and the loss is reported once per font as a `Font`
//! warning so that it is not silent.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn be16(v: u16) -> [u8; 2] {
    v.to_be_bytes()
}

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// A minimal TrueType font: glyph 0 empty, glyph 1 a box, and a single
/// byte-indexed cmap subtable (platform 1, encoding 0, format 0) that maps
/// codes 33, 34 and 35 — assigned in order of first use, as a Quartz subset
/// assigns them — to glyph 1. No `post` names, no Unicode subtable.
fn cipher_subset_font() -> Vec<u8> {
    // glyf: glyph 0 is empty (zero bytes). Glyph 1 is one square contour,
    // four on-curve points, 16-bit deltas.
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

    // loca (short format, offset/2): glyph 0 empty, glyph 1 = all of glyf.
    let mut loca: Vec<u8> = Vec::new();
    loca.extend(be16(0));
    loca.extend(be16(0));
    loca.extend(be16((glyf.len() / 2) as u16));

    let mut head: Vec<u8> = Vec::new();
    head.extend(be32(0x0001_0000)); // version
    head.extend(be32(0)); // fontRevision
    head.extend(be32(0)); // checkSumAdjustment
    head.extend(be32(0x5F0F_3CF5)); // magicNumber
    head.extend(be16(0)); // flags
    head.extend(be16(1000)); // unitsPerEm
    head.extend([0u8; 16]); // created + modified
    head.extend(be16(0)); // xMin
    head.extend(be16(0)); // yMin
    head.extend(be16(450)); // xMax
    head.extend(be16(700)); // yMax
    head.extend(be16(0)); // macStyle
    head.extend(be16(8)); // lowestRecPPEM
    head.extend(be16(2)); // fontDirectionHint
    head.extend(be16(0)); // indexToLocFormat: short
    head.extend(be16(0)); // glyphDataFormat

    let mut hhea: Vec<u8> = Vec::new();
    hhea.extend(be32(0x0001_0000)); // version
    hhea.extend(be16(800)); // ascender
    hhea.extend((-200i16).to_be_bytes()); // descender
    hhea.extend(be16(0)); // lineGap
    hhea.extend(be16(500)); // advanceWidthMax
    hhea.extend(be16(0)); // minLeftSideBearing
    hhea.extend(be16(0)); // minRightSideBearing
    hhea.extend(be16(450)); // xMaxExtent
    hhea.extend(be16(1)); // caretSlopeRise
    hhea.extend(be16(0)); // caretSlopeRun
    hhea.extend(be16(0)); // caretOffset
    hhea.extend([0u8; 8]); // reserved
    hhea.extend(be16(0)); // metricDataFormat
    hhea.extend(be16(2)); // numberOfHMetrics

    let mut hmtx: Vec<u8> = Vec::new();
    for _ in 0..2 {
        hmtx.extend(be16(500)); // advanceWidth
        hmtx.extend(be16(0)); // leftSideBearing
    }

    let mut maxp: Vec<u8> = Vec::new();
    maxp.extend(be32(0x0001_0000)); // version
    maxp.extend(be16(2)); // numGlyphs
    maxp.extend([0u8; 26]); // limits, unused by the parser

    // cmap: version 0, one encoding record → format 0 subtable mapping
    // codes 33..=35 → glyph 1.
    let mut cmap: Vec<u8> = Vec::new();
    cmap.extend(be16(0)); // version
    cmap.extend(be16(1)); // numTables
    cmap.extend(be16(1)); // platformID: Macintosh
    cmap.extend(be16(0)); // encodingID: Roman
    cmap.extend(be32(12)); // subtable offset
    cmap.extend(be16(0)); // format 0
    cmap.extend(be16(262)); // length
    cmap.extend(be16(0)); // language
    let mut glyph_ids = [0u8; 256];
    for code in 33..=35 {
        glyph_ids[code] = 1;
    }
    cmap.extend(glyph_ids);

    // Assemble the sfnt: table records sorted by tag.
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
    font.extend(be32(0x0001_0000)); // sfnt version
    font.extend(be16(num_tables));
    let entry_selector = 15 - num_tables.leading_zeros() as u16; // floor(log2 n)
    let search_range = (1u16 << entry_selector) * 16;
    font.extend(be16(search_range));
    font.extend(be16(entry_selector));
    font.extend(be16(num_tables * 16 - search_range));

    let mut offset = 12 + 16 * tables.len();
    for (tag, data) in &tables {
        font.extend_from_slice(*tag);
        font.extend(be32(0)); // checksum: not verified by the parser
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

/// One page showing codes 33, 34, 35 in the cipher font beside a line of
/// Helvetica, with a `/ToUnicode` that declares a codespace and no mappings.
fn cipher_pdf() -> Vec<u8> {
    let font = cipher_subset_font();
    let to_unicode = b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
        /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
        1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
        endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend";
    let content = b"BT /F1 24 Tf 20 100 Td (!\"#) Tj ET\nBT /F2 12 Tf 20 60 Td (Body text in Helvetica) Tj ET";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] \
           /Resources << /Font << /F1 4 0 R /F2 8 0 R >> >> /Contents 9 0 R >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /BTMOLE+CipherSans /FirstChar 33 /LastChar 35 \
           /Widths [500 500 500] /FontDescriptor 5 0 R /ToUnicode 7 0 R >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /BTMOLE+CipherSans /Flags 4 /FontBBox [0 0 450 700] \
           /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 6 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} /Length1 {} >>\nstream\n", font.len(), font.len()).into_bytes(),
            font,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [
            format!("<< /Length {} >>\nstream\n", to_unicode.len()).into_bytes(),
            to_unicode.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter_mut().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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
fn test_codes_without_unicode_are_not_read_as_their_byte_values() {
    let doc = PdfDocument::from_bytes(cipher_pdf()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.contains("Body text in Helvetica"),
        "the page's real text must survive:\n{text:?}"
    );
    assert!(
        !text.contains('!') && !text.contains('"') && !text.contains('#'),
        "codes with no Unicode were read as the Latin characters of their byte \
         values:\n{text:?}"
    );
}

#[test]
fn test_the_loss_is_reported_once_as_a_font_warning() {
    let doc = PdfDocument::from_bytes(cipher_pdf()).expect("opens");
    let _ = doc.extract_text(0).expect("text");
    let warnings: Vec<_> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::Font && w.message.contains("CipherSans"))
        .collect();
    assert_eq!(
        warnings.len(),
        1,
        "one Font warning names the font whose codes have no Unicode; got {warnings:?}"
    );
    assert_eq!(warnings[0].spec_section, Some("9.10.2"));
}
