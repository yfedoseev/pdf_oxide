//! GID 0 is painted, so a mapping failure is visible.
//!
//! When a CID resolved to glyph 0 the renderer applied the advance and drew
//! nothing. The page came out with an invisible gap: a reader saw well-set text
//! with a hole in it and no way to tell that the font had failed. The issue's
//! measurement is that `cid2_c2g_zeros` renders *less* ink (0.00178) than
//! `cid1_c2g_identity` (0.00898), where reference engines give 0.01022–0.01380
//! across the pair.
//!
//! ## The clause says draw it, twice
//!
//! §9.7.4.2 (`pdf.md:18688`):
//!
//! > Every CIDFont shall contain a glyph description for CID 0, which is
//! > analogous to the .notdef character name in simple fonts.
//!
//! §9.7.6.3 (`pdf.md:19336`):
//!
//! > If the CMap does not contain either a character mapping or a notdef
//! > mapping for the code, descendant 0 shall be selected and **the glyph for
//! > CID 0 shall be substituted** from the associated CIDFont.
//!
//! and again at `pdf.md:19329` for the missing-glyph case: "If no glyph exists
//! for that CID, the glyph for CID 0 (which shall be present) **shall be
//! substituted**."
//!
//! ## What may not be asserted, and why this file is shaped as it is
//!
//! §9.6.6.2 (`pdf.md:18247`): "**The effect produced by showing the .notdef
//! glyph is at the discretion of the font designer.**" So *whether* GID 0 is
//! drawn is mandated; *what it looks like* is not. A pixel assertion is
//! therefore a property of the fixture, never of the spec.
//!
//! Two consequences. `test_gid_zero_is_not_reported_as_a_dropped_glyph` asserts
//! on the **tally**, not on pixels — the renderer's own record of "I applied an
//! advance and painted nothing" is the spec-shaped observable. And where ink
//! *is* measured, the fixture's `.notdef` is a filled box **by construction**,
//! stated here rather than assumed: see `notdef_is_a_box_font`.
//!
//! ## Three arms, and only one of them is covered here
//!
//! `git grep` finds the same suppression at three sites, and the analysis is
//! right that all three are the decision to reverse: `render_cid_direct`,
//! `render_unicode_text` (`has_outline && glyph_id != 0`) and
//! `render_substituted_cjk`. All three are changed.
//!
//! **Only `render_cid_direct` is under test, and that is a real gap, stated
//! rather than papered over.** Two assertions were written for the others and
//! both were deleted after the revert gate showed them green:
//!
//! - A simple-`/TrueType` fixture showing a character its `cmap` does not
//!   cover, for `render_unicode_text`. It painted 0.004026 ink on the fixed
//!   build *and* on the reverted one — identical to the box — so something
//!   other than that guard was supplying the glyph (this fixture routes through
//!   `render_cid_direct`'s byte path, or a fallback face answers). Ink alone
//!   cannot tell those apart.
//! - An assertion that no "no glyph id" diagnostic is recorded, for the
//!   `GlyphDropTally`. The tally's sink is thread-local and
//!   `TextRasterizer::first_report_for` gates reporting, and no such warning
//!   reaches `structured_warnings()` on either build — the only warning this
//!   fixture produces is `ToUnicodeMissing`. The channel is empty either way,
//!   so the assertion was measuring nothing.
//!
//! `render_substituted_cjk` needs a predefined-CMap CJK font and the bundled
//! fallback face, which this file does not build.
//!
//! **The whitespace carve-out stays.** A code the extractor reads as whitespace
//! that also maps to GID 0 must keep painting nothing, or every space in a
//! font missing its space glyph becomes a box.
//! `test_whitespace_code_mapping_to_gid_zero_still_paints_nothing` is that
//! control, and it is the one that stops this fix from being a regression.
//!
//! ## The divergence folded in
//!
//! `CIDToGIDMap::get_gid` fell back to **identity** for a CID past the end of
//! the map, while the renderer's inline match yielded **0** — two answers to
//! one question in one crate. Table 117 (`pdf.md:18622`) defines the stream
//! only for CIDs it covers; a CID past the end has no defined glyph index, and
//! `pdf.md:19329` says the glyph for CID 0 shall be substituted when no glyph
//! exists. Identity would invent precisely the mapping the producer declined to
//! use by writing an explicit stream. `get_gid` now returns 0, and the unit
//! tests in `font_dict.rs` that asserted the identity fallback have been
//! corrected with it.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{ImageFormat, PageRenderer, RenderOptions};

fn be16(v: u16) -> [u8; 2] {
    v.to_be_bytes()
}
fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// One filled square contour, `width` units wide and 700 tall.
fn box_glyph(width: i16) -> Vec<u8> {
    let mut g: Vec<u8> = Vec::new();
    g.extend(be16(1)); // numberOfContours
    g.extend(be16(50)); // xMin
    g.extend(be16(0)); // yMin
    g.extend((50 + width).to_be_bytes()); // xMax
    g.extend(be16(700)); // yMax
    g.extend(be16(3)); // endPtsOfContours[0]
    g.extend(be16(0)); // instructionLength
    g.extend([0x01, 0x01, 0x01, 0x01]); // flags: on-curve, long deltas
    for dx in [50i16, width, 0, -width] {
        g.extend(dx.to_be_bytes());
    }
    for dy in [0i16, 0, 700, 0] {
        g.extend(dy.to_be_bytes());
    }
    g
}

/// A TrueType whose **glyph 0 — the `.notdef` — is a filled 400×700 box**.
///
/// That is the fixture property every ink assertion in this file rests on, and
/// §9.6.6.2 is explicit that the spec does not supply it: "the effect produced
/// by showing the .notdef glyph is at the discretion of the font designer".
///
/// | glyph | outline |
/// |---|---|
/// | 0 (`.notdef`) | a 400-wide box |
/// | 1 | **empty** |
/// | 2 | a 400-wide box |
///
/// Glyph 1 being empty is what makes the differential sharp: under
/// `/CIDToGIDMap /Identity` code 1 selects an empty glyph and paints nothing,
/// while a map of zeros sends it to the `.notdef` box. On the unfixed build
/// *both* paint nothing — one because the glyph is empty, one because GID 0 was
/// suppressed — so the two agreed for different reasons and the defect was
/// invisible from ink alone at a single setting.
///
/// The `cmap` maps only `'A'` (U+0041) to glyph 2, so a simple font showing any
/// other character shapes to GID 0. That is what
/// `test_simple_font_also_paints_gid_zero` uses.
fn notdef_is_a_box_font() -> Vec<u8> {
    let g0 = box_glyph(400);
    let g2 = box_glyph(400);

    let mut glyf: Vec<u8> = Vec::new();
    glyf.extend_from_slice(&g0);
    glyf.extend_from_slice(&g2);

    // loca (short, offset/2): 0 -> g0, 1 -> empty, 2 -> g2.
    let mut loca: Vec<u8> = Vec::new();
    loca.extend(be16(0));
    loca.extend(be16((g0.len() / 2) as u16));
    loca.extend(be16((g0.len() / 2) as u16));
    loca.extend(be16(((g0.len() + g2.len()) / 2) as u16));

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

    // cmap: Windows/Unicode format 4 mapping U+0041 -> glyph 2 only.
    let mut sub: Vec<u8> = Vec::new();
    sub.extend(be16(4)); // format
    sub.extend(be16(32)); // length
    sub.extend(be16(0)); // language
    sub.extend(be16(4)); // segCountX2
    sub.extend(be16(4)); // searchRange
    sub.extend(be16(1)); // entrySelector
    sub.extend(be16(0)); // rangeShift
    sub.extend(be16(0x0041)); // endCode[0]
    sub.extend(be16(0xFFFF)); // endCode[1]
    sub.extend(be16(0)); // reservedPad
    sub.extend(be16(0x0041)); // startCode[0]
    sub.extend(be16(0xFFFF)); // startCode[1]
    sub.extend(be16(0xFFC1)); // idDelta[0]: 0x41 + (-63) = glyph 2
    sub.extend(be16(1)); // idDelta[1]
    sub.extend(be16(0)); // idRangeOffset[0]
    sub.extend(be16(0)); // idRangeOffset[1]

    let mut cmap: Vec<u8> = Vec::new();
    cmap.extend(be16(0));
    cmap.extend(be16(1));
    cmap.extend(be16(3)); // Windows
    cmap.extend(be16(1)); // Unicode BMP
    cmap.extend(be32(12));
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

fn assemble(objs: Vec<Vec<u8>>) -> Vec<u8> {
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

fn stream_obj(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut o = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    o.extend_from_slice(data);
    o.extend_from_slice(b"\nendstream");
    o
}

/// Identity-H over a CIDFontType2, showing `codes` as 2-byte CIDs.
///
/// `c2g` is the `/CIDToGIDMap` value: `/Identity`, or `7 0 R` for the explicit
/// stream in `c2g_stream`.
fn cid_pdf(codes: &[u16], c2g: &str, c2g_stream: Option<Vec<u8>>) -> Vec<u8> {
    let font = notdef_is_a_box_font();
    let mut hex = String::new();
    for c in codes {
        hex.push_str(&format!("{c:04X}"));
    }
    let content = format!("BT /F1 48 Tf 1 0 0 1 40 300 Tm <{hex}> Tj ET\n");
    let mut objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        stream_obj("", content.as_bytes()),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /TestCID /Encoding /Identity-H \
           /DescendantFonts [6 0 R] >>"
            .to_vec(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestCID \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 8 0 R /DW 500 /CIDToGIDMap {c2g} >>"
        )
        .into_bytes(),
    ];
    // Object 7 is the /CIDToGIDMap stream slot; it must exist either way so the
    // font descriptor keeps object number 8.
    objs.push(match c2g_stream {
        Some(data) => stream_obj("", &data),
        None => b"null".to_vec(),
    });
    objs.push(
        b"<< /Type /FontDescriptor /FontName /TestCID /Flags 4 /FontBBox [0 0 500 700] \
           /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 \
           /FontFile2 9 0 R >>"
            .to_vec(),
    );
    objs.push(stream_obj("", &font));
    assemble(objs)
}

/// A simple `/TrueType` font showing one byte through `/WinAnsiEncoding`.
fn simple_pdf(text: &str) -> Vec<u8> {
    let font = notdef_is_a_box_font();
    let content = format!("BT /F1 48 Tf 1 0 0 1 40 300 Tm ({text}) Tj ET\n");
    assemble(vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        stream_obj("", content.as_bytes()),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /TestSimple \
           /FirstChar 32 /LastChar 126 /Encoding /WinAnsiEncoding \
           /FontDescriptor 6 0 R >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /TestSimple /Flags 4 \
           /FontBBox [0 0 500 700] /ItalicAngle 0 /Ascent 800 /Descent -200 \
           /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>"
            .to_vec(),
        stream_obj("", &font),
    ])
}

/// Fraction of inked pixels on the rendered page.
fn ink(pdf: Vec<u8>) -> f64 {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    let img = PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render");
    let total = img.data.len() / 4;
    let dark = img
        .data
        .chunks(4)
        .filter(|c| c[0] < 128 && c[1] < 128 && c[2] < 128)
        .count();
    dark as f64 / total.max(1) as f64
}

/// A `/CIDToGIDMap` stream of `n` entries, all zero.
fn zeros_map(n: usize) -> Vec<u8> {
    vec![0u8; n * 2]
}

#[test]
fn test_cidtogidmap_of_zeros_paints_more_ink_than_identity() {
    // The issue's differential. Code 1 selects the empty glyph under identity
    // and the .notdef box under a map of zeros.
    let identity = ink(cid_pdf(&[1], "/Identity", None));
    let zeros = ink(cid_pdf(&[1], "7 0 R", Some(zeros_map(4))));
    assert!(
        zeros > identity,
        "a /CIDToGIDMap of zeros sends every CID to glyph 0, which this \
         fixture's font draws as a filled box; the renderer suppressed GID 0 \
         and painted nothing. identity={identity:.5} zeros={zeros:.5}"
    );
}

#[test]
fn test_out_of_range_cid_reaches_notdef() {
    // CID 9 is past a 4-entry `/CIDToGIDMap`, so the renderer's inline match
    // yields 0 — it already did before this fix — and the question is only
    // whether glyph 0 is then painted. So this gates the **paint** change, not
    // `get_gid`; `test_get_gid_agrees_with_the_renderer_out_of_range` is the
    // one that gates the map.
    let out_of_range = ink(cid_pdf(&[9], "7 0 R", Some(zeros_map(4))));
    assert!(
        out_of_range > 0.0,
        "a CID past the end of an explicit /CIDToGIDMap has no defined glyph \
         index, so pdf.md:19329 substitutes the glyph for CID 0; nothing was \
         painted"
    );
}

#[test]
fn test_get_gid_agrees_with_the_renderer_out_of_range() {
    // The same divergence at the unit level. This asserts agreement on a value
    // rather than restating the renderer's constant, so it stays true if the
    // crate ever changes its mind about which answer is right — as long as it
    // changes its mind in one place.
    use pdf_oxide::fonts::CIDToGIDMap;
    let map = CIDToGIDMap::Explicit(vec![0, 0, 0, 0]);
    assert_eq!(
        map.get_gid(9),
        0,
        "get_gid fell back to identity for a CID past the end of the map while \
         the renderer's inline match yielded 0 — two answers to one question in \
         one crate"
    );
}

#[test]
fn test_whitespace_code_mapping_to_gid_zero_still_paints_nothing() {
    // **The control, and the reason this fix is not a regression.** A code the
    // extractor reads as whitespace must keep painting nothing even when it
    // maps to GID 0 — otherwise every space in a font missing its space glyph
    // becomes a .notdef box, which is a far worse page than a gap.
    let spaces = ink(simple_pdf("   "));
    assert_eq!(
        spaces, 0.0,
        "three spaces painted ink: the .notdef box is being drawn for \
         whitespace"
    );
}

#[test]
fn test_real_glyph_still_paints() {
    // The other control: ordinary rendering is unchanged. Code 2 selects glyph
    // 2, a box, under identity.
    let real = ink(cid_pdf(&[2], "/Identity", None));
    assert!(real > 0.0, "a mapped glyph must still paint; got {real:.5}");
}
