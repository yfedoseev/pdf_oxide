//! A tiling pattern fills glyphs through their outlines, not with a flat wash.
//!
//! ISO 32000-1:2008 §8.7.4.1 (`docs/spec/pdf.md`:12899-12902) names the show
//! operators among those a pattern may paint with:
//!
//! > By setting a shading pattern as the current colour in the graphics state,
//! > a PDF content stream may use it with painting operators such as **f**
//! > (fill), **S** (stroke), **Tj** (show text) ... to paint a path, character
//! > glyph, or mask with a smooth colour transition.
//!
//! and §8.7.3.1 (`docs/spec/pdf.md`:12374) says the same of tiling patterns:
//!
//! > A tiling pattern consists of a small graphical figure called a pattern
//! > cell. Painting with the pattern replicates the cell at fixed horizontal
//! > and vertical intervals to fill an area.
//!
//! "An area" includes a glyph's. An earlier report routed glyph coverage to the *shading*
//! pattern painter, but `fill_with_tiling_pattern` derived its coverage mask
//! internally from the `path` and `fill_rule` it was handed, so a glyph run
//! had no way in and fell back to the flat average colour. On a test file
//! with pattern-filled text that came out exactly neutral in all three
//! channels, where MuPDF, pdfium and poppler agree on a lilac.
//!
//! The cell here is two flat halves, red and blue, rather than a gradient:
//! a tiled fill must show *both*, and an averaging fallback shows neither.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn be16(v: u16) -> [u8; 2] {
    v.to_be_bytes()
}

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// A minimal TrueType font: glyph 0 empty, glyph 1 a box, and a single
/// byte-indexed cmap subtable (platform 1, encoding 0, format 0) that maps
/// only 'A' (0x41) to glyph 1. Every other byte resolves to glyph 0.
fn broken_subset_font() -> Vec<u8> {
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
    // only 0x41 → glyph 1.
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
    glyph_ids[0x41] = 1;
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

/// A 200x100 page that paints one embedded glyph — or, when `as_path` is set,
/// a rectangle of the same extent — under a red/blue tiling pattern.
///
/// The path arm is the counter-case: it is the route that already worked, and
/// it goes through the same function the fix changes.
fn tiling_pattern_page(as_path: bool, render_mode: u8) -> Vec<u8> {
    let font = broken_subset_font();
    let content = if as_path {
        "/Pattern cs /P0 scn 10 20 100 70 re f\n".to_string()
    } else {
        format!("BT /F1 96 Tf {render_mode} Tr /Pattern cs /P0 scn 1 0 0 1 10 20 Tm (A) Tj ET\n")
    };
    let content = content.into_bytes();
    // Two flat halves in one 20x20 cell: x in [0,10) red, x in [10,20) blue.
    // /XStep and /YStep equal the cell, so the lattice is gapless.
    let cell = b"1 0 0 rg 0 0 10 20 re f\n0 0 1 rg 10 0 10 20 re f\n".to_vec();

    let mut pdf: Vec<u8> = Vec::new();
    let last = 8usize;
    let mut off = vec![0usize; last + 1];
    let obj = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };

    pdf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut pdf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /F1 6 0 R >> /Pattern << /P0 5 0 R >> >> >>",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    off[5] = pdf.len();
    pdf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
             /BBox [0 0 20 20] /XStep 20 /YStep 20 /Matrix [1 0 0 1 0 0] \
             /Resources << >> /Length {} >>\nstream\n",
            cell.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&cell);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    obj(
        &mut pdf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /TrueType /BaseFont /TestGlyph /FirstChar 65 \
         /LastChar 65 /Widths [500] /FontDescriptor 7 0 R >>",
    );
    obj(
        &mut pdf,
        &mut off,
        7,
        "<< /Type /FontDescriptor /FontName /TestGlyph /Flags 4 \
         /FontBBox [0 0 450 700] /ItalicAngle 0 /Ascent 800 /Descent -200 \
         /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>",
    );
    off[8] = pdf.len();
    pdf.extend_from_slice(
        format!("8 0 obj\n<< /Length {} /Length1 {} >>\nstream\n", font.len(), font.len())
            .as_bytes(),
    );
    pdf.extend_from_slice(&font);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \r\n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

fn render(pdf: Vec<u8>) -> image::RgbaImage {
    let doc = PdfDocument::from_bytes(pdf).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8()
}

/// Every painted (non-white) pixel, as rgb.
fn painted(px: &image::RgbaImage) -> Vec<[u8; 3]> {
    px.pixels()
        .filter(|p| p[3] > 250 && !(p[0] > 245 && p[1] > 245 && p[2] > 245))
        .map(|p| [p[0], p[1], p[2]])
        .collect()
}

fn count_red(px: &[[u8; 3]]) -> usize {
    px.iter().filter(|c| c[0] > 150 && c[2] < 100).count()
}

fn count_blue(px: &[[u8; 3]]) -> usize {
    px.iter().filter(|c| c[2] > 150 && c[0] < 100).count()
}

/// Channels within `eps` of each other — "we painted grey".
fn count_neutral(px: &[[u8; 3]], eps: i32) -> usize {
    px.iter()
        .filter(|c| {
            let (r, g, b) = (c[0] as i32, c[1] as i32, c[2] as i32);
            (r - g).abs() <= eps && (g - b).abs() <= eps && (r - b).abs() <= eps
        })
        .count()
}

// ---------------------------------------------------------------------------
// The counter-case first: this is the route that already worked, and the fix
// changes the function it goes through. If it stops holding, the refactor
// broke every existing tiling-pattern fill.
// ---------------------------------------------------------------------------

#[test]
fn test_path_filled_with_a_tiling_pattern_still_shows_both_inks() {
    let px = painted(&render(tiling_pattern_page(true, 0)));
    assert!(!px.is_empty(), "nothing painted — the fixture is wrong");
    assert!(
        count_red(&px) > 0 && count_blue(&px) > 0,
        "a path fill must tile both halves of the cell: {} red, {} blue of {}",
        count_red(&px),
        count_blue(&px),
        px.len()
    );
}

// ---------------------------------------------------------------------------
// The defect.
// ---------------------------------------------------------------------------

#[test]
fn test_tiling_pattern_tiles_through_glyph_outlines() {
    let px = painted(&render(tiling_pattern_page(false, 0)));
    assert!(!px.is_empty(), "nothing painted at all — the fixture, not the fix, is wrong");
    assert!(
        count_red(&px) > 0 && count_blue(&px) > 0,
        "a glyph filled with a two-ink tiling pattern must show both inks; got \
         {} red and {} blue of {} painted pixels",
        count_red(&px),
        count_blue(&px),
        px.len()
    );
}

#[test]
fn test_tiled_glyph_is_not_painted_a_flat_average() {
    // The measured failure is not "wrong colour", it is "one colour": the
    // fallback floods the shape with the cell's mean, which for a red/blue
    // cell is a neutral grey. Asserting *not neutral* is what separates the
    // fix from a fix that merely changes which flat colour is used.
    let px = painted(&render(tiling_pattern_page(false, 0)));
    let neutral = count_neutral(&px, 12);
    assert!(
        neutral * 4 < px.len(),
        "{neutral} of {} painted pixels are neutral grey; the tiling pattern is \
         being flooded with its average colour rather than tiled",
        px.len()
    );
}

// ---------------------------------------------------------------------------
// Negative cases.
// ---------------------------------------------------------------------------

#[test]
fn test_invisible_show_paints_no_tiling_pattern() {
    // §9.3.6 render mode 3 paints nothing. The coverage graphics state forces
    // mode 0, so a mask-driven route that does not exclude mode 3 would make
    // every invisible OCR layer tile a pattern across the page.
    let px = painted(&render(tiling_pattern_page(false, 3)));
    assert!(px.is_empty(), "mode 3 is invisible, but {} pixels were painted", px.len());
}

#[test]
fn test_clipping_show_paints_no_tiling_pattern() {
    // Mode 7 (clip-only) likewise adds to the clip path and paints nothing.
    let px = painted(&render(tiling_pattern_page(false, 7)));
    assert!(px.is_empty(), "mode 7 is clip-only, but {} pixels were painted", px.len());
}
