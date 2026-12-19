//! A text render mode that asks for a stroke strokes the glyph outline.
//!
//! ISO 32000-1:2008 Table 106 (`docs/spec/pdf.md`:17140) defines the text
//! rendering modes: 0 fill, **1 stroke**, **2 fill then stroke**, 3 invisible,
//! and 4-7 the same four again adding the glyphs to the clipping path.
//! §9.3.6 (:17130) says of them:
//!
//! > The text rendering mode ... determines whether showing text shall cause
//! > glyph outlines to be stroked, filled, used as a clipping boundary, or
//! > some combination of the three.
//!
//! `src/rendering/text_rasterizer.rs` contained no `stroke_path` call at all,
//! so every mode degraded to fill-only: mode 1 painted a solid glyph in the
//! *non-stroking* colour instead of an outline in the stroking one, and mode 2
//! painted the fill and nothing else. That is wrong for any stroke colour,
//! which is why it is separable from the pattern-stroke half of the same
//! issue — a plain `RG` colour is enough to measure it.
//!
//! The fixture paints the stroke red and the fill blue so the two are never
//! confusable, and the glyph is a filled box, so "outline only" and "solid"
//! differ by thousands of pixels rather than by a shade.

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

/// A 200x100 page showing one embedded box glyph at `render_mode`, with a red
/// stroke colour and a blue fill colour.
fn glyph_at_render_mode(render_mode: u8) -> Vec<u8> {
    let font = broken_subset_font();
    let content =
        format!("BT /F1 96 Tf {render_mode} Tr 3 w 1 0 0 RG 0 0 1 rg 1 0 0 1 10 20 Tm (A) Tj ET\n")
            .into_bytes();

    let mut pdf: Vec<u8> = Vec::new();
    let last = 7usize;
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
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    obj(
        &mut pdf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /TrueType /BaseFont /TestGlyph /FirstChar 65 \
         /LastChar 65 /Widths [500] /FontDescriptor 6 0 R >>",
    );
    obj(
        &mut pdf,
        &mut off,
        6,
        "<< /Type /FontDescriptor /FontName /TestGlyph /Flags 4 \
         /FontBBox [0 0 450 700] /ItalicAngle 0 /Ascent 800 /Descent -200 \
         /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>",
    );
    off[7] = pdf.len();
    pdf.extend_from_slice(
        format!("7 0 obj\n<< /Length {} /Length1 {} >>\nstream\n", font.len(), font.len())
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

/// `(red pixels, blue pixels)` — the stroking and non-stroking colours.
fn ink(render_mode: u8) -> (usize, usize) {
    let doc =
        PdfDocument::from_bytes(glyph_at_render_mode(render_mode)).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let red = px
        .pixels()
        .filter(|p| p[3] > 250 && p[0] > 150 && p[1] < 100 && p[2] < 100)
        .count();
    let blue = px
        .pixels()
        .filter(|p| p[3] > 250 && p[2] > 150 && p[0] < 100 && p[1] < 100)
        .count();
    (red, blue)
}

// ---------------------------------------------------------------------------
// The counter-case first. Mode 0 is every ordinary run of text in every
// document, and the change touches the function all of them go through.
// ---------------------------------------------------------------------------

#[test]
fn test_mode_zero_fills_and_does_not_stroke() {
    let (red, blue) = ink(0);
    assert!(
        blue > 1000,
        "mode 0 fills the glyph in the non-stroking colour; got {blue} blue pixels"
    );
    assert_eq!(red, 0, "mode 0 must not stroke, but {red} pixels took the stroking colour");
}

// ---------------------------------------------------------------------------
// The defect.
// ---------------------------------------------------------------------------

#[test]
fn test_mode_one_strokes_the_outline_in_the_stroking_colour() {
    let (red, blue) = ink(1);
    assert!(
        red > 100,
        "mode 1 strokes the glyph outline in the stroking colour; got {red} red pixels"
    );
    assert!(
        blue < 50,
        "mode 1 is stroke-only, so the glyph interior must not be filled; \
         {blue} pixels took the non-stroking colour"
    );
}

#[test]
fn test_mode_two_fills_and_then_strokes() {
    let (red, blue) = ink(2);
    assert!(blue > 1000, "mode 2 fills as well as strokes; got {blue} blue pixels");
    assert!(red > 100, "mode 2 strokes as well as fills; got {red} red pixels");
}

#[test]
fn test_clipping_modes_paint_the_same_ink_as_their_plain_twins() {
    // Table 106: modes 4-6 are 0-2 plus "add to clip". The paint half must be
    // identical, which is also the cheapest guard against a fix that wires up
    // only the low three modes.
    for (plain, clipping) in [(0u8, 4u8), (1, 5), (2, 6)] {
        assert_eq!(
            ink(plain),
            ink(clipping),
            "mode {clipping} must paint what mode {plain} paints"
        );
    }
}

// ---------------------------------------------------------------------------
// Negative cases: the modes that paint nothing.
// ---------------------------------------------------------------------------

#[test]
fn test_invisible_modes_stroke_nothing_either() {
    // §9.3.6 modes 3 and 7 paint neither fill nor stroke. Adding a stroke path
    // to the rasterizer is exactly the change that could start painting an
    // outline over every invisible OCR layer.
    for mode in [3u8, 7] {
        assert_eq!(ink(mode), (0, 0), "mode {mode} paints nothing at all");
    }
}
