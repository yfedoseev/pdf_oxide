//! A destructive redaction over one word leaves the line set below it.
//!
//! The redaction engine measured every glyph from one em above the baseline
//! to 0.3 em below it, whatever the font. ISO 32000-1:2008 §9.8.1 Table 122
//! gives a font's own vertical extent: `/Ascent`, "the maximum height above
//! the baseline reached by glyphs in this font", and `/Descent`, "the maximum
//! depth below the baseline"; for a standard 14 font without a descriptor
//! those values come from its AFM metrics (Helvetica 718 and -207). One em is
//! well past Helvetica's Ascent, so at ordinary line spacing the box of each
//! glyph on the next line reached up into a rectangle drawn round a word with
//! descenders, and the glyphs under it were removed too.
//!
//! The fixture sets two lines of 11 pt Helvetica 12.65 pt apart (a line
//! height of 1.15). The rectangle is the ink box of the second word of the
//! first line: from its descenders (742 - 0.207 x 11 = 739.72) to the top of
//! its capital (742 + 0.718 x 11 = 749.9). The second line's glyphs reach
//! 729.35 + 0.718 x 11 = 737.25, 2.45 pt below the rectangle.

mod common;
#[path = "common/truetype.rs"]
mod truetype;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::PdfDocument;

fn two_lines(font: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 11 Tf 72 742 Td (Line one: Gyrogy here) Tj ET\n\
          BT /F1 11 Tf 72 729.35 Td (Line two: keep keep keep keep) Tj ET",
    );
    obj(&mut buf, &mut off, 5, font);
    write_xref(&mut buf, &off);
    buf
}

/// The page's text after redacting `rect`, and the number of glyphs removed.
fn redact(pdf: Vec<u8>, rect: [f32; 4]) -> (String, usize) {
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor.add_redaction(0, rect, None).expect("queue");
    let report = editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let text = PdfDocument::from_bytes(saved)
        .expect("reopen")
        .extract_text(0)
        .expect("text");
    (text, report.glyphs_removed)
}

/// Where the second word of line one starts and ends, in points: after
/// `Line one: ` in Helvetica's AFM widths.
fn word_span() -> (f32, f32) {
    let before: f32 = [556., 222., 556., 556., 278., 556., 556., 556., 278., 278.]
        .iter()
        .sum();
    // `Gyrogy`: G 778, y 500, r 333, o 556, g 556, y 500.
    let word: f32 = [778., 500., 556., 333., 556., 500.].iter().sum();
    let x0 = 72.0 + before * 11.0 / 1000.0;
    (x0, x0 + word * 11.0 / 1000.0)
}

#[test]
fn test_redacting_a_word_with_descenders_keeps_the_line_below() {
    let (x0, x1) = word_span();
    let (text, removed) = redact(
        two_lines(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        ),
        [x0, 739.72, x1, 749.9],
    );
    assert!(text.contains("Line two: keep keep keep keep"), "line two lost glyphs: {text:?}");
    assert!(!text.contains("Gyrogy"), "the word was not redacted: {text:?}");
    // The six glyphs of the word, the spaces either side, which the
    // region's edge padding reaches, and the one space of line two under
    // the region: a space marks no ink, so it keeps the whole envelope and
    // is removed, which costs line two no letter.
    assert!((6..=9).contains(&removed), "{removed} glyphs removed: {text:?}");
}

/// A standard font with a descriptor but no program of its own is measured
/// by its glyphs' ink in the font metrics, the descriptor naming no program:
/// the line below keeps its glyphs.
#[test]
fn test_a_standard_font_with_a_descriptor_keeps_the_line_below_by_its_metrics_ink() {
    let (x0, x1) = word_span();
    let (text, _) = redact(
        two_lines(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
             /FontDescriptor << /Type /FontDescriptor /FontName /Helvetica /Flags 32 \
             /FontBBox [-166 -225 1000 931] /ItalicAngle 0 /Ascent 718 /Descent -207 \
             /CapHeight 718 /StemV 88 >> >>",
        ),
        [x0, 739.72, x1, 749.9],
    );
    assert!(text.contains("Line two: keep keep keep keep"), "line two lost glyphs: {text:?}");
}

/// The redaction still removes a glyph the rectangle only grazes: one that
/// covers just the descender zone of the second line takes its glyphs.
#[test]
fn test_a_rectangle_over_the_descenders_of_a_line_still_removes_its_glyphs() {
    let (x0, x1) = word_span();
    // 729.35 - 0.207 x 11 = 727.07; a band inside the descender zone.
    let (text, removed) = redact(
        two_lines(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        ),
        [x0, 727.5, x1, 728.5],
    );
    assert!(removed > 0, "a glyph under the rectangle survived: {text:?}");
}

/// A one-line page showing `AB` in `font`, at font size `size` under the
/// text matrix `tm`.
fn one_line(font: &str, size: &str, tm: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    let content = format!("BT /F1 {size} Tf {tm} Tm (AB) Tj ET");
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(&mut buf, &mut off, 5, font);
    write_xref(&mut buf, &off);
    buf
}

/// A font whose descriptor declares an extent of a thousandth of an em still
/// has its glyph removed by a region over the glyph's body.
#[test]
fn test_a_tiny_declared_extent_does_not_shrink_the_glyph_out_of_the_region() {
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Sample /FirstChar 65 /LastChar 66 \
                /Widths [600 600] /FontDescriptor << /Type /FontDescriptor /FontName /Sample \
                /Flags 32 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 1 /Descent -1 \
                /CapHeight 700 /StemV 80 >> >>";
    // `A` spans x 100..112; the region covers 0.4 to 0.7 em above the
    // baseline over it.
    let page = one_line(font, "20", "1 0 0 1 100 700");
    let (text, removed) = redact(page, [102.0, 708.0, 110.0, 714.0]);
    assert_eq!(removed, 1, "the glyph under the region survived: {text:?}");
    assert!(!text.contains('A'), "{text:?}");
}

/// A glyph whose place overflows the number range is removed: its box
/// cannot be computed, so it is taken to touch the region.
#[test]
fn test_a_glyph_whose_place_overflows_is_removed() {
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";
    let huge = "100000000000000000000000000000000000000.0";
    let pdf = one_line(font, huge, &format!("{huge} 0 0 1 100 700"));
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .add_redaction(0, [90.0, 690.0, 130.0, 730.0], None)
        .expect("queue");
    let report = editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    assert_eq!(report.glyphs_removed, 2, "a glyph that cannot be placed survived");
}

/// A region that covers only the top of a glyph's ink, or only the bottom,
/// still takes the glyph. At 20 pt from (100, 700) Helvetica's `Aring` inks
/// up to 0.931 em, 718.62, and `g` down to -0.220 em, 695.6 (AFM metrics).
#[test]
fn test_a_region_over_the_edge_of_a_glyph_ink_takes_the_glyph() {
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";
    let page = |tm: &str| {
        let mut buf = b"%PDF-1.4\n".to_vec();
        let mut off = vec![0usize; 6];
        obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        obj(
            &mut buf,
            &mut off,
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        );
        let content = format!("BT /F1 20 Tf {tm} Tm (\\305g) Tj ET");
        stream(&mut buf, &mut off, 4, content.as_bytes());
        obj(&mut buf, &mut off, 5, font);
        write_xref(&mut buf, &off);
        buf
    };
    // `Aring` spans x 100..113.34, `g` 113.34..124.46.
    let (text, removed) = redact(page("1 0 0 1 100 700"), [102.0, 718.1, 110.0, 718.5]);
    assert_eq!(removed, 1, "the top of the ring is under the region: {text:?}");
    assert!(!text.contains('\u{c5}'), "{text:?}");
    let (text, removed) = redact(page("1 0 0 1 100 700"), [115.0, 695.7, 122.0, 696.0]);
    assert_eq!(removed, 1, "the tail of the g is under the region: {text:?}");
    assert!(!text.contains('g'), "{text:?}");
}

/// Invisible text (`3 Tr`), as an OCR layer over a scan is written, carries
/// text to extract though it paints nothing, so a region over its envelope
/// takes it even where the glyph's outline would not reach: at 20 pt from
/// (100, 700) Helvetica's `g` inks up to 0.538 em, 710.76, widened by the
/// margin a substitute face may ink past the metrics (0.05 em, to 711.76),
/// and the region starts above that.
#[test]
fn test_invisible_text_under_a_region_is_removed() {
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";
    let page = |mode: u8| {
        let mut buf = b"%PDF-1.4\n".to_vec();
        let mut off = vec![0usize; 6];
        obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        obj(
            &mut buf,
            &mut off,
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        );
        let content = format!("BT {mode} Tr /F1 20 Tf 1 0 0 1 100 700 Tm (Ag) Tj ET");
        stream(&mut buf, &mut off, 4, content.as_bytes());
        obj(&mut buf, &mut off, 5, font);
        write_xref(&mut buf, &off);
        buf
    };
    // `A` spans x 100..113.34, `g` 113.34..124.46.
    let region = [115.0, 713.0, 122.0, 716.0];
    let (_, removed) = redact(page(0), region);
    assert_eq!(removed, 0, "visible text: the region is clear of the ink of g");
    let (text, removed) = redact(page(3), region);
    assert_eq!(removed, 1, "invisible g under the region survived: {text:?}");
}

/// A glyph whose outline is empty still carries its text: drawn visibly or
/// invisibly, it is removed by a region over its envelope.
#[test]
fn test_text_whose_glyph_outline_is_empty_is_removed() {
    use truetype::{Glyph, Subtable};
    let program = truetype::font(
        &[
            Glyph {
                name: ".notdef",
                ink: 0,
            },
            Glyph { name: "A", ink: 0 },
        ],
        &[Subtable {
            platform: 3,
            encoding: 1,
            map: vec![(0x41, 1)],
        }],
    );
    for mode in [0u8, 3] {
        let mut buf = b"%PDF-1.4\n".to_vec();
        let mut off = vec![0usize; 8];
        obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        obj(
            &mut buf,
            &mut off,
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        );
        let content = format!("BT {mode} Tr /F1 20 Tf 1 0 0 1 100 700 Tm (A) Tj ET");
        stream(&mut buf, &mut off, 4, content.as_bytes());
        obj(
            &mut buf,
            &mut off,
            5,
            "<< /Type /Font /Subtype /TrueType /BaseFont /Sample /FirstChar 65 \
             /LastChar 65 /Widths [600] /FontDescriptor 6 0 R >>",
        );
        obj(
            &mut buf,
            &mut off,
            6,
            "<< /Type /FontDescriptor /FontName /Sample /Flags 32 \
             /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>",
        );
        stream(&mut buf, &mut off, 7, &program);
        write_xref(&mut buf, &off);
        // `A` spans x 100..112; the region is over its middle, above the
        // baseline.
        let (text, removed) = redact(buf, [103.0, 706.0, 109.0, 712.0]);
        assert_eq!(removed, 1, "render mode {mode}: {text:?}");
    }
}

/// Two lines of a composite font (Type0, `Identity-H`) over an embedded
/// TrueType program whose glyph is a box 700 units tall from the baseline,
/// 11 pt type set 1.15 line apart. The word redacted is the first two glyphs
/// of line one, its rectangle reaching 2.28 pt under that line's baseline:
/// into where the line below would stand by a full-em envelope, not into its
/// ink.
fn composite_two_lines() -> Vec<u8> {
    let program = truetype::font(
        &[
            truetype::Glyph {
                name: ".notdef",
                ink: 0,
            },
            truetype::Glyph {
                name: "a",
                ink: 500,
            },
        ],
        &[truetype::Subtable {
            platform: 3,
            encoding: 1,
            map: vec![(0x61, 1)],
        }],
    );
    let content = "BT /F1 11 Tf 72 742 Td <0001000100010001> Tj ET\n\
                   BT /F1 11 Tf 72 729.35 Td <0001000100010001> Tj ET\n";
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 9];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /BoxFont /Encoding /Identity-H \
         /DescendantFonts [6 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /BoxFont \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /W [1 [600]] /CIDToGIDMap /Identity >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /FontDescriptor /FontName /BoxFont /Flags 4 \
         /FontBBox [0 0 600 700] /ItalicAngle 0 /Ascent 700 /Descent 0 \
         /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>",
    );
    stream(&mut buf, &mut off, 8, &program);
    write_xref(&mut buf, &off);
    buf
}

/// A composite TrueType font's glyphs are bounded by their outline's ink: a
/// rectangle over a word of line one, reaching under its baseline, takes
/// that word's glyphs and none of the line below.
#[test]
fn test_a_composite_truetype_font_keeps_the_line_below_by_its_outline_ink() {
    let (_, removed) = redact(composite_two_lines(), [72.0, 739.72, 84.0, 749.9]);
    assert_eq!(removed, 2, "only the two glyphs of the word are removed");
}
