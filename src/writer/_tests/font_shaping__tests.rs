/// A bare CFF font set holding one font: the `CFF ` table of an OpenType
/// CFF font, cut out of the font by its table directory (ISO/IEC 14496-22
/// §4.5: numTables at offset 4, 16-byte records from offset 12).
fn bare_cff() -> Vec<u8> {
    let otf: &[u8] = include_bytes!("../../../tests/fixtures/fonts/StandardSymbolsPS.otf");
    assert_eq!(&otf[..4], b"OTTO", "an OpenType font with CFF outlines");
    let be32 = |at: usize| u32::from_be_bytes(otf[at..at + 4].try_into().unwrap()) as usize;
    let tables = u16::from_be_bytes([otf[4], otf[5]]) as usize;
    let record = (0..tables)
        .map(|i| 12 + 16 * i)
        .find(|&at| &otf[at..at + 4] == b"CFF ")
        .expect("the font has a CFF table");
    let (offset, length) = (be32(record + 8), be32(record + 12));
    otf[offset..offset + length].to_vec()
}

/// The shaper is given an sfnt only, as before the shaper read more
/// formats: a bare CFF program that the font reader itself takes is
/// declined, by the renderer's shaping and by `shape`, and a TrueType
/// font is taken.
#[test]
fn test_a_bare_cff_program_is_not_shaped_though_the_font_reader_takes_it() {
    let cff = Arc::new(bare_cff());
    let bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::clone(&cff) as _;
    assert!(
        Font::new(bytes, 0).is_some(),
        "the premise: the font reader takes the bare CFF font set"
    );
    assert!(sfnt_font(&cff, 0).is_none(), "the shaper declines it");
    assert!(shape("A", &cff, Direction::Ltr).is_none(), "shape gives no run for it");

    let ttf = Arc::new(include_bytes!("../../../tests/fixtures/fonts/DejaVuSans.ttf").to_vec());
    assert!(sfnt_font(&ttf, 0).is_some(), "a TrueType font is shaped");
    assert!(shape("A", &ttf, Direction::Ltr).is_some());
    assert!(sfnt_font(&Arc::new(b"OT".to_vec()), 0).is_none(), "too short to name a format");
}

use super::*;

const DEJAVU: &[u8] = include_bytes!("../../../tests/fixtures/fonts/DejaVuSans.ttf");

#[test]
fn shape_ltr_ascii() {
    let run = shape("ABC", DEJAVU, Direction::Ltr).expect("shape must succeed");
    assert_eq!(run.glyphs.len(), 3);
    // Each glyph should advance to the right (positive x_advance).
    for g in &run.glyphs {
        assert!(g.x_advance > 0, "ASCII glyph must advance forward");
    }
    // Cluster indices map back to source byte offsets — for ASCII
    // those are 0, 1, 2.
    let clusters: Vec<u32> = run.glyphs.iter().map(|g| g.cluster).collect();
    assert_eq!(clusters, vec![0, 1, 2]);
}

#[test]
fn shape_empty_string_yields_no_glyphs() {
    let run = shape("", DEJAVU, Direction::Ltr).expect("shape must succeed");
    assert!(run.glyphs.is_empty());
    assert_eq!(run.total_x_advance, 0);
}

#[test]
fn shape_garbage_face_returns_none() {
    assert!(shape("abc", b"not a font", Direction::Ltr).is_none());
}

#[test]
fn shape_rtl_arabic() {
    // DejaVuSans covers basic Arabic. Even if the host doesn't have
    // a perfect Arabic font we just verify shaping produces glyphs
    // in visual order with non-zero advances.
    let run = shape("مرحبا", DEJAVU, Direction::Rtl).expect("shape must succeed");
    // Arabic shaping output may have different glyph count from
    // input character count due to ligation. Just verify we got
    // *some* glyphs.
    assert!(!run.glyphs.is_empty());
    assert!(run.total_x_advance > 0);
}

#[test]
fn total_advance_equals_sum_of_glyph_advances() {
    let run = shape("Hello", DEJAVU, Direction::Ltr).expect("shape must succeed");
    let summed: i32 = run.glyphs.iter().map(|g| g.x_advance).sum();
    assert_eq!(summed, run.total_x_advance);
}
