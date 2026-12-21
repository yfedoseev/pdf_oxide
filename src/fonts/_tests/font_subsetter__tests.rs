use super::*;

#[test]
fn test_subsetter_creation() {
    let subsetter = FontSubsetter::new();
    assert!(subsetter.is_empty());
    assert_eq!(subsetter.glyph_count(), 0);
}

#[test]
fn test_use_char() {
    let mut subsetter = FontSubsetter::new();
    subsetter.use_char(0x0041, 1); // 'A' -> GID 1
    subsetter.use_char(0x0042, 2); // 'B' -> GID 2

    assert!(!subsetter.is_empty());
    assert_eq!(subsetter.char_count(), 2);
    assert_eq!(subsetter.glyph_count(), 2);
    assert!(subsetter.used_glyphs().contains(&1));
    assert!(subsetter.used_glyphs().contains(&2));
}

#[test]
fn test_use_string() {
    let mut subsetter = FontSubsetter::new();
    // Simple lookup: codepoint = glyph_id for testing
    subsetter.use_string("AB", |cp| Some(cp as u16));

    assert_eq!(subsetter.char_count(), 2);
    assert!(subsetter.used_chars().contains_key(&0x41));
    assert!(subsetter.used_chars().contains_key(&0x42));
}

#[test]
fn test_subset_tag_generation() {
    let mut subsetter = FontSubsetter::new();
    subsetter.use_char(0x0041, 1);

    let tag = subsetter.generate_subset_tag().to_string();
    assert_eq!(tag.len(), 6);
    assert!(tag.chars().all(|c| c.is_ascii_uppercase()));

    // Same subset should generate same tag
    let tag2 = subsetter.generate_subset_tag().to_string();
    assert_eq!(tag, tag2);
}

#[test]
fn test_subset_tag_is_pinned_for_a_fixed_font_and_glyph_set() {
    // The tag must not depend on the toolchain's hasher: a fixed font
    // program and glyph set always map to the same six letters.
    //
    // Expected values computed independently with Python's hashlib:
    //   d = sha256(sha256(program).digest() + b"".join(
    //           struct.pack(">H", g) for g in sorted(gids))).digest()
    //   v = int.from_bytes(d[:8], "big")
    //   six letters, each chr(v % 26 + 65) then v //= 26
    // With no program named, the leading program digest is omitted.
    let program = b"source font program one";
    let mut subsetter = FontSubsetter::new();
    subsetter.set_source_font(program);
    for gid in [1u16, 2, 3] {
        subsetter.use_glyph(gid);
    }
    assert_eq!(subsetter.generate_subset_tag(), "NFKOBP");

    let mut other = FontSubsetter::new();
    other.set_source_font(program);
    other.use_glyph(1);
    other.use_glyph(0);
    assert_eq!(other.generate_subset_tag(), "UVOGVI");

    // No program named: the glyph ids alone.
    let mut bare = FontSubsetter::new();
    for gid in [1u16, 2, 3] {
        bare.use_glyph(gid);
    }
    assert_eq!(bare.generate_subset_tag(), "ZNWSJF");
}

#[test]
fn test_same_glyph_ids_from_different_font_programs_get_different_tags() {
    let mut one = FontSubsetter::new();
    one.set_source_font(b"source font program one");
    let mut two = FontSubsetter::new();
    two.set_source_font(b"source font program two");
    for gid in [1u16, 2, 3] {
        one.use_glyph(gid);
        two.use_glyph(gid);
    }
    assert_eq!(one.generate_subset_tag(), "NFKOBP");
    assert_eq!(two.generate_subset_tag(), "ZPJPYL");
}

#[test]
fn test_subset_font_name() {
    let mut subsetter = FontSubsetter::new();
    subsetter.use_char(0x0041, 1);

    let name = subsetter.subset_font_name("Arial");
    assert!(name.contains('+'));
    assert!(name.ends_with("Arial"));
    assert_eq!(name.split('+').next().unwrap().len(), 6);
}

#[test]
fn test_stats() {
    let mut subsetter = FontSubsetter::new();
    subsetter.use_char(0x0041, 5);
    subsetter.use_char(0x0042, 10);
    subsetter.use_char(0x0043, 15);

    let stats = subsetter.stats();
    assert_eq!(stats.unique_chars, 3);
    assert_eq!(stats.unique_glyphs, 3);
    assert_eq!(stats.min_glyph_id, Some(5));
    assert_eq!(stats.max_glyph_id, Some(15));
}

#[test]
fn test_estimated_reduction() {
    let mut subsetter = FontSubsetter::new();
    for i in 0..10 {
        subsetter.use_char(0x0041 + i, i as u16 + 1);
    }

    let stats = subsetter.stats();
    // Using 10 out of 1000 glyphs = 99% reduction
    let reduction = stats.estimated_reduction(1000);
    assert!(reduction > 98.0);
    assert!(reduction < 100.0);
}

#[test]
fn test_builder_always_includes_notdef() {
    let subsetter = SubsetBuilder::new().use_char(0x0041, 1).build();

    // Glyph 0 (.notdef) should be included automatically
    assert!(subsetter.used_glyphs().contains(&0));
    assert!(subsetter.used_glyphs().contains(&1));
}

#[test]
fn test_clear() {
    let mut subsetter = FontSubsetter::new();
    subsetter.use_char(0x0041, 1);
    let _ = subsetter.generate_subset_tag();

    subsetter.clear();

    assert!(subsetter.is_empty());
    assert!(subsetter.subset_tag().is_none());
}

/// Regression test for an earlier report: subsetting a CFF/OTF font must not change
/// the font's SFNT magic bytes — the output must remain a valid CFF font
/// (starts with "OTTO") so callers can detect the font type and emit the
/// correct PDF objects (FontFile3 / CIDFontType0, not FontFile2 / CIDFontType2).
#[test]
fn test_subset_cff_otf_preserves_magic() {
    let font_path =
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fonts/StandardSymbolsPS.otf");
    let font_bytes = std::fs::read(font_path).expect("StandardSymbolsPS.otf fixture missing");

    // Confirm the input is a CFF/OTF font
    assert_eq!(&font_bytes[..4], b"OTTO", "fixture is not a CFF/OTF font");

    // Subset to a handful of glyphs (plus .notdef which subset_font_bytes always adds)
    let mut used = BTreeSet::new();
    used.insert(1u16);
    used.insert(2u16);
    used.insert(3u16);

    let (subset_bytes, remapper) =
        subset_font_bytes(&font_bytes, 0, &used).expect("subsetting should succeed");

    // The subset must still be a CFF/OTF font
    assert!(
        subset_bytes.starts_with(b"OTTO"),
        "subsetting corrupted CFF magic bytes: {:?}",
        &subset_bytes[..4.min(subset_bytes.len())]
    );

    // GID 0 (.notdef) is always preserved; our requested glyphs should map
    assert!(remapper.get(0).is_some(), ".notdef (GID 0) must survive");
    assert!(remapper.get(1).is_some(), "GID 1 must survive");
}
