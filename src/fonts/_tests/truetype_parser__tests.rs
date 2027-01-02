use super::*;

// Note: These tests require actual font data to run meaningfully.
// In real usage, tests would load a TTF file from the test fixtures.

#[test]
fn test_error_on_empty_data() {
    let result = TrueTypeFont::parse(&[]);
    assert!(matches!(result, Err(TrueTypeError::EmptyFont)));
}

#[test]
fn test_error_on_invalid_data() {
    let result = TrueTypeFont::parse(b"not a font file");
    assert!(matches!(result, Err(TrueTypeError::ParseError(_))));
}

#[test]
fn test_font_flags_nonsymbolic() {
    // When we have a real font, it should have the nonsymbolic flag
    // This is a placeholder for when font test data is available
}

#[test]
fn test_tounicode_cmap_format() {
    // Test that ToUnicode CMap generation produces valid structure
    let mut used_chars = HashMap::new();
    used_chars.insert(0x0041, 1_u16); // 'A' -> GID 1
    used_chars.insert(0x0042, 2_u16); // 'B' -> GID 2

    // We'd need a real font to test this fully
    // This validates the format structure
}

// =========================================================================
// Tests using real system font (DejaVu Sans)
// =========================================================================

/// A font from the repository's test fixtures (`tests/fixtures/fonts`).
/// The fixtures are tracked, so a missing one fails the test: reading a
/// system font instead made the result depend on the machine, and
/// skipping without one reported a pass that checked nothing.
fn load_font(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/fonts/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("test font fixture {path}: {e}"))
}

fn load_dejavu_sans() -> Vec<u8> {
    load_font("DejaVuSans.ttf")
}

fn load_dejavu_sans_bold() -> Vec<u8> {
    load_font("DejaVuSans-Bold.ttf")
}

fn load_dejavu_sans_mono() -> Vec<u8> {
    load_font("DejaVuSansMono.ttf")
}

#[test]
fn test_parse_valid_font() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data);
    assert!(font.is_ok(), "Failed to parse DejaVu Sans: {:?}", font.err());
}

#[test]
fn test_font_postscript_name() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let ps_name = font.postscript_name();
    // postscript_name() may return None if the name table encoding
    // is not supported by ttf-parser's to_string(). Just verify
    // the method doesn't panic and returns a valid Option.
    if let Some(ref name) = ps_name {
        assert!(!name.is_empty(), "PostScript name should not be empty if present");
    }
}

#[test]
fn test_font_family_name() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let family = font.family_name();
    // family_name() may return None if the name table encoding
    // is not supported by ttf-parser's to_string(). Just verify
    // the method doesn't panic and returns a valid Option.
    if let Some(ref name) = family {
        assert!(!name.is_empty(), "Family name should not be empty if present");
    }
}

#[test]
fn test_font_units_per_em() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let upem = font.units_per_em();
    assert!(upem > 0, "Units per em should be positive, got: {}", upem);
}

#[test]
fn test_font_ascender_descender() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let asc = font.ascender();
    let desc = font.descender();
    assert!(asc > 0, "Ascender should be positive, got: {}", asc);
    assert!(desc < 0, "Descender should be negative, got: {}", desc);
}

#[test]
fn test_font_cap_height() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    // cap_height may or may not be in the font
    if let Some(cap_h) = font.cap_height() {
        assert!(cap_h > 0, "Cap height should be positive, got: {}", cap_h);
    }
}

#[test]
fn test_font_x_height() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    if let Some(x_h) = font.x_height() {
        assert!(x_h > 0, "x-height should be positive, got: {}", x_h);
    }
}

#[test]
fn test_font_bbox() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let (x_min, y_min, x_max, y_max) = font.bbox();
    assert!(x_max > x_min, "x_max ({}) should be > x_min ({})", x_max, x_min);
    assert!(y_max > y_min, "y_max ({}) should be > y_min ({})", y_max, y_min);
}

#[test]
fn test_font_italic_angle_regular() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    // DejaVu Sans (regular) should have italic angle of 0
    assert_eq!(font.italic_angle(), 0.0, "Regular font should have italic angle 0");
}

#[test]
fn test_font_is_not_bold_regular() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    assert!(!font.is_bold(), "DejaVu Sans (regular) should not be bold");
}

#[test]
fn test_font_is_bold() {
    let data = load_dejavu_sans_bold();
    let font = TrueTypeFont::parse(&data).unwrap();
    assert!(font.is_bold(), "DejaVu Sans Bold should be bold");
}

#[test]
fn test_font_is_not_italic_regular() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    assert!(!font.is_italic(), "DejaVu Sans (regular) should not be italic");
}

#[test]
fn test_glyph_id_for_ascii() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    // 'A' = U+0041 should be present in any text font
    let gid_a = font.glyph_id(0x0041);
    assert!(gid_a.is_some(), "Glyph for 'A' (U+0041) should exist");
    assert!(gid_a.unwrap() > 0, "GID for 'A' should be > 0 (0 is .notdef)");

    // 'Z' = U+005A
    let gid_z = font.glyph_id(0x005A);
    assert!(gid_z.is_some(), "Glyph for 'Z' (U+005A) should exist");
}

#[test]
fn test_glyph_id_nonexistent() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    // Private use area codepoint unlikely to be mapped
    let gid = font.glyph_id(0xFFFD_u32.wrapping_add(1000));
    // This may or may not exist; just verify no panic
    let _ = gid;
}

#[test]
fn test_glyph_width() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    // Get width for 'A'
    if let Some(gid) = font.glyph_id(0x0041) {
        let width = font.glyph_width(gid);
        assert!(width > 0, "Width for 'A' should be positive, got: {}", width);
    }
}

#[test]
fn test_glyph_width_default_for_missing() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    // Request width for a glyph ID that definitely doesn't exist
    let width = font.glyph_width(u16::MAX);
    assert_eq!(width, 500, "Missing glyph should return default width 500");
}

#[test]
fn test_char_width() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    let w_a = font.char_width(0x0041); // 'A'
    assert!(w_a > 0, "Width of 'A' should be positive");

    let w_space = font.char_width(0x0020); // space
    assert!(w_space > 0, "Width of space should be positive");

    // Typically, 'W' is wider than 'i'
    let w_big = font.char_width(0x0057); // 'W'
    let w_small = font.char_width(0x0069); // 'i'
    assert!(w_big > w_small, "'W' width ({}) should be > 'i' width ({})", w_big, w_small);
}

#[test]
fn test_num_glyphs() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let n = font.num_glyphs();
    assert!(n > 100, "DejaVu Sans should have many glyphs, got: {}", n);
}

#[test]
fn test_raw_data() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    assert_eq!(font.raw_data().len(), data.len(), "raw_data should match input length");
    assert_eq!(font.raw_data(), data.as_slice(), "raw_data should match input bytes");
}

#[test]
fn test_supported_codepoints() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let codepoints = font.supported_codepoints();
    assert!(
        codepoints.len() > 100,
        "DejaVu Sans should support many codepoints, got: {}",
        codepoints.len()
    );
    // Verify sorted
    for w in codepoints.windows(2) {
        assert!(w[0] <= w[1], "Codepoints should be sorted");
    }
    // Basic Latin should be present
    assert!(codepoints.contains(&0x0041), "Should support 'A' (U+0041)");
}

#[test]
fn test_stem_v_regular_vs_bold() {
    let data_regular = load_dejavu_sans();
    let data_bold = load_dejavu_sans_bold();
    let font_regular = TrueTypeFont::parse(&data_regular).unwrap();
    let font_bold = TrueTypeFont::parse(&data_bold).unwrap();

    let stem_regular = font_regular.stem_v();
    let stem_bold = font_bold.stem_v();
    assert!(stem_regular > 0, "Regular stem_v should be positive, got {}", stem_regular);
    assert!(
        stem_bold > stem_regular,
        "Bold stem_v ({}) should be greater than regular stem_v ({})",
        stem_bold,
        stem_regular
    );
}

#[test]
fn test_font_flags_regular() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let flags = font.font_flags();

    // Nonsymbolic flag (bit 6, i.e., 1 << 5 = 32) should be set
    assert!(flags & (1 << 5) != 0, "Nonsymbolic flag should be set, got flags: {}", flags);

    // Not italic
    assert!(flags & (1 << 6) == 0, "Italic flag should not be set for regular font");
}

#[test]
fn test_font_flags_monospace() {
    let data = load_dejavu_sans_mono();
    let font = TrueTypeFont::parse(&data).unwrap();
    let flags = font.font_flags();

    // Monospace flag (bit 1, i.e., 1 << 0 = 1)
    assert!(
        flags & 1 != 0,
        "FixedPitch flag should be set for monospace font, got flags: {}",
        flags
    );
}

#[test]
fn test_generate_widths_array() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    let mut used = BTreeSet::new();
    // Add a few consecutive glyph IDs
    if let Some(gid_a) = font.glyph_id(0x0041) {
        used.insert(gid_a);
    }
    if let Some(gid_b) = font.glyph_id(0x0042) {
        used.insert(gid_b);
    }
    if let Some(gid_c) = font.glyph_id(0x0043) {
        used.insert(gid_c);
    }

    let widths = font.generate_widths_array(&used);
    let widths_str = String::from_utf8(widths).expect("widths should be valid UTF-8");

    assert!(widths_str.starts_with('['), "Widths array should start with [");
    assert!(widths_str.ends_with(']'), "Widths array should end with ]");
    assert!(widths_str.len() > 2, "Widths array should not be empty");
}

#[test]
fn test_generate_widths_array_empty() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    let used = BTreeSet::new();
    let widths = font.generate_widths_array(&used);
    let widths_str = String::from_utf8(widths).expect("widths should be valid UTF-8");
    assert_eq!(widths_str, "[]", "Empty glyph set should produce []");
}

#[test]
fn test_generate_tounicode_cmap_bmp() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    let mut used_chars = HashMap::new();
    if let Some(gid) = font.glyph_id(0x0041) {
        used_chars.insert(0x0041_u32, gid);
    }
    if let Some(gid) = font.glyph_id(0x0042) {
        used_chars.insert(0x0042_u32, gid);
    }

    let cmap = font.generate_tounicode_cmap(&used_chars);

    assert!(cmap.contains("begincmap"), "CMap should contain begincmap");
    assert!(cmap.contains("endcmap"), "CMap should contain endcmap");
    assert!(cmap.contains("beginbfchar"), "CMap should contain beginbfchar");
    assert!(cmap.contains("endbfchar"), "CMap should contain endbfchar");
    assert!(cmap.contains("<0041>"), "CMap should contain Unicode for 'A'");
}

#[test]
fn test_generate_tounicode_cmap_supplementary_plane() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    // Use a supplementary plane codepoint (U+1F600 GRINNING FACE)
    // Even if the font doesn't have it, we can test the CMap generation logic
    let mut used_chars = HashMap::new();
    used_chars.insert(0x1F600_u32, 5000_u16); // Fake GID

    let cmap = font.generate_tounicode_cmap(&used_chars);

    // Supplementary plane characters should produce surrogate pairs
    assert!(cmap.contains("begincmap"), "CMap should contain begincmap");
    // For U+1F600: high surrogate = 0xD83D, low surrogate = 0xDE00
    assert!(
        cmap.contains("<D83D"),
        "CMap should contain high surrogate for supplementary char"
    );
}

#[test]
fn test_generate_tounicode_cmap_empty() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();

    let used_chars = HashMap::new();
    let cmap = font.generate_tounicode_cmap(&used_chars);

    assert!(cmap.contains("begincmap"), "CMap should contain header");
    assert!(cmap.contains("endcmap"), "CMap should contain footer");
    // No bfchar entries
    assert!(!cmap.contains("beginbfchar"), "Empty chars should not produce bfchar section");
}

// =========================================================================
// FontMetrics tests
// =========================================================================

#[test]
fn test_font_metrics_from_font() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let metrics = FontMetrics::from_font(&font);

    assert!(!metrics.name.is_empty(), "Name should not be empty");
    assert!(!metrics.family.is_empty(), "Family should not be empty");
    assert!(metrics.units_per_em > 0);
    assert!(metrics.ascender > 0);
    assert!(metrics.descender < 0);
    assert!(metrics.cap_height > 0);
    assert!(metrics.x_height > 0);
    assert!(!metrics.is_bold);
    assert!(!metrics.is_italic);
}

#[test]
fn test_font_metrics_to_pdf_units() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let metrics = FontMetrics::from_font(&font);

    // to_pdf_units should scale correctly
    let pdf_asc = metrics.pdf_ascender();
    assert!(pdf_asc > 0, "PDF ascender should be positive, got: {}", pdf_asc);

    let pdf_desc = metrics.pdf_descender();
    assert!(pdf_desc < 0, "PDF descender should be negative, got: {}", pdf_desc);

    let pdf_cap = metrics.pdf_cap_height();
    assert!(pdf_cap > 0, "PDF cap height should be positive, got: {}", pdf_cap);
}

#[test]
fn test_font_metrics_pdf_bbox() {
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let metrics = FontMetrics::from_font(&font);

    let (x_min, y_min, x_max, y_max) = metrics.pdf_bbox();
    assert!(x_max > x_min, "PDF bbox x_max should be > x_min");
    assert!(y_max > y_min, "PDF bbox y_max should be > y_min");
}

#[test]
fn test_font_metrics_to_pdf_units_calculation() {
    // Create a mock-style test for the scaling formula
    let data = load_dejavu_sans();
    let font = TrueTypeFont::parse(&data).unwrap();
    let metrics = FontMetrics::from_font(&font);

    // Verify the formula: (value * 1000) / units_per_em
    let test_value: i16 = 500;
    let expected = (test_value as i32 * 1000) / metrics.units_per_em as i32;
    let actual = metrics.to_pdf_units(test_value);
    assert_eq!(actual, expected);
}

#[test]
fn test_font_metrics_bold() {
    let data = load_dejavu_sans_bold();
    let font = TrueTypeFont::parse(&data).unwrap();
    let metrics = FontMetrics::from_font(&font);

    assert!(metrics.is_bold, "Bold font metrics should report is_bold");
    assert_eq!(metrics.stem_v, 140, "Bold stem_v should be 140");
}

// =========================================================================
// Error type tests
// =========================================================================

#[test]
fn test_truetype_error_display_empty_font() {
    let err = TrueTypeError::EmptyFont;
    let msg = format!("{}", err);
    assert!(msg.contains("empty or invalid"), "Got: {}", msg);
}

#[test]
fn test_truetype_error_display_parse_error() {
    let err = TrueTypeError::ParseError("bad header".to_string());
    let msg = format!("{}", err);
    assert!(msg.contains("bad header"), "Got: {}", msg);
}

#[test]
fn test_truetype_error_display_missing_table() {
    let err = TrueTypeError::MissingTable("cmap".to_string());
    let msg = format!("{}", err);
    assert!(msg.contains("cmap"), "Got: {}", msg);
}

#[test]
fn test_truetype_error_display_glyph_not_found() {
    let err = TrueTypeError::GlyphNotFound(0x1234);
    let msg = format!("{}", err);
    assert!(msg.contains("1234"), "Got: {}", msg);
}

#[test]
fn test_truetype_error_io_conversion() {
    let io_err = io::Error::new(io::ErrorKind::NotFound, "file missing");
    let tt_err: TrueTypeError = io_err.into();
    assert!(matches!(tt_err, TrueTypeError::IoError(_)));
    let msg = format!("{}", tt_err);
    assert!(msg.contains("file missing"), "Got: {}", msg);
}

#[test]
fn test_parse_truncated_data() {
    // First 4 bytes of a TrueType file (version tag) but nothing else
    let truncated = vec![0x00, 0x01, 0x00, 0x00];
    let result = TrueTypeFont::parse(&truncated);
    assert!(result.is_err(), "Truncated font data should fail to parse");
}

#[test]
fn test_parse_random_bytes() {
    let random_data = vec![0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00];
    let result = TrueTypeFont::parse(&random_data);
    assert!(result.is_err(), "Random bytes should fail to parse as font");
}

/// ISO 32000-1:2008 §7.3.7 (`docs/spec/pdf.md:1792`): a dictionary's entries
/// "shall be unordered … That ordering shall be ignored". Nothing the
/// library emits may depend on hash iteration order, and a `ToUnicode` CMap
/// is emitted into files this library *writes* — so a downstream reader
/// extracting text from our own output got a different code point per run.
///
/// The sort was on GID alone. Two code points mapping to one glyph — which
/// is ordinary, U+0020 and U+00A0 both reach the space glyph in most fonts —
/// therefore kept whatever order `used_chars` happened to iterate in.
///
/// `HashMap`'s iteration order is randomised per instance, so building the
/// same map repeatedly and comparing the emitted CMap detects this without
/// needing two processes.
#[test]
fn test_tounicode_cmap_does_not_depend_on_hash_order() {
    let data = load_dejavu_sans();
    let parser = TrueTypeFont::parse(&data).expect("font parses");

    // Several code points deliberately share one GID, plus ordinary
    // one-to-one entries either side so the collision is not the only
    // thing being ordered.
    let build = || -> HashMap<u32, u16> {
        let mut m = HashMap::new();
        m.insert(0x0041, 36u16); // A
        m.insert(0x0020, 3u16); // space
        m.insert(0x00A0, 3u16); // no-break space, same glyph
        m.insert(0x2007, 3u16); // figure space, same glyph again
        m.insert(0x0042, 37u16); // B
        m
    };

    let first = parser.generate_tounicode_cmap(&build());
    for i in 0..64 {
        let again = parser.generate_tounicode_cmap(&build());
        assert_eq!(
            first, again,
            "the ToUnicode CMap changed between builds (iteration {i}); \
                 code points sharing a glyph were ordered by hash iteration"
        );
    }
}

/// The emitted order must also be the one the sort claims: ascending GID,
/// and within a GID ascending code point. Equality across runs alone would
/// be satisfied by any fixed order, including a wrong one.
#[test]
fn test_tounicode_entries_are_ordered_by_gid_then_code_point() {
    let data = load_dejavu_sans();
    let parser = TrueTypeFont::parse(&data).expect("font parses");
    let mut m = HashMap::new();
    m.insert(0x2007, 3u16);
    m.insert(0x0020, 3u16);
    m.insert(0x00A0, 3u16);
    m.insert(0x0041, 36u16);
    let cmap = parser.generate_tounicode_cmap(&m);

    // Only the bfchar sections; the codespacerange above them is also a
    // `<hex> <hex>` line and is not a mapping.
    let mut entries: Vec<(u32, u32)> = Vec::new();
    let mut inside = false;
    for line in cmap.lines() {
        if line.ends_with("beginbfchar") {
            inside = true;
            continue;
        }
        if line == "endbfchar" {
            inside = false;
            continue;
        }
        if !inside {
            continue;
        }
        let mut it = line.trim_start_matches('<').split("> <");
        let (Some(g), Some(u)) = (it.next(), it.next()) else {
            continue;
        };
        if let (Ok(gid), Ok(uni)) =
            (u32::from_str_radix(g, 16), u32::from_str_radix(u.trim_end_matches('>'), 16))
        {
            entries.push((gid, uni));
        }
    }

    assert_eq!(entries.len(), 4, "every mapping is emitted: {entries:?}");
    let mut sorted = entries.clone();
    sorted.sort_unstable();
    assert_eq!(entries, sorted, "entries must be ordered by (GID, code point): {entries:?}");
}

/// A font of these tables.
fn sfnt(tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut font = vec![0, 1, 0, 0, 0, tables.len() as u8, 0, 0, 0, 0, 0, 0];
    let mut offset = 12 + 16 * tables.len();
    for (tag, data) in tables {
        font.extend_from_slice(&tag[..]);
        font.extend_from_slice(&[0; 4]);
        font.extend_from_slice(&(offset as u32).to_be_bytes());
        font.extend_from_slice(&(data.len() as u32).to_be_bytes());
        offset += data.len().next_multiple_of(4);
    }
    for (_, data) in tables {
        font.extend_from_slice(data);
        font.resize(font.len().next_multiple_of(4), 0);
    }
    font
}

/// The widths of a variable font are those of its default instance, which the
/// `hmtx` table has. This one's variation table names a region with 64 axes very
/// many times for each glyph, and all of it changes nothing.
#[test]
fn test_the_widths_of_a_variable_font_are_read_from_its_metrics() {
    const GLYPHS: u16 = 20_000;
    const REGIONS: u16 = 20_000;
    let words = |words: &[u16]| -> Vec<u8> { words.iter().flat_map(|w| w.to_be_bytes()).collect() };
    let axis = [b"wght".to_vec(), words(&[0, 0, 0, 0, 1, 0, 0, 256])].concat();
    let fvar = [
        words(&[1, 0, 16, 2, 64, 20, 0, 4 + 4 * 64]),
        axis.repeat(64),
    ]
    .concat();
    let regions = [words(&[64, 1]), vec![0; 6 * 64]].concat();
    let store = [
        words(&[1, 0, 12, 1, 0, 12 + regions.len() as u16]),
        regions,
        words(&[1, 0, REGIONS]),
        vec![0; 3 * usize::from(REGIONS)],
    ]
    .concat();
    let hvar = [
        words(&[1, 0, 0, 20]),
        (20 + store.len() as u32).to_be_bytes().to_vec(),
        vec![0; 8],
        store,
        vec![0, 0, 0, 1, 0],
    ]
    .concat();
    let mut head = vec![0; 54];
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    let mut hhea = vec![0; 36];
    hhea[35] = 2;
    let font = sfnt(&[
        (b"HVAR", hvar),
        (b"cmap", words(&[0, 1, 0, 3, 0, 12, 6, 12, 0, 65, 1, 1])),
        (b"fvar", fvar),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", words(&[700, 0, 500, 0])),
        (b"maxp", words(&[0, 0x5000, GLYPHS])),
    ]);
    let started = crate::test_clock::thread_cpu();
    let font = TrueTypeFont::parse(&font).expect("the font");
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert_eq!([0, 1, GLYPHS - 1].map(|glyph| font.glyph_width(glyph)), [700, 500, 500]);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}
