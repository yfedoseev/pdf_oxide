#[test]
fn test_font_bytes_come_from_the_database_that_holds_the_face() {
    let regular = include_bytes!("../../../tests/fixtures/fonts/DejaVuSans.ttf").to_vec();
    let mono = include_bytes!("../../../tests/fixtures/fonts/DejaVuSansMono.ttf").to_vec();
    let mut first = fontdb::Database::new();
    first.load_font_data(regular.clone());
    let mut second = fontdb::Database::new();
    second.load_font_data(mono.clone());
    let id_first = first.faces().next().unwrap().id;
    let id_second = second.faces().next().unwrap().id;
    let (bytes_first, _) = cached_font_bytes(id_first, &first).unwrap();
    let (bytes_second, _) = cached_font_bytes(id_second, &second).unwrap();
    assert_eq!(bytes_first.len(), regular.len());
    assert_eq!(
        bytes_second.len(),
        mono.len(),
        "the second database's face got the first's bytes"
    );
}
/// A name that is an encoding or a resource name says nothing of the
/// script; a Simplified Chinese family does.
#[test]
fn test_only_a_chinese_family_name_is_taken_for_a_chinese_face() {
    assert!(!names_a_simplified_chinese_face("Identity"));
    assert!(!names_a_simplified_chinese_face("Identity-H"));
    assert!(!names_a_simplified_chinese_face("F1"));
    assert!(!names_a_simplified_chinese_face("Helvetica"));
    assert!(names_a_simplified_chinese_face("SimSun"));
    assert!(names_a_simplified_chinese_face("ABCDEF-KaiTi"));
    assert!(names_a_simplified_chinese_face("GB2312-80"));
}

use super::*;

/// A font's Type 1 program is read from that font's own bytes and kept
/// with the font: two fonts whose programs have one length each draw
/// with their own, however their buffers were allocated, and asking a
/// font twice parses its program once.
#[test]
fn test_a_type1_program_is_kept_with_its_own_font() {
    use crate::fonts::type1_program::synth::{build_pfa, square_charstring};
    let first = build_pfa(&[("a", square_charstring())], &[(97, "a")]);
    let second = build_pfa(&[("z", square_charstring())], &[(97, "z")]);
    assert_eq!(first.len(), second.len(), "the two programs have one length");
    let font_with = |data: Vec<u8>| {
        let mut font = make_simple_test_font();
        font.embedded_font_data = Some(Arc::new(data));
        font
    };
    let (font_a, font_z) = (font_with(first), font_with(second));
    crate::work::reset();
    let read_a = font_a.type1_program().expect("first program");
    let read_z = font_z.type1_program().expect("second program");
    assert!(read_a.has_glyph("a") && !read_a.has_glyph("z"));
    assert!(read_z.has_glyph("z") && !read_z.has_glyph("a"), "a font read another's program");
    let again = font_a.type1_program().expect("first program again");
    assert!(
        Arc::ptr_eq(&read_a, &again),
        "a font's program is parsed again when asked again"
    );
    assert_eq!(crate::work::count(crate::work::Work::Type1ProgramParses), 2);
}

#[test]
fn test_a_text_knockout_guard_restores_the_setting_before_it() {
    let on = || TEXT_KNOCKOUT.with(|k| !matches!(*k.borrow(), TextKnockout::Off));
    assert!(!on());
    {
        let _outer = TextKnockoutGuard::begin(true);
        assert!(on());
        {
            let _suspended = TextKnockoutGuard::begin(false);
            assert!(!on());
        }
        assert!(on());
    }
    assert!(!on());
}
use crate::content::graphics_state::GraphicsState;
use crate::fonts::{Encoding, FontInfo, VerticalMetrics};
use std::collections::HashMap;

/// Counts the times a substitute face was searched for in the font
/// database. A text show that names a non-embedded font pays this
/// search, and its result is the same for the same name; the count is how
/// a test tells a memoised lookup from a repeated one. It lives in the
/// test module rather than beside the rasteriser because
/// `tests/test_declared_diagnostics_are_raised.rs` reads each source file
/// up to its first `#[cfg(test)]` to find the warnings it raises, and a
/// test-only item ahead of `WarningCategory::Font` would hide it.
pub(super) static SUBSTITUTE_SEARCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// A non-embedded font's substitute is searched for once per rasteriser,
/// not once per text show.
///
/// `load_font_data` walks a list of family names — the PDF's own, the
/// metric-compatible stand-ins of a standard-14 face, then the generic
/// classes — and each is a query over every installed face. A page of
/// Courier text asks the same question at every `Tj`, and the answer
/// cannot change within one rasteriser: its database is fixed at
/// construction. So the second ask must not search again. Two distinct
/// names still search twice, which is what shows the counter moves at all.
#[test]
fn a_substitute_face_is_searched_for_once_per_name() {
    use std::sync::atomic::Ordering;
    let rasterizer = TextRasterizer::new();
    SUBSTITUTE_SEARCHES.store(0, Ordering::Relaxed);
    let first = rasterizer.load_font_data("Courier", Some(33), None);
    let after_first = SUBSTITUTE_SEARCHES.load(Ordering::Relaxed);
    assert_eq!(after_first, 1, "the first ask searches");
    let second = rasterizer.load_font_data("Courier", Some(33), None);
    assert_eq!(
        SUBSTITUTE_SEARCHES.load(Ordering::Relaxed),
        1,
        "the second ask for the same name must not search the database again"
    );
    assert_eq!(
        first.as_ref().map(|(id, _, i)| (*id, *i)),
        second.as_ref().map(|(id, _, i)| (*id, *i)),
        "and it must answer the same"
    );
    rasterizer.load_font_data("Times-Roman", Some(34), None);
    assert_eq!(
        SUBSTITUTE_SEARCHES.load(Ordering::Relaxed),
        2,
        "a different name is a different question and searches once"
    );
}

/// A run with no drops must produce no warning.
#[test]
fn empty_glyph_drop_tally_produces_no_warning() {
    assert!(GlyphDropTally::default().warning("AnyFont").is_none());
}

/// The warning names the font, the first dropped glyph, and the count.
#[test]
fn glyph_drop_warning_names_font_first_glyph_and_count() {
    let mut tally = GlyphDropTally::default();
    tally.record("no outline", 0x41, 7);
    tally.record("no glyph id", 0x42, 0);
    tally.record("no outline", 0x43, 9);
    let warning = tally
        .warning("AAAAAA+Broken")
        .expect("recorded drops must warn");
    assert_eq!(warning.category, crate::extractors::warnings::WarningCategory::GlyphDropped);
    assert!(warning.message.contains("AAAAAA+Broken"));
    assert!(warning.message.contains("3 glyph(s)"));
    assert!(warning.message.contains("0x41"));
    assert!(warning.message.contains("(glyph 7)"));
    assert!(warning.message.contains("no outline"));
}

/// A font is named once per page, not once per text run and not
/// once per process: the latch clears with `reset_page_warnings`, so the
/// next page names the same broken font again.
#[test]
fn glyph_drop_report_is_once_per_font_per_page() {
    let rasterizer = TextRasterizer::with_fontdb(std::sync::Arc::new(fontdb::Database::new()));
    assert!(rasterizer.first_report_for("OncePerPage+UniqueA"));
    assert!(!rasterizer.first_report_for("OncePerPage+UniqueA"));
    assert!(rasterizer.first_report_for("OncePerPage+UniqueB"));

    rasterizer.reset_page_warnings();
    assert!(rasterizer.first_report_for("OncePerPage+UniqueA"));
}

/// Query helper: the family name the CJK fallback resolver looks up.
#[cfg(feature = "cjk-render-fallback")]
fn query_droid_fallback(db: &fontdb::Database) -> Option<fontdb::ID> {
    db.query(&fontdb::Query {
        families: &[fontdb::Family::Name("Droid Sans Fallback")],
        weight: fontdb::Weight::NORMAL,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    })
}

/// The bundled CJK fallback (feature `cjk-render-fallback`) must provide
/// real glyph coverage for the Adobe predefined character collections even
/// on a host with NO fonts installed. Build a database holding only the
/// bundled face — deliberately skipping `load_system_fonts` — and confirm
/// it is both discoverable under the family name the resolver queries and
/// able to outline representative CJK glyphs. Host-independent: it never
/// consults system fonts.
#[cfg(feature = "cjk-render-fallback")]
#[test]
fn bundled_cjk_fallback_covers_cjk_without_system_fonts() {
    let mut db = fontdb::Database::new();
    db.load_font_data(
        crate::fonts::form_fallback::font_bytes(crate::fonts::form_fallback::Fallback::Cjk)
            .to_vec(),
    );
    let id = query_droid_fallback(&db)
        .expect("bundled Droid Sans Fallback must be queryable by family name");

    // Representative Japanese kanji / Chinese hanzi / Korean hangul from
    // the Adobe-Japan1 / Adobe-GB1 / Adobe-Korea1 collections.
    let covered = db
        .with_face_data(id, |data, index| {
            let face = parse_render_face(data, index).expect("parse bundled face");
            ['東', '中', '가']
                .iter()
                .all(|&c| face.glyph_index(c).is_some())
        })
        .expect("bundled face data must be present");
    assert!(covered, "bundled CJK fallback must cover representative CJK glyphs");
}

/// The process-wide system font database must always expose a CJK-capable
/// "Droid Sans Fallback" face when the feature is on — the guaranteed
/// last-resort lookup key `get_cjk_fallback_cached` and `load_font_data`
/// rely on. Without the feature this would be absent on a CJK-fontless host
/// and composite fonts with no embedded outlines would render blank.
#[cfg(feature = "cjk-render-fallback")]
#[test]
fn system_fontdb_registers_cjk_fallback() {
    assert!(
        query_droid_fallback(&system_fontdb()).is_some(),
        "system_fontdb must expose Droid Sans Fallback under cjk-render-fallback"
    );
}

/// §9.7.4.2: only an undescribed, non-embedded Identity CIDFont with no
/// /ToUnicode identifies no glyph.
#[test]
fn test_only_an_undescribed_identity_cidfont_names_no_glyph() {
    assert!(cids_name_no_characters(&make_vertical_test_font()));
    let described = FontInfo {
        cid_font_described: true,
        names_font_program: false,
        ..make_vertical_test_font()
    };
    assert!(!cids_name_no_characters(&described));
    let embedded = FontInfo {
        embedded_font_data: Some(Arc::new(vec![0u8; 4])),
        ..make_vertical_test_font()
    };
    assert!(!cids_name_no_characters(&embedded));
    let japan = FontInfo {
        cid_system_info: Some(crate::fonts::CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Japan1".to_string(),
            supplement: 6,
        }),
        ..make_vertical_test_font()
    };
    assert!(!cids_name_no_characters(&japan));
}

/// Build a minimal Type0 FontInfo for advance-measurement tests.
/// All horizontal widths are 1000 (one full em) and vertical metrics
/// default to [`VerticalMetrics::SPEC_DEFAULT`] (`w1y = -1000`,
/// `v_x = 500`, `v_y = 880`). Identity-V signals vertical writing.
fn make_vertical_test_font() -> FontInfo {
    FontInfo {
        base_font: "TestVertical".to_string(),
        subtype: "Type0".to_string(),
        encoding: Encoding::Identity,
        to_unicode: None,
        font_weight: None,
        flags: None,
        stem_v: None,
        ascent: crate::layout::text_block::DEFAULT_ASCENT_EM,
        declared_ascent: None,
        declared_descent: None,
        descent: crate::layout::text_block::DEFAULT_DESCENT_EM,
        embedded_font_data: None,
        truetype_cmap: std::sync::OnceLock::new(),
        embedded_glyph_names: std::sync::OnceLock::new(),
        cid_unicode_guessed: std::sync::OnceLock::new(),
        load_warnings: Vec::new(),
        cid_codes_are_glyph_ids: std::sync::OnceLock::new(),
        cid_font_described: false,
        names_font_program: false,
        is_truetype_font: false,
        widths: None,
        first_char: None,
        last_char: None,
        font_matrix_a: 0.001,
        type3_em: None,
        default_width: 1000.0,
        cid_to_gid_map: Some(crate::fonts::CIDToGIDMap::Identity),
        cid_system_info: None,
        cid_font_type: Some("CIDFontType2".to_string()),
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: true,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: HashMap::new(),
        base_encoding: None,
        wmode: 1,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    }
}

/// `measure_text_bytes` must return |w1y * font_size / 1000| per glyph
/// in vertical mode — independent of the horizontal width, which would
/// drive the answer in WMode 0. Two-byte Identity-V CIDs `<0001 0002>`
/// at font size 12 advance by `|-1000 * 12 / 1000| * 2 = 24.0`.
#[test]
fn measure_text_bytes_advances_along_y_in_vertical_mode() {
    let font = make_vertical_test_font();
    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 1;

    let bytes: &[u8] = &[0x00, 0x01, 0x00, 0x02];
    let advance = measure_text_bytes(bytes, &gs, Some(&font));

    // |w1y| = 1000, two glyphs, font size 12 ⇒ 24.0 magnitude.
    assert!(
        (advance.abs() - 24.0).abs() < 0.01,
        "expected ~|24.0| advance in vertical mode, got {}",
        advance
    );
    // Sign: w1y is negative, so the displacement is negative.
    assert!(
        advance < 0.0,
        "vertical advance must be negative (spec default w1y = -1000), got {}",
        advance
    );
}

/// Same font in horizontal mode (toggle wmode to 0) advances by the
/// horizontal width — `1000 * 12 / 1000 = 12` per glyph, total 24.
#[test]
fn measure_text_bytes_advances_along_x_in_horizontal_mode() {
    let font = make_vertical_test_font();
    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 0;

    let bytes: &[u8] = &[0x00, 0x01, 0x00, 0x02];
    let advance = measure_text_bytes(bytes, &gs, Some(&font));

    assert!(
        (advance - 24.0).abs() < 0.01,
        "expected ~24.0 advance in horizontal mode, got {}",
        advance
    );
    assert!(advance > 0.0, "horizontal advance must be positive");
}

/// `measure_text_bytes` MUST NOT apply Tz (horizontal scaling) to
/// vertical w1y advances. Per ISO 32000-1 §9.4.4 the vertical formula
/// is `ty = w1y * Tfs + Tc + Tw` with no Th factor; §9.3.4 defines Tz
/// as glyph stretching along the horizontal direction only.
#[test]
fn measure_text_bytes_ignores_tz_in_vertical_mode() {
    let font = make_vertical_test_font();
    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 1;
    gs.horizontal_scaling = 200.0; // Tz=200: would double an H advance

    let bytes: &[u8] = &[0x00, 0x01];
    let advance = measure_text_bytes(bytes, &gs, Some(&font));

    // |w1y * fs / 1000| = 12.0 (NOT 24.0 — Tz must not apply).
    assert!(
        (advance.abs() - 12.0).abs() < 0.01,
        "Tz=200 must NOT scale vertical advance: expected 12, got {}",
        advance.abs()
    );
}

/// Char spacing (Tc) and word spacing (Tw) in vertical mode also
/// ignore Tz per §9.4.4.
#[test]
fn measure_text_bytes_vertical_tc_tw_skip_tz() {
    let font = make_vertical_test_font();
    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 1;
    gs.horizontal_scaling = 200.0;
    gs.char_space = 3.0;

    // Single CID: advance = w1y*fs/1000 + Tc = -12 + 3 = -9 (Tz ignored)
    // If Tz applied, the result would be (-12 + 3) * 2 = -18.
    let bytes: &[u8] = &[0x00, 0x01];
    let advance = measure_text_bytes(bytes, &gs, Some(&font));
    assert!(
        ((-advance) - 9.0).abs() < 0.01,
        "vertical Tc must NOT pick up Tz: expected -9, got {}",
        advance
    );
}

/// Minimal simple (non-Type0) FontInfo for word-spacing tests — every
/// content byte is inherently single-byte, so `get_byte_mode` always
/// resolves to `ByteMode::OneByte` for it.
fn make_simple_test_font() -> FontInfo {
    let mut font = make_vertical_test_font();
    font.subtype = "Type1".to_string();
    font.encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    font.cid_to_gid_map = None;
    font.cid_font_type = None;
    font.wmode = 0;
    font
}

/// Per ISO 32000-1:2008 §9.3.3, Tw applies only to the single-byte
/// character code 32 — never to the byte value 32 inside a multi-byte
/// code. A 2-byte Identity CID `<0020>` (code 32, but a 2-byte code)
/// must NOT receive word spacing, even though the raw code equals 32.
#[test]
fn measure_text_bytes_skips_tw_for_multibyte_cid_32() {
    let font = make_vertical_test_font(); // Type0, Identity (2-byte codes)
    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 0;
    gs.word_space = 100.0;

    let bytes: &[u8] = &[0x00, 0x20]; // 2-byte CID 32
    let advance = measure_text_bytes(bytes, &gs, Some(&font));

    // Glyph width only (1000/1000 * 12 = 12); Tw must be excluded.
    assert!(
        (advance - 12.0).abs() < 0.01,
        "Tw must not apply to a 2-byte CID 32, expected 12.0, got {}",
        advance
    );
}

/// Control for the test above: a *simple* font's single-byte code 32
/// is exactly the case §9.3.3 targets, so Tw must still apply there.
/// §9.4.4 and §9.3.3: the no-font fallback advances by (w + Tc + Tw) × Th,
/// with Tw only for the single-byte code 32.
#[test]
fn fallback_advance_takes_th_and_tw_on_code_32_only() {
    let raster = TextRasterizer::new();
    let mut pixmap = Pixmap::new(50, 50).unwrap();
    let paint = Paint::default();
    let mut gs = GraphicsState::new();
    gs.font_size = 10.0; // fallback glyph width 6
    gs.horizontal_scaling = 50.0;
    gs.word_space = 5.0;
    let adv = |text: &str, bytes: &[u8], pixmap: &mut Pixmap| {
        raster
            .render_text_fallback(pixmap, text, bytes, &paint, Transform::identity(), &gs, None)
            .unwrap()
    };
    // (6 + 6 + 5 + 6) × 0.5
    assert!((adv("a b", b"a b", &mut pixmap) - 11.5).abs() < 1e-4);
    // A two-byte code decoding to a space takes no Tw: 6 × 0.5.
    assert!((adv(" ", &[0, 32], &mut pixmap) - 3.0).abs() < 1e-4);
}

#[test]
fn measure_text_bytes_applies_tw_for_single_byte_code_32() {
    let font = make_simple_test_font();
    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 0;
    gs.word_space = 100.0;

    let bytes: &[u8] = &[0x20]; // single-byte code 32
    let advance = measure_text_bytes(bytes, &gs, Some(&font));

    // Glyph width (12.0) + Tw (100.0) = 112.0.
    assert!(
        (advance - 112.0).abs() < 0.01,
        "Tw must apply to a single-byte code 32, expected 112.0, got {}",
        advance
    );
}

/// Two-glyph TJ array under WMode 1 reports the same magnitude as the
/// sum of per-glyph w1y * fs / 1000 — proving `measure_tj_array`
/// inherits `measure_text_bytes`' axis awareness rather than treating
/// the scalar as horizontal.
#[test]
fn measure_tj_array_aggregates_vertical_advance() {
    use crate::content::TextElement;

    let font = make_vertical_test_font();
    let mut font_cache = super::super::scope::Fonts::default();
    let named = super::super::scope::NamedFont {
        info: Arc::new(font),
        object: crate::object::Object::Null,
    };
    font_cache.hold("F1", named);

    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 1;
    gs.font_name = Some("F1".to_string());

    let rasterizer = TextRasterizer::new();
    let array = vec![
        TextElement::String(vec![0x00, 0x01]),
        // -250 offset shifts the cursor forward (negative in y for V).
        TextElement::Offset(-250.0),
        TextElement::String(vec![0x00, 0x02]),
    ];
    let total = rasterizer.measure_tj_array(&array, &gs, &font_cache);

    // Two glyphs: 2 * (w1y * fs / 1000) = 2 * -12 = -24
    // Offset:    -(-250)/1000 * 12 = +3
    // Total:     -21
    assert!(
        (total - (-21.0)).abs() < 0.01,
        "measure_tj_array total should be -21 in vertical mode, got {}",
        total
    );
}

/// The advance returned by the CJK substitution paint path must include
/// Th (horizontal scaling) per ISO 32000-1 §9.4.4
/// (`tx = ((w0·Tfs)+Tc+Tw)·Th`), matching `measure_text_bytes` — which
/// the same function falls back to when the bundled face is unavailable.
/// Halving Tz must halve the returned advance.
#[cfg(feature = "cjk-render-fallback")]
#[test]
fn substituted_cjk_advance_applies_horizontal_scaling() {
    let mut font = make_vertical_test_font();
    font.wmode = 0;
    font.cjk_substitution =
        Some(crate::fonts::predefined_cidfont::CharacterCollection::AdobeJapan1);

    let rasterizer = TextRasterizer::with_fontdb(std::sync::Arc::new(fontdb::Database::new()));
    let mut pixmap = Pixmap::new(16, 16).expect("pixmap");
    let paint = Paint::default();
    // CID 1200 (一) twice — default width 1000 ⇒ 10 pt per glyph at Tfs 10.
    let bytes: &[u8] = &[0x04, 0xB0, 0x04, 0xB0];

    let advance_at = |h_scaling: f32, pixmap: &mut Pixmap| {
        let mut gs = GraphicsState::new();
        gs.font_size = 10.0;
        gs.text_wmode = 0;
        gs.horizontal_scaling = h_scaling;
        rasterizer
            .render_substituted_cjk(
                pixmap,
                bytes,
                &font,
                crate::fonts::predefined_cidfont::CharacterCollection::AdobeJapan1,
                &paint,
                Transform::identity(),
                &gs,
                None,
            )
            .expect("substituted render")
    };

    let full = advance_at(100.0, &mut pixmap);
    let half = advance_at(50.0, &mut pixmap);

    assert!((full - 20.0).abs() < 0.01, "Th=100% advance should be 20.0, got {full}");
    assert!(
        (half - 10.0).abs() < 0.01,
        "Th=50% must halve the returned advance (§9.4.4 tx·Th): got {half}, full was {full}"
    );
}

/// §11.7.4.4: text mode 2 under transparency is one object — the stroke
/// knocks out the fill, so a stroke pixel inside the glyph shows the
/// stroke over the backdrop alone.
#[test]
fn fill_and_stroke_glyph_is_one_object() {
    let mut pb = PathBuilder::new();
    pb.push_rect(tiny_skia::Rect::from_xywh(10.0, 10.0, 40.0, 40.0).unwrap());
    let path = pb.finish().unwrap();
    let mut pixmap = Pixmap::new(60, 60).unwrap();
    pixmap.fill(tiny_skia::Color::from_rgba8(255, 0, 0, 255));
    let mut gs = GraphicsState::new();
    gs.render_mode = 2;
    gs.line_width = 10.0;
    gs.fill_alpha = 0.5;
    gs.stroke_alpha = 0.5;
    gs.stroke_color_rgb = (0.0, 1.0, 0.0);
    let mut fill = Paint::default();
    fill.set_color(tiny_skia::Color::from_rgba(0.0, 0.0, 1.0, 0.5).unwrap());
    paint_glyph_outline(&mut pixmap, &path, &fill, &gs, Transform::identity(), 1.0, None);
    // (12, 30): inside the square, under the stroke.
    let p = pixmap.pixel(12, 30).unwrap().demultiply();
    assert!(p.red().abs_diff(128) <= 6 && p.green().abs_diff(128) <= 6 && p.blue() <= 6);
    // (30, 30): fill only.
    let p = pixmap.pixel(30, 30).unwrap().demultiply();
    assert!(p.red().abs_diff(128) <= 6 && p.blue().abs_diff(128) <= 6 && p.green() <= 6);
}

/// §9.3.6: a stroked glyph outline takes the dash pattern, its lengths
/// carried into glyph space like the line width.
#[test]
fn stroked_glyph_outline_is_dashed() {
    let mut pb = PathBuilder::new();
    pb.move_to(10.0, 2.0);
    pb.line_to(10.0, 62.0);
    let path = pb.finish().unwrap();
    let ink_runs = |dash: Vec<f32>| {
        let mut pixmap = Pixmap::new(20, 64).unwrap();
        let mut gs = GraphicsState::new();
        gs.render_mode = 1;
        gs.line_width = 2.0;
        gs.dash_pattern = (dash, 0.0);
        gs.stroke_color_rgb = (0.0, 0.0, 0.0);
        paint_glyph_outline(
            &mut pixmap,
            &path,
            &Paint::default(),
            &gs,
            Transform::identity(),
            1.0,
            None,
        );
        let mut runs = 0;
        let mut inked = false;
        for y in 0..64 {
            let dark = pixmap.pixel(10, y).is_some_and(|p| p.alpha() > 128);
            if dark && !inked {
                runs += 1;
            }
            inked = dark;
        }
        runs
    };
    assert_eq!(ink_runs(Vec::new()), 1);
    assert!(ink_runs(vec![5.0, 5.0]) >= 5);
}

/// §9.3.4: Tz compresses the glyph itself, not only its advance: the
/// ink of a substituted glyph at 50 % is half as wide as at 100 %.
#[cfg(feature = "cjk-render-fallback")]
#[test]
fn substituted_cjk_glyph_is_compressed_by_horizontal_scaling() {
    let mut font = make_vertical_test_font();
    font.wmode = 0;
    font.cjk_substitution =
        Some(crate::fonts::predefined_cidfont::CharacterCollection::AdobeJapan1);
    let rasterizer = TextRasterizer::with_fontdb(std::sync::Arc::new(fontdb::Database::new()));
    let paint = Paint::default();
    // CID 1200 (一), a horizontal stroke, at Tfs 40.
    let bytes: &[u8] = &[0x04, 0xB0];
    let ink_width = |h_scaling: f32| {
        let mut pixmap = Pixmap::new(80, 80).expect("pixmap");
        let mut gs = GraphicsState::new();
        gs.font_size = 40.0;
        gs.text_wmode = 0;
        gs.horizontal_scaling = h_scaling;
        rasterizer
            .render_substituted_cjk(
                &mut pixmap,
                bytes,
                &font,
                crate::fonts::predefined_cidfont::CharacterCollection::AdobeJapan1,
                &paint,
                Transform::from_row(1.0, 0.0, 0.0, -1.0, 10.0, 60.0),
                &gs,
                None,
            )
            .expect("substituted render");
        let inked: Vec<u32> = (0..80u32)
            .filter(|&x| (0..80u32).any(|y| pixmap.pixel(x, y).is_some_and(|p| p.alpha() > 128)))
            .collect();
        inked.last().copied().unwrap_or(0) - inked.first().copied().unwrap_or(0)
    };
    let (full, half) = (ink_width(100.0), ink_width(50.0));
    assert!(full > 20, "the glyph paints: {full}");
    assert!(half * 2 <= full + 3 && half * 2 + 3 >= full, "100 % {full}, 50 % {half}");
}

/// A Type0 font whose CMap uses the UTF-8-codespace convention, as
/// opposed to `make_vertical_test_font`'s fixed 2-byte Identity CMap.
fn make_utf8_cmap_test_font() -> FontInfo {
    let mut font = make_vertical_test_font();
    font.encoding = Encoding::Standard("UniFull-UTF8-H".to_string());
    font.wmode = 0;
    font
}

/// `measure_text_bytes` must segment with `char_codes_with_widths`, so a
/// UTF-8-codespace CMap's single-byte code 0x20 still receives Tw
/// (ISO 32000-1 §9.3.3) even though the font routes through the UTF-8
/// branch rather than `TextCharIter`.
#[test]
fn measure_text_bytes_applies_tw_for_utf8_cmap_single_byte_space() {
    let font = make_utf8_cmap_test_font();
    let mut gs = GraphicsState::new();
    gs.font_size = 12.0;
    gs.text_wmode = 0;
    gs.word_space = 100.0;

    // 0xC3 0xA9 ("é", 2-byte UTF-8 code) followed by a literal 1-byte
    // space (0x20) — the space must stay segmented as width 1 and
    // receive Tw despite following a multi-byte code in the same run.
    let bytes: &[u8] = &[0xC3, 0xA9, 0x20];
    let advance = measure_text_bytes(bytes, &gs, Some(&font));

    // Glyph widths only matter as a constant offset here; what this
    // test asserts is the *delta* Tw contributes — isolate it by
    // diffing against the same bytes with word_space forced to 0.
    let mut gs_no_tw = gs.clone();
    gs_no_tw.word_space = 0.0;
    let advance_no_tw = measure_text_bytes(bytes, &gs_no_tw, Some(&font));

    assert!(
        (advance - advance_no_tw - 100.0).abs() < 0.01,
        "Tw must apply once for the trailing single-byte space in a UTF-8-CMap run, \
             got delta {}",
        advance - advance_no_tw
    );
}

/// §9.6.2.2's standard 14 and their TrueType names reduce to one family
/// each, whatever style suffix or vendor tail the producer appended.
#[test]
fn test_standard_family_is_recognised_under_its_spellings() {
    for name in [
        "Times-Roman",
        "Times New Roman",
        "TimesNewRomanPSMT",
        "Times-BoldItalic",
    ] {
        assert_eq!(standard_family_group(name), Some(StandardFamily::Times), "{name}");
    }
    for name in ["Arial", "ArialMT", "Arial,Bold", "Helvetica-BoldOblique"] {
        assert_eq!(standard_family_group(name), Some(StandardFamily::Helvetica), "{name}");
    }
    for name in ["Courier", "CourierNewPSMT", "Courier New,Italic"] {
        assert_eq!(standard_family_group(name), Some(StandardFamily::Courier), "{name}");
    }
    assert_eq!(standard_family_group("Symbol"), Some(StandardFamily::Symbol));
    // The symbolic two are drawn by code; the Latin families by character.
    assert!(draws_by_built_in_code("ZapfDingbats"));
    assert!(draws_by_built_in_code("ABCDEF+Symbol"));
    assert!(!draws_by_built_in_code("Helvetica"));
    for name in ["ZapfDingbats", "Dingbats"] {
        assert_eq!(standard_family_group(name), Some(StandardFamily::ZapfDingbats), "{name}");
    }
    for name in ["Georgia", "Xyzzy", "TeXGyreTermesX-Regular", "Arimo"] {
        assert_eq!(standard_family_group(name), None, "{name}");
    }
}

/// Table 332's GenericFontFamily: FixedPitch → Monospace first, Script →
/// Cursive first, otherwise the Serif/SansSerif order of the Serif bit.
#[test]
fn test_generic_families_follow_table_332() {
    use fontdb::Family;
    const NONSYMBOLIC: i32 = 1 << 5;
    assert_eq!(generic_font_families(Some(NONSYMBOLIC | 1))[0], Family::Monospace);
    assert_eq!(generic_font_families(Some(NONSYMBOLIC | (1 << 3)))[0], Family::Cursive);
    assert_eq!(generic_font_families(Some(NONSYMBOLIC | (1 << 1)))[0], Family::Serif);
    assert_eq!(generic_font_families(Some(NONSYMBOLIC))[0], Family::SansSerif);
    // A Symbolic font's clear Serif bit is silence: the old order stands.
    assert_eq!(generic_font_families(Some(1 << 2))[0], Family::Serif);
    assert_eq!(generic_font_families(None)[0], Family::Serif);
}

/// ISO 32000-1:2008 §9.8.2, Table 123 (`docs/spec/pdf.md:19454`): bit
/// position **2** of `/Flags` is Serif, and bit positions in that table are
/// 1-based, so the mask is `1 << 1`.
///
/// The generic fallback list was `[Serif, SansSerif]` unconditionally, so a
/// non-embedded font whose name matched no installed face always got a
/// serif one — body text that all four reference engines set in sans came
/// out serif on six unrelated documents. The metrics were right and nothing
/// was lost, but consistency across unrelated files is the tell: the choice
/// was made by the wrong criterion rather than by bad luck.
#[test]
fn test_generic_fallback_order_follows_the_serif_flag() {
    use fontdb::Family;

    // Serif bit clear: prefer a sans face.
    assert!(
        matches!(generic_family_order(Some(false)), [Family::SansSerif, Family::Serif]),
        "a font whose Serif flag is clear must try sans-serif first"
    );
    // Serif bit set: prefer a serif face.
    assert!(
        matches!(generic_family_order(Some(true)), [Family::Serif, Family::SansSerif]),
        "a font whose Serif flag is set must try serif first"
    );
    // No descriptor, or none with /Flags: no evidence, previous order stands.
    assert!(
        matches!(generic_family_order(None), [Family::Serif, Family::SansSerif]),
        "with no /Flags there is no evidence either way"
    );
}

/// The mask itself, against Table 123's 1-based bit positions. Getting this
/// off by one is the same mistake ForceBold carried (bit position 19 is
/// `1 << 18`), so it is pinned rather than assumed.
#[test]
fn test_serif_flag_is_table_123_bit_position_2() {
    // Bit position 2 is 1 << 1 == 0x02.
    assert_eq!(serif_flag_from_flags(Some(1 << 1)), Some(true));

    // Bit position 1 is FixedPitch and bit position 3 is Symbolic; neither
    // is Serif, and an off-by-one in either direction would read one of
    // them as it. Both are checked with Nonsymbolic also set, because
    // without it a clear Serif bit is not an answer at all — see
    // `test_symbolic_font_does_not_claim_to_be_sans_serif`.
    const NONSYM: i32 = 1 << 5;
    assert_eq!(
        serif_flag_from_flags(Some((1 << 0) | NONSYM)),
        Some(false),
        "FixedPitch is not Serif"
    );
    assert_eq!(
        serif_flag_from_flags(Some(1 << 2)),
        None,
        "Symbolic is not Serif — and is not sans either"
    );

    // The spec's own worked example: /Flags 262178 is bits 2, 6 and 19
    // (`docs/spec/pdf.md:19533`), so its Serif bit is set. A cross-check
    // that this mask agrees with the arithmetic used for ForceBold.
    assert_eq!(serif_flag_from_flags(Some(262178)), Some(true));
}

/// A **Symbolic** font's clear Serif bit is silence, not an answer.
///
/// Table 123 makes Symbolic (bit 3) and Nonsymbolic (bit 6) mutually
/// exclusive, and the shape flags classify a font against the standard
/// Latin set. A producer marking a font Symbolic is saying its glyphs are
/// outside that set, and then routinely sets no shape flag at all — the
/// whole word is `4`.
///
/// TeX-produced papers commonly do exactly this on a Times-clone face.
/// Reading their `0` as "sans" rendered them in the wrong face.
#[test]
fn test_symbolic_font_does_not_claim_to_be_sans_serif() {
    const SYMBOLIC: i32 = 1 << 2;
    const NONSYMBOLIC: i32 = 1 << 5;
    const SERIF: i32 = 1 << 1;

    // The TeX shape, verbatim: /Flags 4.
    assert_eq!(serif_flag_from_flags(Some(SYMBOLIC)), None);
    // Still nothing when other non-shape flags ride along.
    assert_eq!(serif_flag_from_flags(Some(SYMBOLIC | (1 << 6))), None);
    // A Symbolic font that DOES set Serif is still serif; the bit being
    // set is an answer whatever else is true.
    assert_eq!(serif_flag_from_flags(Some(SYMBOLIC | SERIF)), Some(true));
    // And the population the rule exists for is untouched: a Nonsymbolic
    // font that declines the Serif bit still asks for sans first.
    assert_eq!(serif_flag_from_flags(Some(NONSYMBOLIC)), Some(false));
    assert!(matches!(
        generic_family_order(serif_flag_from_flags(Some(NONSYMBOLIC))),
        [fontdb::Family::SansSerif, fontdb::Family::Serif]
    ));
    // A Symbolic font falls back the way it did before the Serif rule
    // existed.
    assert!(matches!(
        generic_family_order(serif_flag_from_flags(Some(SYMBOLIC))),
        [fontdb::Family::Serif, fontdb::Family::SansSerif]
    ));

    // No /Flags at all is no evidence, not "not serif".
    assert_eq!(serif_flag_from_flags(None), None);
}

/// A long string is shaped in pieces that end after a space, or where they are full, and
/// hold all of it together.
#[test]
fn test_a_long_string_is_shaped_in_pieces() {
    let pieces = |mut text: &str| {
        let mut lengths = Vec::new();
        while !text.is_empty() {
            let piece = piece_to_shape(text);
            lengths.push(piece.chars().count());
            text = &text[piece.len()..];
        }
        lengths
    };
    assert_eq!(pieces("short"), [5]);
    assert_eq!(pieces(&"é".repeat(2_500)), [1_024, 1_024, 452]);
    assert_eq!(pieces(&"é".repeat(1_024)), [1_024]);
    assert_eq!(pieces(&format!("{} {}", "a".repeat(700), "b".repeat(700))), [701, 700]);
    // A space in the first half would leave a piece too short.
    assert_eq!(pieces(&format!("{} {}", "a".repeat(100), "b".repeat(1_000))), [1_024, 77]);
}
