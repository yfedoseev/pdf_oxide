use super::*;

/// A legacy mixed-width CMap is segmented by lead byte: one byte below
/// 0x81, two from 0x81.
#[test]
fn test_legacy_cmap_codes_are_segmented_by_lead_byte() {
    let mut font = utf8_cmap_font();
    font.encoding = crate::fonts::Encoding::Standard("GBK-EUC-H".to_string());
    let codes: Vec<(u32, usize)> =
        TextCharIter::new(&[0xD5, 0xFD, 0x31, 0x32, 0x33], Some(&font)).collect();
    assert_eq!(codes, vec![(0xD5FD, 2), (0x31, 1), (0x32, 1), (0x33, 1)]);
    font.encoding = crate::fonts::Encoding::Standard("ETen-B5-H".to_string());
    let codes: Vec<(u32, usize)> = TextCharIter::new(&[0x41, 0xA4, 0x40], Some(&font)).collect();
    assert_eq!(codes, vec![(0x41, 1), (0xA440, 2)]);
}

/// A predefined CMap's codespace (§9.7.6.2) segments the string, codes
/// of four bytes included: GBK2K-H has one-, two- and four-byte codes.
#[test]
fn test_predefined_cmap_codespace_segments_four_byte_codes() {
    let mut font = utf8_cmap_font();
    font.encoding = crate::fonts::Encoding::Standard("GBK2K-H".to_string());
    font.encoding_cmap = crate::fonts::predefined_cmap::predefined_cmap("GBK2K-H");
    let codes: Vec<(u32, usize)> =
        TextCharIter::new(&[0x41, 0x81, 0x30, 0x84, 0x36, 0xB0, 0xA1], Some(&font)).collect();
    assert_eq!(codes, vec![(0x41, 1), (0x8130_8436, 4), (0xB0A1, 2)]);
}
/// The subset tag is six uppercase letters and `+` (§9.6.4); anything
/// else is part of the name.
#[test]
fn test_strip_subset_tag_removes_only_a_six_letter_tag() {
    assert_eq!(strip_subset_tag("GBKQRS+SerifText-Regular"), "SerifText-Regular");
    assert_eq!(strip_subset_tag("ABCDEF+FangSong_GB2312"), "FangSong_GB2312");
    assert_eq!(strip_subset_tag("GBK+Song"), "GBK+Song");
    assert_eq!(strip_subset_tag("abcdef+Times"), "abcdef+Times");
    assert_eq!(strip_subset_tag("ABCDEF+"), "ABCDEF+");
    assert_eq!(strip_subset_tag("Times-Roman"), "Times-Roman");
}

#[test]
fn test_gb_codepage_is_read_from_the_name_after_the_tag() {
    let mut font = utf8_cmap_font();
    font.subtype = "Type1".to_string();
    font.base_font = "GBKQRS+SerifText-Regular".to_string();
    assert!(!name_declares_gb_codepage(&font), "a random tag spelling GBK");
    font.base_font = "ABCDEF+FangSong_GB2312".to_string();
    assert!(name_declares_gb_codepage(&font), "GB2312 after the tag");
    font.base_font = "SimSun-GBK".to_string();
    assert!(name_declares_gb_codepage(&font), "untagged GBK name");
}

use crate::fonts::{CIDToGIDMap, Encoding, FontInfo, VerticalMetrics};
use std::collections::HashMap;

fn utf8_cmap_font() -> FontInfo {
    FontInfo {
        base_font: "TestUtf8CMap".to_string(),
        subtype: "Type0".to_string(),
        encoding: Encoding::Standard("UniFull-UTF8-H".to_string()),
        to_unicode: None,
        font_weight: None,
        flags: None,
        stem_v: None,
        ascent: crate::model::text::DEFAULT_ASCENT_EM,
        declared_ascent: None,
        declared_descent: None,
        descent: crate::model::text::DEFAULT_DESCENT_EM,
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
        cid_to_gid_map: Some(CIDToGIDMap::Identity),
        cid_system_info: None,
        cid_font_type: Some("CIDFontType2".to_string()),
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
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
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    }
}

/// A simple font's codes are numbered one byte each, as its decode
/// numbers them, whatever its name says about a two-byte codepage.
#[test]
fn test_a_simple_fonts_codes_are_one_byte_each() {
    let mut font = utf8_cmap_font();
    font.subtype = "TrueType".to_string();
    font.base_font = "SimSun-GBK".to_string();
    font.cid_to_gid_map = None;
    font.cid_font_type = None;
    assert_eq!(
        codes_as_decoded(&[0x81, 0x40, 0x20], &font),
        vec![(0x81, 1), (0x40, 1), (0x20, 1)]
    );
}

/// A code that decodes to several characters gives each of them its own
/// position among the codes, so a consumer can count the code once; the
/// same code written twice gives two positions.
#[test]
fn test_each_char_carries_the_position_of_the_code_it_came_from() {
    let mut font = utf8_cmap_font();
    font.subtype = "TrueType".to_string();
    font.cid_to_gid_map = None;
    font.cid_font_type = None;
    font.encoding = Encoding::Custom(HashMap::from([(0xDE, '\u{FB01}'), (0x61, 'a')]));
    let (text, origins) = decode_text_with_origins(
        &[0xDE, 0x61, 0x61],
        Some(&font),
        DecodePolicy {
            preserve_unmapped: false,
            decompose_ligatures: true,
            question_mark_for_invalid: false,
        },
    );
    assert_eq!(text, "fiaa");
    let positions: Vec<(u32, usize, usize)> =
        origins.iter().map(|o| (o.code, o.width, o.index)).collect();
    assert_eq!(positions, vec![(0xDE, 1, 0), (0xDE, 1, 0), (0x61, 1, 1), (0x61, 1, 2)]);
}

/// A final byte cut short under a two-byte codespace is an invalid code,
/// not code 0xFFFF, which a `/ToUnicode` may map to a character.
#[test]
fn test_a_dangling_byte_under_two_byte_codes_is_no_code_ffff() {
    let mut font = utf8_cmap_font();
    font.encoding = Encoding::Identity;
    let codes: Vec<(u32, usize)> = TextCharIter::new(&[0x00, 0x41, 0xFF], Some(&font)).collect();
    assert_eq!(codes, vec![(0x0041, 2), (INVALID_CODE, 1)]);
    let whole: Vec<(u32, usize)> = TextCharIter::new(&[0xFF, 0xFF], Some(&font)).collect();
    assert_eq!(whole, vec![(0xFFFF, 2)], "a whole 0xFFFF is a code");
}

/// Under a mixed-width codespace, a lead byte the string ends after is
/// an invalid code, not the one-byte code its byte spells.
#[test]
fn test_a_code_cut_short_under_a_mixed_codespace_is_an_invalid_code() {
    let mut font = utf8_cmap_font();
    font.encoding = Encoding::Standard("Sample-H".to_string());
    font.encoding_cmap = Some(std::sync::Arc::new(crate::fonts::cmap::parse_cid_cmap(
        b"2 begincodespacerange <00> <7F> <8140> <9FFC> endcodespacerange",
    )));
    let codes: Vec<(u32, usize)> = TextCharIter::new(&[0x41, 0x81], Some(&font)).collect();
    assert_eq!(codes, vec![(0x41, 1), (INVALID_CODE, 1)]);
    let whole: Vec<(u32, usize)> = TextCharIter::new(&[0x81, 0x40], Some(&font)).collect();
    assert_eq!(whole, vec![(0x8140, 2)]);
}

/// Under a UTF-8 CMap, a sequence the string cuts short and a code of
/// three bytes are both `INVALID_CODE` for widths, never the lead byte
/// or 0xFFFF, which are codes of their own.
#[test]
fn test_a_utf8_code_cut_short_or_wider_than_two_bytes_is_no_short_code() {
    let font = utf8_cmap_font();
    let cut: Vec<(u32, usize)> = TextCharIter::new(&[0x41, 0xE4, 0xB8], Some(&font)).collect();
    assert_eq!(cut, vec![(0x41, 1), (INVALID_CODE, 2)]);
    let lead: Vec<(u32, usize)> = TextCharIter::new(&[0xC3], Some(&font)).collect();
    assert_eq!(lead, vec![(INVALID_CODE, 1)]);
    let three: Vec<(u32, usize)> = TextCharIter::new(&[0xE4, 0xB8, 0xAD], Some(&font)).collect();
    assert_eq!(three, vec![(INVALID_CODE, 3)]);
}

/// UTF-8-CMap codes are lead-byte-width segmented; an invalid lead byte
/// consumes exactly one byte, and a truncated tail clamps rather than
/// stalling the scan.
#[test]
fn utf8_codes_segments_by_lead_byte_width() {
    let bytes = [
        0x41, // 1-byte
        0xC3, 0xA9, // 2-byte
        0xE4, 0xB8, 0xAD, // 3-byte
        0xF0, 0x9F, 0x98, 0x80, // 4-byte
        0x80, // invalid lead: one byte
        0xE4, 0xB8, // truncated 3-byte tail: clamps to the 2 bytes left
    ];
    let codes: Vec<u32> = utf8_codes(&bytes).collect();
    assert_eq!(codes, vec![0x41, 0xC3A9, 0xE4B8AD, 0xF09F_9880, 0x80, 0xE4B8]);
}

/// The rasterizer's parallel CID/width arrays must be built from the same
/// segmentation the decode uses: for a UTF-8 codespace CMap that is
/// variable-width, not `TextCharIter`'s fixed grouping.
#[test]
fn char_codes_with_widths_uses_decode_segmentation_for_utf8_cmaps() {
    let font = utf8_cmap_font();
    assert!(font_has_utf8_cmap(&font), "fixture font must select the UTF-8 route");
    let bytes = [0x41, 0xC3, 0xA9, 0xE4, 0xB8, 0xAD];
    assert_eq!(
        char_codes_with_widths(&bytes, &font),
        vec![(0x41, 1), (0xC3A9, 2), (0xE4B8AD, 3)]
    );
}

/// A control code the font maps to nothing is no text; tab and printable
/// codes fall back to themselves.
#[test]
fn test_unmapped_control_code_is_no_text() {
    for code in [0x00u32, 0x0A, 0x0D, 0x1F, 0x7F] {
        assert_eq!(unmapped_code_text(code), "", "{code:#04x}");
    }
    assert_eq!(unmapped_code_text(0x09), "\t");
    assert_eq!(unmapped_code_text(0x41), "A");
    // The C1 codes are WinAnsiEncoding's (Annex D.2), whose unused codes are
    // bullets (note 3).
    assert_eq!(unmapped_code_text(0x93), "\u{201C}");
    assert_eq!(unmapped_code_text(0x81), "\u{2022}");
    assert_eq!(unmapped_code_text(0x20AC), "\u{20AC}");
}

/// `fallback_char_to_unicode` is the identity on every valid scalar value.
///
/// It carried 100 explicit arms — roughly 160 lines — every one of which
/// mapped a code to the character that code already *is*, computing what
/// the fall-through computes. Verified mechanically across all 100 before
/// deleting them: 100 arms, 100 identities, none differing.
///
/// This is the test that makes the deletion safe. It is not red on the
/// unfixed tree and should not be: a deletion's guarantee is that nothing
/// moves, so the assertion is the invariant the arms were redundant with,
/// and it holds equally before and after. Keeping it means a future arm
/// that is *not* an identity has to justify itself against a failing test.
///
/// **Two codes left the sample when the noncharacter fix landed** — 0xFFFF and 0x10FFFF,
/// both noncharacters, both previously asserted here to decode to
/// themselves. They are the defect this test used to pin, and they are now
/// pinned the other way by
/// `test_a_noncharacter_code_does_not_reach_output`. The scalar range's
/// upper end is covered by U+10FFFD instead, which is the highest scalar
/// that is not a noncharacter.
#[test]
fn test_fallback_is_the_identity_on_every_valid_scalar() {
    // Every code the arms covered, plus the boundaries of each range the
    // fall-through distinguishes.
    let sample = (0x20u32..=0x7E)
        .chain(0xA0..=0x2FF)
        .chain(0x2000..=0x20CF)
        .chain([0xD7FF, 0xE000, 0xF8FF, 0xFFFD, 0x10000, 0x10FFFD]);
    for code in sample {
        let Some(expected) = char::from_u32(code) else {
            continue;
        };
        assert_eq!(
            fallback_char_to_unicode(code),
            expected.to_string(),
            "U+{code:04X} must decode to itself"
        );
    }
}

/// A Unicode noncharacter must not reach output.
///
/// `char::from_u32` returns `Some` for all 66 of them — Rust's `char` is a
/// scalar value, which excludes surrogates and anything above U+10FFFF and
/// nothing else — so before the guard they decoded to themselves and were
/// emitted as ordinary text. XML 1.0's `Char` production excludes them from
/// character data, so **one of them makes the whole `.html` surface
/// unparseable by any conforming XML reader**: the damage is to the
/// document, not to the glyph.
///
/// The three shapes the range takes are all covered: the contiguous
/// Arabic-presentation run, the two at the top of the BMP, and the pair at
/// the top of each of the 16 supplementary planes.
#[test]
fn test_a_noncharacter_code_does_not_reach_output() {
    let cases = [
        (0xFDD0u32, "first of the contiguous run"),
        (0xFDEF, "last of the contiguous run"),
        (0xFFFE, "BMP, byte-order-mark reverse"),
        (0xFFFF, "BMP, the reported one"),
        (0x1FFFE, "plane 1"),
        (0x1FFFF, "plane 1"),
        (0x10FFFE, "plane 16, the last two scalars"),
        (0x10FFFF, "plane 16, the last two scalars"),
    ];
    for (code, label) in cases {
        assert!(
            char::from_u32(code).is_some(),
            "premise: U+{code:04X} IS a scalar value, which is why it got \
                 this far ({label})"
        );
        assert_eq!(
            fallback_char_to_unicode(code),
            "?",
            "U+{code:04X} is a Unicode noncharacter and must not be emitted \
                 as text ({label})"
        );
    }
}

/// The counter-case. U+FFFD REPLACEMENT CHARACTER sits next to the
/// noncharacters numerically and is the opposite of one: assigned,
/// interchangeable, and the character this crate emits to *say* a code was
/// unmappable. A predicate written as a range rather than as the two
/// Unicode rules would swallow it and erase that distinction.
#[test]
fn test_the_replacement_character_is_still_allowed() {
    for code in [0xFFFCu32, 0xFFFD] {
        assert_eq!(
            fallback_char_to_unicode(code),
            char::from_u32(code).unwrap().to_string(),
            "U+{code:04X} is an assigned character, not a noncharacter"
        );
    }
}

/// The surrogate range is not a scalar value, so there is no character to
/// return. §7.9.2.2 encodes text as UTF-16BE, where a lone surrogate is
/// malformed; the fall-through answers "?" rather than inventing one.
#[test]
fn test_lone_surrogate_has_no_character() {
    for code in [0xD800u32, 0xDBFF, 0xDC00, 0xDFFF] {
        assert_eq!(
            fallback_char_to_unicode(code),
            "?",
            "U+{code:04X} is a surrogate and not a scalar value"
        );
    }
}

/// Above the Unicode maximum there is likewise nothing to return.
#[test]
fn test_code_past_the_unicode_maximum_has_no_character() {
    assert_eq!(fallback_char_to_unicode(0x110000), "?");
    assert_eq!(fallback_char_to_unicode(u32::MAX), "?");
}

/// The property the 100 deleted identity arms were redundant with.
///
/// `fallback_char_to_unicode` carried 100 explicit arms — about 160 lines —
/// each mapping a code to the character that code already is. All were
/// verified identical to the fall-through and deleted in `5420d3b1`, and
/// the comment left at the deletion site says this test pins the property.
///
/// **It did not exist.** `grep -rn
/// the_fallback_is_the_identity_on_every_valid_scalar` returned one hit —
/// that comment. The deletion was correct; for a while its justification
/// pointed at nothing. Same shape as a note claiming a defect is guarded by
/// a test that does not cover it.
///
/// It lives here, beside the tests that already call this function
/// directly, rather than as an integration test. An integration fixture
/// cannot reach it for most of the range: `resolve_char` calls the fallback
/// only when `FontInfo::char_to_unicode` returns `None`, and a Type0 font
/// resolves the interesting codes through CID-as-Unicode first. A fixture
/// written that way passed with an arm deliberately broken — it never
/// reached the code at all.
///
/// The two exceptions are asserted, not assumed. A bare identity over the
/// scalar range would be **false**: noncharacters are scalar values that
/// Stopped emitting.
#[test]
fn test_the_fallback_is_the_identity_on_every_valid_scalar() {
    // Sample every plane's assigned space plus the populations the deleted
    // arms drew from: Latin, Latin-1, Greek, Cyrillic, Hebrew, punctuation,
    // currency, arrows, maths, symbols, CJK, fullwidth, and astral.
    let cases: [u32; 20] = [
        0x0041, 0x007A, 0x00C4, 0x00FF, 0x0141, 0x03A9, 0x0416, 0x05D0, 0x2013, 0x201C, 0x20AC,
        0x2192, 0x2211, 0x266B, 0x4E2D, 0xFF21, 0xE000, 0xF8FF, 0x1F600, 0x10FFFD,
    ];
    for code in cases {
        let expected = char::from_u32(code).expect("a valid scalar value");
        assert_eq!(
            fallback_char_to_unicode(code),
            expected.to_string(),
            "U+{code:04X} must decode to itself; 100 arms were deleted on \
                 that basis"
        );
    }
}

/// The first exception: a surrogate is not a scalar value, so the identity
/// does not apply and the fallback says so.
#[test]
fn test_the_fallback_rejects_a_non_scalar() {
    for code in [0xD800u32, 0xDFFF, 0x110000, u32::MAX] {
        assert_eq!(
            fallback_char_to_unicode(code),
            "?",
            "U+{code:04X} is not a Unicode scalar value"
        );
    }
}

/// The second exception, and the one a bare identity test would get wrong:
/// the 66 noncharacters *are* scalar values, and a fix stopped them
/// reaching a caller.
#[test]
fn test_the_fallback_does_not_emit_a_noncharacter() {
    for code in [0xFFFE_u32, 0xFFFF, 0xFDD0, 0xFDEF, 0x1FFFE, 0x10FFFF] {
        assert!(
            char::from_u32(code).is_some() || code == 0xD800,
            "premise: U+{code:04X} is a scalar value, so only the \
                 noncharacter rule can exclude it"
        );
        assert_eq!(
            fallback_char_to_unicode(code),
            "?",
            "U+{code:04X} is a Unicode noncharacter and must not be \
                 emitted"
        );
    }
}
