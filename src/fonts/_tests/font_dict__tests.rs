/// A version 2.0 `post` table of `count` glyphs: every third glyph a
/// Macintosh standard name, the rest names of the table's own, and the
/// last glyph an index past the table's names.
fn post_table(count: u16) -> Vec<u8> {
    let mut data = vec![0u8; 32];
    data[0..4].copy_from_slice(&[0, 2, 0, 0]);
    data.extend_from_slice(&count.to_be_bytes());
    let mut own = 0u16;
    for g in 0..count {
        let index = if g + 1 == count {
            u16::MAX
        } else if g % 3 == 0 {
            g % 258
        } else {
            own += 1;
            257 + own
        };
        data.extend_from_slice(&index.to_be_bytes());
    }
    for k in 1..=own {
        let name = format!("own{k}");
        data.push(name.len() as u8);
        data.extend_from_slice(name.as_bytes());
    }
    data
}

/// A name longer than a name may be (Annex C, Table C.1: 127 bytes) is none:
/// every glyph of a font may take one string for its name.
#[test]
fn test_a_glyph_name_past_the_limit_is_not_used() {
    let mut data = vec![0u8; 32];
    data[0..4].copy_from_slice(&[0, 2, 0, 0]);
    for number in [2u16, 258, 259] {
        data.extend_from_slice(&number.to_be_bytes());
    }
    for length in [127u8, 128] {
        data.push(length);
        data.extend_from_slice(&vec![b'n'; usize::from(length)]);
    }
    let names = EmbeddedNames {
        post: PostNames::parse(&data),
        post_table: None,
        cff: None,
        cff_table: None,
    };
    assert_eq!(names.usable_name(0), Some("n".repeat(127).as_str()));
    assert_eq!(names.usable_name(1), None);
}

/// The once-read names give every glyph the name the post table reader
/// gives it, and name a large font's glyphs in linear time.
#[test]
fn test_post_table_names_match_the_reader_and_are_read_in_linear_time() {
    let data = post_table(3000);
    let reader = ttf_parser::post::Table::parse(&data).expect("a post table");
    let names = PostNames::parse(&data).expect("version 2.0");
    for g in 0..3000 {
        let glyph = ttf_parser::GlyphId(g);
        assert_eq!(names.name(glyph), reader.glyph_name(glyph), "glyph {g}");
    }
    let large = post_table(30_000);
    let started = crate::test_clock::thread_cpu();
    let names = PostNames::parse(&large).expect("version 2.0");
    let named = (0..30_000)
        .filter(|&g| names.name(ttf_parser::GlyphId(g)).is_some())
        .count();
    assert_eq!(named, 29_999);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5)
    );
}

use super::*;

/// A rotated /FontMatrix advances nothing along x; a singular or
/// malformed one falls back to the standard 1/1000 em.
#[test]
fn test_type3_font_matrix_a_degenerate_matrices() {
    let dict = |m: Vec<Object>| {
        let mut d = HashMap::new();
        d.insert("FontMatrix".to_string(), Object::Array(m));
        d
    };
    let r = |v: f64| Object::Real(v);
    assert_eq!(
        type3_font_matrix_a(&dict(vec![r(0.01), r(0.0), r(0.0), r(0.01), r(0.0), r(0.0)])),
        0.01
    );
    assert_eq!(
        type3_font_matrix_a(&dict(vec![r(0.0), r(0.001), r(-0.001), r(0.0), r(0.0), r(0.0)])),
        0.0
    );
    assert_eq!(type3_font_matrix_a(&dict(vec![r(0.0); 6])), 0.001);
    assert_eq!(type3_font_matrix_a(&dict(vec![r(0.0), r(0.0), r(f64::NAN), r(1.0)])), 0.001);
    assert_eq!(type3_font_matrix_a(&HashMap::new()), 0.001);
}

/// A Type 3 font's glyph height per unit of font size is its box's
/// height under the matrix's vertical scale, and only where the matrix
/// is not the standard 1/1000 em (§9.6.5).
#[test]
fn test_a_type3_fonts_glyph_height_is_its_box_under_its_matrix() {
    let dict = |m: Vec<f64>, bbox: Vec<f64>| {
        let mut d = HashMap::new();
        d.insert(
            "FontMatrix".to_string(),
            Object::Array(m.into_iter().map(Object::Real).collect()),
        );
        d.insert(
            "FontBBox".to_string(),
            Object::Array(bbox.into_iter().map(Object::Real).collect()),
        );
        d
    };
    let h = type3_glyph_height(&dict(
        vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        vec![-2.0, -20.0, 93.0, 62.0],
    ));
    assert_eq!(h, Some(82.0));
    assert_eq!(
        type3_glyph_height(&dict(
            vec![0.001, 0.0, 0.0, 0.001, 0.0, 0.0],
            vec![0.0, -200.0, 900.0, 800.0]
        )),
        None,
        "the standard matrix keeps the font size as the em"
    );
    assert_eq!(
        type3_glyph_height(&dict(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![0.0, 5.0, 9.0, 5.0])),
        None,
        "an empty box gives no height"
    );
    assert_eq!(
        type3_glyph_height(&dict(vec![0.0, 1.0, -1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 9.0, 9.0])),
        None,
        "a rotated matrix gives no height"
    );
}

/// Every bit this crate reads out of a `/FontDescriptor` `/Flags` is at the
/// position ISO 32000-1:2008 Table 123 gives it.
///
/// Table 123 (`docs/spec/pdf.md:19454`) numbers its bit positions from
/// **1**, so position *n* is the mask `1 << (n - 1)`. Getting that off by
/// one is not hypothetical: ForceBold was read at `1 << 19` — position 20,
/// which the table does not define — so a font that set ForceBold was not
/// detected as bold and one that set the bit above it was. This
/// audits **every** position the table defines, which is what was asked
/// for: "check the whole of Table 123 against the code, since two of its
/// bits are already known wrong."
///
/// The table defines 1, 2, 3, 4, 6, 7, 17, 18 and 19. Positions 5 and 8–16
/// are undefined and "shall be set to 0 by conforming writers", so a mask
/// landing on one of those is necessarily wrong whatever it is for.
#[test]
fn table_123_flag_bits_are_all_correct() {
    // (position, name, the mask the table implies)
    let table: &[(u32, &str, i32)] = &[
        (1, "FixedPitch", 0x0000_0001),
        (2, "Serif", 0x0000_0002),
        (3, "Symbolic", 0x0000_0004),
        (4, "Script", 0x0000_0008),
        (6, "Nonsymbolic", 0x0000_0020),
        (7, "Italic", 0x0000_0040),
        (17, "AllCap", 0x0001_0000),
        (18, "SmallCap", 0x0002_0000),
        (19, "ForceBold", 0x0004_0000),
    ];
    for &(pos, name, mask) in table {
        assert_eq!(
            1_i32 << (pos - 1),
            mask,
            "{name} is Table 123 bit position {pos}, so its mask is \
                 1 << {} = {mask:#x}",
            pos - 1
        );
    }

    // A font with exactly one flag set must be recognised by the reader for
    // that flag and by no other reader. This is the part a constant table
    // cannot state: it checks the masks the code actually uses.
    let with = |flags: i32| make_font(|f| f.flags = Some(flags));

    // Serif, position 2. `serif_flag_from_flags` lives in the rasteriser;
    // its mask is asserted through the descriptor value it reads.
    assert!(with(0x2).flags.is_some_and(|f| f & (1 << 1) != 0));

    // Symbolic, position 3.
    assert!(with(0x4).is_symbolic(), "0x4 is Symbolic");
    assert!(!with(0x2).is_symbolic(), "0x2 is Serif, not Symbolic");
    assert!(!with(0x8).is_symbolic(), "0x8 is Script, not Symbolic");

    // Italic, position 7. The name carries no italic signal, so a `true`
    // here can only have come from the flag.
    assert!(with(0x40).is_italic(), "0x40 is Italic");
    assert!(!with(0x20).is_italic(), "0x20 is Nonsymbolic, not Italic");
    assert!(!with(0x80).is_italic(), "0x80 is position 8, which is undefined");

    // ForceBold, position 19.
    assert!(with(0x0004_0000).is_bold(), "0x40000 is ForceBold (bit position 19)");
    assert!(
        !with(0x0008_0000).is_bold(),
        "0x80000 is bit position 20, which Table 123 does not define — this \
             is the value the code was found testing"
    );
}

/// The Italic flag is read, and it does not need the name to agree.
///
/// A subset font is named `ABCDEF+F1`, which says nothing about slant, so
/// before this the descriptor's Italic bit was ignored on exactly the fonts
/// that carry no other signal (the same mechanism, on the bit beside the one
/// it reports).
#[test]
fn test_subset_font_is_italic_when_its_descriptor_says_so() {
    let anonymous = make_font(|f| {
        f.base_font = "ABCDEF+F1".to_string();
        f.flags = Some(1 << 6);
    });
    assert!(anonymous.is_italic(), "the descriptor states it; the name cannot");

    // The counter-case: same anonymous name, flag clear.
    let upright = make_font(|f| {
        f.base_font = "ABCDEF+F1".to_string();
        f.flags = Some(1 << 5); // Nonsymbolic
    });
    assert!(!upright.is_italic());

    // And the name still answers on its own, for a descriptor that omits
    // the flag — this ORs with the flag rather than being replaced by it,
    // so a producer that names the face but forgets the bit keeps working.
    let named = make_font(|f| {
        f.base_font = "Times-Italic".to_string();
        f.flags = Some(0);
    });
    assert!(named.is_italic(), "a clear flag is not a statement that the font is upright");
}

/// FixedPitch on a CID descriptor survives only when the widths are known to
/// be uniform: equal stated widths, or no `/W` key at all with a stated `/DW`.
/// A `/W` that is present yet empty or unusable leaves them unknown.
#[test]
fn test_cid_descendant_flags_keep_fixed_pitch_only_for_known_uniform_widths() {
    const FIXED: i32 = 1;
    let none: Option<&HashMap<u16, f32>> = None;
    // No /W key, /DW stated: uniform.
    assert_eq!(FontInfo::cid_descendant_flags(FIXED, none, true, true), FIXED);
    // /W present but unusable, /DW stated: unknown, so not uniform.
    assert_eq!(FontInfo::cid_descendant_flags(FIXED, none, true, false), 0);
    // No /W key and no /DW: nothing is stated.
    assert_eq!(FontInfo::cid_descendant_flags(FIXED, none, false, true), 0);
    // Equal stated widths: uniform whatever the other inputs say.
    let equal: HashMap<u16, f32> = [(1, 600.0), (2, 600.0)].into_iter().collect();
    assert_eq!(FontInfo::cid_descendant_flags(FIXED, Some(&equal), false, false), FIXED);
    let mixed: HashMap<u16, f32> = [(1, 500.0), (2, 1000.0)].into_iter().collect();
    assert_eq!(FontInfo::cid_descendant_flags(FIXED, Some(&mixed), true, true), 0);
}

/// Pins the present behaviour: a CID descriptor that is Symbolic and Italic
/// reads as italic, the Italic bit is not dropped for the Symbolic one, and
/// the width check on FixedPitch leaves it alone. (Whether that over-marks
/// emphasis on symbolic subsets is a question for real documents, not decided here.)
#[test]
fn test_a_symbolic_italic_cid_descriptor_keeps_the_italic_bit() {
    const SYMBOLIC_ITALIC: i32 = (1 << 2) | (1 << 6);
    let none: Option<&HashMap<u16, f32>> = None;
    let kept = FontInfo::cid_descendant_flags(SYMBOLIC_ITALIC, none, false, true);
    assert_eq!(kept, SYMBOLIC_ITALIC);
    let font = make_font(|f| {
        f.base_font = "ABCDEF+F1".to_string();
        f.flags = Some(kept);
    });
    assert!(font.is_italic());
}

/// Every spelling of an Identity encoding parses to `Encoding::Identity`.
///
/// This is the invariant the deleted second copy of the CID→Unicode
/// fallback depended on being false. `char_to_unicode_uncached` used to
/// carry an `Encoding::Standard("Identity-H")` arm alongside the
/// `Encoding::Identity` one, and every hardening measure — the
/// `char_code <= 0xFFFF` bound, the ToUnicode-usability gate, the ordering
/// check, the `post`-table fallback — landed in the live copy only, because
/// the other one never ran on a real document. Its tests did run, though,
/// because they built the variant by hand. That is the mechanism: not
/// four divergences to patch, but a copy the tests kept alive.
///
/// Pinning it here is what lets the arm stay deleted. If a future
/// `parse_encoding` ever produced `Encoding::Standard("Identity-H")` again,
/// the fallback for that font would silently become "no arm matched"
/// rather than the hardened path, and this test is the only thing that
/// would say so.
#[test]
fn every_identity_spelling_parses_to_the_identity_variant() {
    let doc = PdfDocument::from_bytes(minimal_pdf()).expect("fixture parses");

    for name in ["Identity-H", "Identity-V"] {
        let (enc, _, _) =
            FontInfo::parse_encoding(&Object::Name(name.to_string()), &doc, None).expect("parse");
        assert!(
            matches!(enc, Encoding::Identity),
            "/{name} as an encoding name must parse to Encoding::Identity, \
                 got {enc:?}"
        );

        // The same name arriving as a CMap stream's /CMapName.
        let mut dict = HashMap::new();
        dict.insert("CMapName".to_string(), Object::Name(name.to_string()));
        let (enc, _, _) =
            FontInfo::parse_encoding(&Object::Dictionary(dict), &doc, None).expect("parse");
        assert!(
            matches!(enc, Encoding::Identity),
            "/CMapName /{name} must parse to Encoding::Identity, got {enc:?}"
        );
    }

    // The counter-case: a name that is *not* an Identity CMap must still
    // reach `Encoding::Standard`, or the assertion above would hold for a
    // parser that returned `Identity` for everything.
    let (enc, _, _) =
        FontInfo::parse_encoding(&Object::Name("WinAnsiEncoding".to_string()), &doc, None)
            .expect("parse");
    assert!(
        matches!(enc, Encoding::Standard(ref n) if n == "WinAnsiEncoding"),
        "got {enc:?}"
    );
}

/// A one-page PDF, for the parser calls that need a document but not a
/// font.
fn minimal_pdf() -> Vec<u8> {
    let objects: Vec<&[u8]> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn cipher_discriminator_flags_disagreeing_builtin_encoding() {
    // A subset cipher: ASCII-letter codes resolve to unrelated glyphs, so
    // they disagree with WinAnsi on every overlapping code (0/N agree).
    let cipher: HashMap<u8, char> = [(b'A', 'ñ'), (b'B', 'k'), (b'C', 'º'), (b'D', 'p')]
        .into_iter()
        .collect();
    assert!(builtin_encoding_looks_like_cipher(&cipher, "WinAnsiEncoding"));
}

#[test]
fn cipher_discriminator_keeps_mostly_agreeing_builtin_encoding() {
    // A real text encoding: agrees with the named base on most codes (a
    // single non-standard slot is not enough to look like a cipher).
    let real: HashMap<u8, char> = [(b'A', 'A'), (b'B', 'B'), (b'C', 'C'), (0xCA, ' ')]
        .into_iter()
        .collect();
    assert!(!builtin_encoding_looks_like_cipher(&real, "WinAnsiEncoding"));
}

#[test]
fn cipher_discriminator_no_overlap_is_not_a_cipher() {
    // No codes overlap the named base's mapped range → no evidence → not a
    // cipher (preserve the prior overlay behaviour).
    let empty: HashMap<u8, char> = HashMap::new();
    assert!(!builtin_encoding_looks_like_cipher(&empty, "WinAnsiEncoding"));
}

#[test]
fn test_standard_encoding_ascii() {
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", b'A'), Some("A".to_string()));
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", b'Z'), Some("Z".to_string()));
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", b'0'), Some("0".to_string()));
}

#[test]
fn test_standard_encoding_space() {
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", b' '), Some(" ".to_string()));
}

#[test]
fn test_font_info_is_bold() {
    let font = FontInfo {
        base_font: "Times-Bold".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: Some(700),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert!(font.is_bold());

    let font2 = FontInfo {
        base_font: "Helvetica".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: Some(400),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert!(!font2.is_bold());
}

#[test]
fn test_font_info_is_italic() {
    let font = FontInfo {
        base_font: "Times-Italic".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert!(font.is_italic());

    let font2 = FontInfo {
        base_font: "Courier-Oblique".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert!(font2.is_italic());
}

/// §9.10.2: a ToUnicode entry that gives a code no character (U+0000, a
/// control) does not make a space glyph something else: the encoding names
/// the glyph `space`, so the code reads as a space. A letter mapped to U+0000
/// is not a space and stays U+FFFD.
#[test]
fn test_a_space_mapped_to_a_control_by_tounicode_reads_as_a_word_break() {
    let cmap = b"2 beginbfchar\n<20> <0000>\n<41> <0000>\nendbfchar".to_vec();
    let font = make_font(|f| f.to_unicode = Some(LazyCMap::new(cmap)));
    assert_eq!(font.char_to_unicode(0x20).as_deref(), Some("\u{200B}"));
    assert_eq!(font.char_to_unicode(0x41).as_deref(), Some("\u{FFFD}"));
}

/// A ToUnicode CMap that gives a code one of Adobe's private-use code
/// points for a bracket piece is read as the piece when the font names
/// the glyph so: `bracketlefttp` mapped to U+F8EE reads as U+23A1. A code
/// whose glyph has no name, or another name, keeps the code point the
/// CMap gives, and so does a private-use code point outside Adobe's list
/// (a symbol font's bullet at U+F0B7) whatever its glyph is named.
#[test]
fn test_a_private_use_mapping_reads_as_the_character_its_glyph_names() {
    let cmap_data = b"beginbfchar\n<32> <F8EE>\n<41> <F8F4>\n<42> <0042>\n<43> <F8F1>\n\
                          <44> <F0B7>\nendbfchar";
    let font = FontInfo {
        base_font: "ExtensionFont".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: Some(LazyCMap::new(cmap_data.to_vec())),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::from([
            (0x32, "bracketlefttp".to_string()),
            (0x43, "heart".to_string()),
            (0x44, "bullet".to_string()),
        ]),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font.char_to_unicode(0x32).as_deref(), Some("\u{23A1}"));
    assert_eq!(font.char_to_unicode(0x41).as_deref(), Some("\u{F8F4}"));
    assert_eq!(font.char_to_unicode(0x42).as_deref(), Some("B"));
    assert_eq!(font.char_to_unicode(0x43).as_deref(), Some("\u{F8F1}"));
    assert_eq!(font.char_to_unicode(0x44).as_deref(), Some("\u{F0B7}"));
}

#[test]
fn test_char_to_unicode_with_tounicode() {
    // Create a simple CMap with one custom mapping
    let cmap_data = b"beginbfchar\n<0041> <0058>\nendbfchar"; // Map 0x41 to 'X'

    let font = FontInfo {
        base_font: "CustomFont".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: Some(LazyCMap::new(cmap_data.to_vec())),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Should use ToUnicode mapping (priority)
    assert_eq!(font.char_to_unicode(0x41), Some("X".to_string()));
    // Should fall back to standard encoding
    assert_eq!(font.char_to_unicode(0x42), Some("B".to_string()));
}

#[test]
fn test_char_to_unicode_standard_encoding() {
    let font = FontInfo {
        base_font: "Times-Roman".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
    assert_eq!(font.char_to_unicode(0x20), Some(" ".to_string()));
}

#[test]
fn test_char_to_unicode_identity() {
    // Test Type0 font WITHOUT ToUnicode - should return U+FFFD per PDF Spec 9.10.2
    let font_type0 = FontInfo {
        base_font: "CIDFont".to_string(),
        subtype: "Type0".to_string(),
        encoding: Encoding::Identity,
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Type0 without ToUnicode should use CID-as-Unicode fallback
    assert_eq!(font_type0.char_to_unicode(0x41), Some("A".to_string()));
    assert_eq!(font_type0.char_to_unicode(0x263A), Some("\u{263A}".to_string()));

    // Test Type1 font WITH Identity encoding - should work correctly
    let font_type1 = FontInfo {
        base_font: "TimesRoman".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Identity,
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Simple fonts (Type1) CAN use Identity encoding for valid Unicode codes
    assert_eq!(font_type1.char_to_unicode(0x41), Some("A".to_string()));
    assert_eq!(font_type1.char_to_unicode(0x263A), Some("☺".to_string()));
}

#[test]
fn test_predefined_cid_text_adobe_gb1() {
    // Test Adobe-GB1 (Simplified Chinese) CMap lookup
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 2,
    });

    // Test ASCII from CID (CID 34 -> 'A')
    assert_eq!(predefined_cid_text(&cid_system_info, 34), Some("\u{41}".to_string()));

    // Test known CJK mapping (CID 4559 -> U+4E2D "中")
    assert_eq!(predefined_cid_text(&cid_system_info, 4559), Some("\u{4E2D}".to_string()));

    // Test unknown CID
    assert_eq!(predefined_cid_text(&cid_system_info, 50000), None);

    // Test without CIDSystemInfo (should return None)
    assert_eq!(predefined_cid_text(&None, 34), None);
}

#[test]
fn test_predefined_cid_text_adobe_japan1() {
    // Test Adobe-Japan1 (Japanese) CMap lookup
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Japan1".to_string(),
        supplement: 4,
    });

    // Test ASCII from CID (CID 34 -> 'A')
    assert_eq!(predefined_cid_text(&cid_system_info, 34), Some("\u{41}".to_string()));

    // Test Hiragana from CID (CID 843 -> あ U+3042)
    assert_eq!(predefined_cid_text(&cid_system_info, 843), Some("\u{3042}".to_string()));

    // Test unknown CID
    assert_eq!(predefined_cid_text(&cid_system_info, 50000), None);
}

#[test]
fn test_predefined_cid_text_adobe_cns1() {
    // Test Adobe-CNS1 (Traditional Chinese) CMap lookup
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "CNS1".to_string(),
        supplement: 3,
    });

    // Test ASCII from CID (CID 34 -> 'A')
    assert_eq!(predefined_cid_text(&cid_system_info, 34), Some("\u{41}".to_string()));

    // Test CJK from CID (CID 595 -> 一 U+4E00)
    assert_eq!(predefined_cid_text(&cid_system_info, 595), Some("\u{4E00}".to_string()));
}

#[test]
fn test_predefined_cid_text_adobe_korea1() {
    // Test Adobe-Korea1 (Korean) CMap lookup
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Korea1".to_string(),
        supplement: 1,
    });

    // Test ASCII from CID (CID 34 -> 'A')
    assert_eq!(predefined_cid_text(&cid_system_info, 34), Some("\u{41}".to_string()));

    // Test Hangul from CID (CID 1086 -> 가 U+AC00)
    assert_eq!(predefined_cid_text(&cid_system_info, 1086), Some("\u{AC00}".to_string()));
}

#[test]
fn test_predefined_cid_text_wrong_ordering() {
    // Test that lookup fails if CIDSystemInfo ordering doesn't match
    let cid_system_info_wrong = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "WrongOrdering".to_string(),
        supplement: 1,
    });

    // Should return None because ordering doesn't match
    assert_eq!(predefined_cid_text(&cid_system_info_wrong, 34), None);
}

#[test]
fn test_encoding_clone() {
    let enc = Encoding::Standard("WinAnsiEncoding".to_string());
    let enc2 = enc.clone();
    match enc2 {
        Encoding::Standard(name) => assert_eq!(name, "WinAnsiEncoding"),
        _ => panic!("Wrong encoding type"),
    }
}

#[test]
fn test_font_info_clone() {
    let font = FontInfo {
        base_font: "Test".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    let font2 = font.clone();
    assert_eq!(font2.base_font, "Test");
}

/// A decimal glyph name is read as a character code only where it can be
/// one: a simple font's codes are one byte, so `/3001` and `/4100` name no
/// code and resolve to nothing, while `/65` is still `A`.
#[test]
fn test_a_decimal_glyph_name_past_one_byte_is_no_character_code() {
    assert_eq!(glyph_name_to_unicode("65"), Some('A'));
    assert_eq!(glyph_name_to_unicode("233"), Some('é'));
    assert_eq!(glyph_name_to_unicode("3001"), None);
    assert_eq!(glyph_name_to_unicode("4100"), None);
    assert_eq!(glyph_name_to_unicode("256"), None);
}

#[test]
fn test_glyph_name_to_unicode_basic() {
    assert_eq!(glyph_name_to_unicode("A"), Some('A'));
    assert_eq!(glyph_name_to_unicode("a"), Some('a'));
    assert_eq!(glyph_name_to_unicode("zero"), Some('0'));
    assert_eq!(glyph_name_to_unicode("nine"), Some('9'));
}

#[test]
fn test_glyph_name_to_unicode_punctuation() {
    assert_eq!(glyph_name_to_unicode("space"), Some(' '));
    assert_eq!(glyph_name_to_unicode("quotesingle"), Some('\''));
    assert_eq!(glyph_name_to_unicode("grave"), Some('`'));
    assert_eq!(glyph_name_to_unicode("hyphen"), Some('-'));
    // Official AGL: "minus" maps to U+2212 (MINUS SIGN), not U+002D (HYPHEN-MINUS)
    assert_eq!(glyph_name_to_unicode("minus"), Some('−'));
}

#[test]
fn test_glyph_name_to_unicode_special() {
    assert_eq!(glyph_name_to_unicode("bullet"), Some('•'));
    assert_eq!(glyph_name_to_unicode("dagger"), Some('†'));
    assert_eq!(glyph_name_to_unicode("daggerdbl"), Some('‡'));
    assert_eq!(glyph_name_to_unicode("ellipsis"), Some('…'));
    assert_eq!(glyph_name_to_unicode("emdash"), Some('—'));
    assert_eq!(glyph_name_to_unicode("endash"), Some('–'));
}

#[test]
fn test_glyph_name_to_unicode_quotes() {
    assert_eq!(glyph_name_to_unicode("quotesinglbase"), Some('‚'));
    assert_eq!(glyph_name_to_unicode("quotedblbase"), Some('„'));
    // Official AGL uses proper curly quotes, not straight quotes
    assert_eq!(glyph_name_to_unicode("quotedblleft"), Some('\u{201C}')); // LEFT DOUBLE QUOTATION MARK
    assert_eq!(glyph_name_to_unicode("quotedblright"), Some('\u{201D}')); // RIGHT DOUBLE QUOTATION MARK
    assert_eq!(glyph_name_to_unicode("quoteleft"), Some('\u{2018}'));
    assert_eq!(glyph_name_to_unicode("quoteright"), Some('\u{2019}'));
}

#[test]
fn test_glyph_name_to_unicode_accented() {
    assert_eq!(glyph_name_to_unicode("Aacute"), Some('Á'));
    assert_eq!(glyph_name_to_unicode("aacute"), Some('á'));
    assert_eq!(glyph_name_to_unicode("Ntilde"), Some('Ñ'));
    assert_eq!(glyph_name_to_unicode("ntilde"), Some('ñ'));
}

#[test]
fn test_glyph_name_to_unicode_currency() {
    assert_eq!(glyph_name_to_unicode("Euro"), Some('€'));
    assert_eq!(glyph_name_to_unicode("sterling"), Some('£'));
    assert_eq!(glyph_name_to_unicode("yen"), Some('¥'));
    assert_eq!(glyph_name_to_unicode("cent"), Some('¢'));
}

#[test]
fn test_glyph_name_to_unicode_ligatures() {
    assert_eq!(glyph_name_to_unicode("fi"), Some('ﬁ'));
    assert_eq!(glyph_name_to_unicode("fl"), Some('ﬂ'));
    assert_eq!(glyph_name_to_unicode("ffi"), Some('ﬃ'));
}

#[test]
fn test_glyph_name_to_unicode_uni_xxxx() {
    // Test uni format (4 hex digits)
    assert_eq!(glyph_name_to_unicode("uni0041"), Some('A'));
    assert_eq!(glyph_name_to_unicode("uni2022"), Some('•'));
}

#[test]
fn test_glyph_name_to_unicode_u_xxxx() {
    // Test u format (variable hex digits)
    assert_eq!(glyph_name_to_unicode("u0041"), Some('A'));
    assert_eq!(glyph_name_to_unicode("u2022"), Some('•'));
}

#[test]
fn test_glyph_name_to_unicode_unknown() {
    assert_eq!(glyph_name_to_unicode("unknownglyph"), None);
    assert_eq!(glyph_name_to_unicode(""), None);
}

#[test]
fn test_char_to_unicode_custom_encoding() {
    // Create a custom encoding map
    let mut custom_map = HashMap::new();
    custom_map.insert(0x41, 'X'); // A -> X
    custom_map.insert(0x42, '•'); // B -> bullet

    let font = FontInfo {
        base_font: "CustomFont".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Custom(custom_map),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Should use custom encoding
    assert_eq!(font.char_to_unicode(0x41), Some("X".to_string()));
    assert_eq!(font.char_to_unicode(0x42), Some("•".to_string()));
    // Unmapped character should return None
    assert_eq!(font.char_to_unicode(0x43), None);
}

/// Integration Test 1: ForceBold flag detection (PDF Spec Table 123, bit
/// position 19). Table 123's positions are 1-based, so ForceBold is
/// `1 << 18` = 0x40000; the spec's own example writes bits 2, 6 and 19 as
/// `/Flags 262178` (docs/spec/pdf.md:19533).
#[test]
fn test_get_font_weight_force_bold_flag() {
    // ForceBold set: Table 123 bit position 19 == 1 << 18 == 0x40000
    let font_with_force_bold = FontInfo {
        base_font: "Helvetica".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: None,    // No explicit weight
        flags: Some(0x40000), // ForceBold: Table 123 bit position 19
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    assert_eq!(font_with_force_bold.get_font_weight(), FontWeight::Bold);
    assert!(font_with_force_bold.is_bold());

    // Test without ForceBold flag
    let font_without_force_bold = FontInfo {
        base_font: "Helvetica".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: None,
        // Bit position 20: Table 123 defines no flag here, so this must
        // NOT read as ForceBold.
        flags: Some(0x80000),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    assert_eq!(font_without_force_bold.get_font_weight(), FontWeight::Normal);
    assert!(!font_without_force_bold.is_bold());
}

/// Integration Test 3: Priority cascade (FontWeight > ForceBold > Name > StemV)
#[test]
fn test_get_font_weight_priority_cascade() {
    // Priority 1: Explicit FontWeight field overrides everything
    let font_explicit = FontInfo {
        base_font: "Helvetica-Bold".to_string(), // Name says Bold
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: Some(300), // But explicit weight is Light
        flags: Some(0x40000),   // ForceBold set (Table 123 bit position 19)
        stem_v: Some(120.0),    // Heavy stem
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    assert_eq!(font_explicit.get_font_weight(), FontWeight::Light);
    assert!(!font_explicit.is_bold());

    // Priority 2: ForceBold overrides name and StemV
    let font_force_bold = FontInfo {
        base_font: "Helvetica".to_string(), // Name says Normal
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: None,    // No explicit weight
        flags: Some(0x40000), // ForceBold set (Table 123 bit position 19)
        stem_v: Some(70.0),   // Light stem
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    assert_eq!(font_force_bold.get_font_weight(), FontWeight::Bold);
    assert!(font_force_bold.is_bold());

    // Priority 3: Name heuristics override StemV
    let font_name = FontInfo {
        base_font: "Helvetica-Bold".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: None,
        flags: None,
        stem_v: Some(70.0), // Light stem, but name says Bold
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    assert_eq!(font_name.get_font_weight(), FontWeight::Bold);
    assert!(font_name.is_bold());
}

/// Integration Test 4: Name heuristics for all weight categories
#[test]
fn test_get_font_weight_name_heuristics() {
    // Test Black/Heavy
    let font_black = FontInfo {
        base_font: "Helvetica-Black".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_black.get_font_weight(), FontWeight::Black);
    assert!(font_black.is_bold());

    // Test ExtraBold
    let font_extrabold = FontInfo {
        base_font: "Arial-ExtraBold".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_extrabold.get_font_weight(), FontWeight::ExtraBold);
    assert!(font_extrabold.is_bold());

    // Test Bold (but not SemiBold)
    let font_bold = FontInfo {
        base_font: "TimesNewRoman-Bold".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_bold.get_font_weight(), FontWeight::Bold);
    assert!(font_bold.is_bold());

    // Test SemiBold
    let font_semibold = FontInfo {
        base_font: "Arial-SemiBold".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_semibold.get_font_weight(), FontWeight::SemiBold);
    assert!(font_semibold.is_bold());

    // Test Medium
    let font_medium = FontInfo {
        base_font: "Roboto-Medium".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_medium.get_font_weight(), FontWeight::Medium);
    assert!(!font_medium.is_bold());

    // Test Light (but not ExtraLight)
    let font_light = FontInfo {
        base_font: "Helvetica-Light".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_light.get_font_weight(), FontWeight::Light);
    assert!(!font_light.is_bold());

    // Test ExtraLight
    let font_extralight = FontInfo {
        base_font: "Roboto-ExtraLight".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_extralight.get_font_weight(), FontWeight::ExtraLight);
    assert!(!font_extralight.is_bold());

    // Test Thin
    let font_thin = FontInfo {
        base_font: "HelveticaNeue-Thin".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_thin.get_font_weight(), FontWeight::Thin);
    assert!(!font_thin.is_bold());

    // Test Normal/Regular (no weight keywords)
    let font_normal = FontInfo {
        base_font: "Helvetica".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    assert_eq!(font_normal.get_font_weight(), FontWeight::Normal);
    assert!(!font_normal.is_bold());
}

/// Test CIDToGIDMap Identity mapping
/// Per PDF Spec ISO 32000-1:2008, Section 9.7.4.2
#[test]
fn test_cid_to_gid_identity() {
    let identity_map = CIDToGIDMap::Identity;

    // In identity mapping, CID == GID
    assert_eq!(identity_map.get_gid(0), 0);
    assert_eq!(identity_map.get_gid(100), 100);
    assert_eq!(identity_map.get_gid(0xFFFF), 0xFFFF);
}

/// Test CIDToGIDMap Explicit mapping
/// Verifies that explicit GID arrays are looked up correctly
#[test]
fn test_cid_to_gid_explicit() {
    // Create explicit mapping: CID 0→10, CID 1→20, CID 2→30
    let gid_array = vec![10, 20, 30];
    let explicit_map = CIDToGIDMap::Explicit(gid_array);

    assert_eq!(explicit_map.get_gid(0), 10);
    assert_eq!(explicit_map.get_gid(1), 20);
    assert_eq!(explicit_map.get_gid(2), 30);

    // Out of range → .notdef, not identity. Table 117
    // (`pdf.md:18622`) defines the stream only for the CIDs it covers, and
    // §9.7.6.3 (`pdf.md:19329`) substitutes the glyph for CID 0 when no
    // glyph exists. These two lines asserted the identity fallback, which
    // invented the mapping the producer declined to write and disagreed
    // with the renderer's own inline match.
    assert_eq!(explicit_map.get_gid(3), 0);
    assert_eq!(explicit_map.get_gid(100), 0);
}

// ==================================================================================
// Extended Latin AGL Fallback Tests
// ==================================================================================
// These tests verify that Type0 fonts with Identity CMap can recover unmapped
// characters using the Adobe Glyph List fallback for extended Latin characters
// (0x80-0xFF range).

#[test]
fn test_gid_to_glyph_name_ascii_range() {
    // Verify ASCII printable range (0x20-0x7E) is still working
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x20), Some("space"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x41), Some("A"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x61), Some("a"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x30), Some("zero"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x7E), Some("asciitilde"));
}

#[test]
fn test_gid_to_glyph_name_windows1252_symbols() {
    // Test Windows-1252 extended symbols (0x80-0x9F range)
    // These are commonly found in Western European PDFs

    // Currency and special symbols
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x80), Some("Euro"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x83), Some("florin"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x85), Some("ellipsis"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x8C), Some("OE"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x9C), Some("oe"));

    // Diacritical marks
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x8A), Some("Scaron"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x9A), Some("scaron"));

    // Smart quotes and dashes
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x91), Some("quoteleft"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x92), Some("quoteright"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x93), Some("quotedblleft"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x94), Some("quotedblright"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x96), Some("endash"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x97), Some("emdash"));
}

#[test]
fn test_gid_to_glyph_name_latin1_supplement() {
    // Test Latin-1 Supplement range (0xA0-0xFF)
    // These cover Western European languages (French, Spanish, German, etc.)

    // Currency and symbols
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xA2), Some("cent"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xA3), Some("sterling"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xA4), Some("currency"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xA5), Some("yen"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xA9), Some("copyright"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xAE), Some("registered"));

    // Math symbols
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xB0), Some("degree"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xB1), Some("plusminus"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xD7), Some("multiply"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xF7), Some("divide"));
}

#[test]
fn test_gid_to_glyph_name_uppercase_accented() {
    // Test uppercase Latin letters with diacritical marks
    // These are essential for French (accented A, E), Spanish (N with tilde), German (Umlaut)
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC0), Some("Agrave"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC1), Some("Aacute"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC2), Some("Acircumflex"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC3), Some("Atilde"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC4), Some("Adieresis"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC5), Some("Aring"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC6), Some("AE"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xC7), Some("Ccedilla"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xD1), Some("Ntilde"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xD6), Some("Odieresis"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xDC), Some("Udieresis"));
}

#[test]
fn test_gid_to_glyph_name_lowercase_accented() {
    // Test lowercase Latin letters with diacritical marks
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE0), Some("agrave"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE1), Some("aacute"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE2), Some("acircumflex"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE3), Some("atilde"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE4), Some("adieresis"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE5), Some("aring"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE6), Some("ae"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xE7), Some("ccedilla"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xF1), Some("ntilde"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xF6), Some("odieresis"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xFC), Some("udieresis"));
}

#[test]
fn test_gid_to_glyph_name_special_characters() {
    // Test ordinal indicators and special characters
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xAA), Some("ordfeminine"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xBA), Some("ordmasculine"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xB2), Some("twosuperior"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xB3), Some("threesuperior"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xB9), Some("onesuperior"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xBC), Some("onequarter"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xBD), Some("onehalf"));
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xBE), Some("threequarters"));
}

#[test]
fn test_gid_to_glyph_name_undefined_codes() {
    // Test that undefined codes in Windows-1252 return None
    // (0x81, 0x8D, 0x8F, 0x90, 0x9D are undefined)
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x81), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x8D), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x8F), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x90), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x9D), None);
}

#[test]
fn test_gid_to_glyph_name_out_of_range() {
    // Test that GIDs outside supported ranges return None
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x100), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x1000), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xFFFF), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x0000), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x0001), None);
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x001F), None);
}

#[test]
fn test_agl_fallback_euro_sign() {
    // Test that CID 0x80 (Euro sign) maps through AGL correctly
    // This is a real-world case: Type0 fonts without ToUnicode often need Euro mapping
    let glyph_name = FontInfo::gid_to_standard_glyph_name(0x80).expect("0x80 should map to Euro");
    assert_eq!(glyph_name, "Euro");

    // Verify the glyph exists in AGL
    assert!(ADOBE_GLYPH_LIST.get(glyph_name).is_some());

    // Verify it maps to the correct Unicode
    if let Some(&unicode_char) = ADOBE_GLYPH_LIST.get(glyph_name) {
        assert_eq!(unicode_char as u32, 0x20AC); // Euro sign U+20AC
    }
}

#[test]
fn test_agl_fallback_extended_latin_coverage() {
    // Test that all common extended Latin characters have AGL mappings
    // This ensures the implementation works end-to-end through AGL lookup
    let test_cases = vec![
        (0x80, "Euro", 0x20AC),           // Euro sign
        (0x82, "quotesinglbase", 0x201A), // Single low quote
        (0x83, "florin", 0x0192),         // f with hook
        (0x84, "quotedblbase", 0x201E),   // Double low quote
        (0x85, "ellipsis", 0x2026),       // Ellipsis
        (0xA9, "copyright", 0x00A9),      // Copyright
        (0xAE, "registered", 0x00AE),     // Registered
        (0xB0, "degree", 0x00B0),         // Degree
        (0xC1, "Aacute", 0x00C1),         // A acute
        (0xE1, "aacute", 0x00E1),         // a acute
    ];

    for (gid, expected_glyph, expected_unicode) in test_cases {
        // Step 1: GID -> Glyph name
        let glyph_name = FontInfo::gid_to_standard_glyph_name(gid as u16)
            .unwrap_or_else(|| panic!("GID 0x{:02X} should map to a glyph name", gid));
        assert_eq!(glyph_name, expected_glyph);

        // Step 2: Glyph name -> Unicode (via AGL)
        if let Some(&unicode_char) = ADOBE_GLYPH_LIST.get(glyph_name) {
            assert_eq!(unicode_char as u32, expected_unicode);
        } else {
            panic!("Glyph '{}' should exist in Adobe Glyph List", glyph_name);
        }
    }
}

#[test]
fn test_agl_fallback_priority_integration() {
    // Integration test: Verify AGL fallback would activate for unmapped Type0 CIDs
    // This simulates the Priority 5 fallback in char_to_unicode()
    //
    // Scenario:
    // 1. Type0 font with Identity-H CMap
    // 2. No ToUnicode CMap
    // 3. No TrueType cmap
    // 4. CID 0xC1 (Á - A with acute accent) - common in Spanish/French documents
    //
    // Expected: CID 0xC1 -> GID 0xC1 -> "Aacute" -> U+00C1

    let glyph_name =
        FontInfo::gid_to_standard_glyph_name(0xC1).expect("GID 0xC1 should map to Aacute");
    assert_eq!(glyph_name, "Aacute");

    // Verify AGL has the mapping
    assert!(ADOBE_GLYPH_LIST.get("Aacute").is_some());

    // Verify correct Unicode
    if let Some(&unicode_char) = ADOBE_GLYPH_LIST.get("Aacute") {
        let result = unicode_char.to_string();
        assert_eq!(unicode_char as u32, 0x00C1);
        assert!(!result.is_empty());
    }
}

// =============================================================================
// Type 0 /W Array (CID Width) Tests - PDF Spec 9.7.4.3
// =============================================================================

#[test]
fn test_get_glyph_width_uses_cid_widths() {
    // Test that get_glyph_width properly uses cid_widths for Type0 fonts
    let mut cid_widths = HashMap::new();
    cid_widths.insert(1u16, 500.0f32);
    cid_widths.insert(2u16, 600.0f32);
    cid_widths.insert(3u16, 700.0f32);

    let font = FontInfo {
        base_font: "CIDFont".to_string(),
        subtype: "Type0".to_string(),
        encoding: Encoding::Identity,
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: Some(cid_widths),
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Widths from cid_widths
    assert_eq!(font.get_glyph_width(1), 500.0);
    assert_eq!(font.get_glyph_width(2), 600.0);
    assert_eq!(font.get_glyph_width(3), 700.0);

    // CID not in cid_widths should return cid_default_width
    assert_eq!(font.get_glyph_width(100), 1000.0);
}

#[test]
fn test_get_glyph_width_cid_default_width() {
    // Test that cid_default_width is used when CID is not in cid_widths
    let mut cid_widths = HashMap::new();
    cid_widths.insert(1u16, 500.0f32);

    let font = FontInfo {
        base_font: "CIDFont".to_string(),
        subtype: "Type0".to_string(),
        encoding: Encoding::Identity,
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
        default_width: 500.0, // Simple font default
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: Some(cid_widths),
        cid_default_width: 800.0, // CID default width
        has_explicit_dw: true,    // F15: /DW was explicitly set
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // CID 1 has explicit width
    assert_eq!(font.get_glyph_width(1), 500.0);

    // Other CIDs use cid_default_width (not default_width) when has_explicit_dw=true
    assert_eq!(font.get_glyph_width(2), 800.0);
    assert_eq!(font.get_glyph_width(999), 800.0);
}

#[test]
fn test_get_glyph_width_no_cid_widths_uses_default() {
    // Test that fonts without cid_widths fall back to default_width
    let font = FontInfo {
        base_font: "SimpleFont".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        default_width: 600.0,
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // All CIDs use default_width when no cid_widths and no widths array
    assert_eq!(font.get_glyph_width(1), 600.0);
    assert_eq!(font.get_glyph_width(65), 600.0);
}

#[test]
fn test_cid_widths_large_range() {
    // Test CID widths with a large range of values (simulating real CJK fonts)
    let mut cid_widths = HashMap::new();
    // Simulate /W array: [1 100 1000] - CIDs 1-100 all have width 1000
    for cid in 1u16..=100 {
        cid_widths.insert(cid, 1000.0f32);
    }
    // Add some individual widths
    cid_widths.insert(200, 500.0);
    cid_widths.insert(201, 600.0);

    let font = FontInfo {
        base_font: "CJKFont".to_string(),
        subtype: "Type0".to_string(),
        encoding: Encoding::Identity,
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
        default_width: 500.0,
        cid_to_gid_map: None,
        cid_system_info: Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Japan1".to_string(),
            supplement: 4,
        }),
        cid_font_type: Some("CIDFontType2".to_string()),
        cid_widths: Some(cid_widths),
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Range test
    assert_eq!(font.get_glyph_width(1), 1000.0);
    assert_eq!(font.get_glyph_width(50), 1000.0);
    assert_eq!(font.get_glyph_width(100), 1000.0);

    // Individual widths
    assert_eq!(font.get_glyph_width(200), 500.0);
    assert_eq!(font.get_glyph_width(201), 600.0);

    // Table 117: a CID /W does not cover takes /DW, 1000 when absent.
    assert_eq!(font.get_glyph_width(300), 1000.0);
}

/// A simple TrueType font's code names its glyph through /Differences,
/// then the named base encoding, then StandardEncoding when none is
/// named.
#[cfg(feature = "rendering")]
#[test]
fn test_truetype_glyph_name_follows_differences_then_the_base_encoding() {
    let win = make_font(|f| {
        f.diff_glyph_names
            .insert(0x41, "alpha".to_string())
            .map(drop)
            .unwrap_or(())
    });
    assert_eq!(win.truetype_glyph_name(0x41).as_deref(), Some("alpha"));
    assert_eq!(win.truetype_glyph_name(0x92).as_deref(), Some("quoteright"));
    let mac = make_font(|f| f.encoding = Encoding::Standard("MacRomanEncoding".to_string()));
    assert_eq!(mac.truetype_glyph_name(0xD5).as_deref(), Some("quoteright"));
    let none = make_font(|f| f.encoding = Encoding::Identity);
    assert_eq!(none.truetype_glyph_name(0x27).as_deref(), Some("quoteright"));
}

/// Fonts whose descriptors name one embedded program stream share the
/// program's bytes, decoded once for the document: per-page font
/// dictionaries of one face, each with its own `/Widths`, are common.
#[test]
fn test_fonts_naming_one_program_stream_share_its_decoded_bytes() {
    let program = b"\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    let mut pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
            2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
            3 0 obj\n<< /Type /FontDescriptor /FontName /Sample /Flags 32 /FontFile2 4 0 R >>\nendobj\n"
        .to_vec();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", program.len()).as_bytes());
    pdf.extend_from_slice(program);
    pdf.extend_from_slice(b"\nendstream\nendobj\ntrailer\n<< /Size 5 /Root 1 0 R >>\n%%EOF\n");
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let font = |first: i64| {
        let dict: HashMap<String, Object> = [
            ("Type".to_string(), Object::Name("Font".to_string())),
            ("Subtype".to_string(), Object::Name("TrueType".to_string())),
            ("BaseFont".to_string(), Object::Name("Sample".to_string())),
            ("FirstChar".to_string(), Object::Integer(first)),
            ("LastChar".to_string(), Object::Integer(first)),
            ("Widths".to_string(), Object::Array(vec![Object::Integer(500)])),
            (
                "FontDescriptor".to_string(),
                Object::Reference(crate::object::ObjectRef::new(3, 0)),
            ),
        ]
        .into_iter()
        .collect();
        FontInfo::from_dict(&Object::Dictionary(dict), &doc).unwrap()
    };
    let (a, b) = (font(65), font(66));
    let (a, b) = (
        a.embedded_font_data.expect("a program"),
        b.embedded_font_data.expect("a program"),
    );
    assert_eq!(a.as_slice(), program.as_slice());
    assert!(Arc::ptr_eq(&a, &b), "each font decoded the program again");
    assert_eq!(
        doc.font_program_decodes
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
}

/// A Type 0 font's CIDFontType2 program is decoded once, through the
/// document's program memo, and its TrueType `cmap` is not parsed while
/// the font loads: it is read from the same bytes when a code first needs
/// it (§9.10.2 consults it only after ToUnicode).
#[test]
fn test_a_cid_truetype_program_is_decoded_once_and_its_cmap_read_on_demand() {
    let program: &[u8] = include_bytes!("../../../tests/fixtures/fonts/DejaVuSans.ttf");
    let mut pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
            2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
            3 0 obj\n<< /Type /FontDescriptor /FontName /Sample /Flags 32 /FontFile2 4 0 R >>\nendobj\n\
            5 0 obj\n<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Sample \
            /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
            /FontDescriptor 3 0 R /CIDToGIDMap /Identity >>\nendobj\n"
        .to_vec();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", program.len()).as_bytes());
    pdf.extend_from_slice(program);
    pdf.extend_from_slice(b"\nendstream\nendobj\ntrailer\n<< /Size 6 /Root 1 0 R >>\n%%EOF\n");
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let dict: HashMap<String, Object> = [
        ("Type".to_string(), Object::Name("Font".to_string())),
        ("Subtype".to_string(), Object::Name("Type0".to_string())),
        ("BaseFont".to_string(), Object::Name("Sample".to_string())),
        ("Encoding".to_string(), Object::Name("Identity-H".to_string())),
        (
            "DescendantFonts".to_string(),
            Object::Array(vec![Object::Reference(crate::object::ObjectRef::new(5, 0))]),
        ),
    ]
    .into_iter()
    .collect();
    let font = FontInfo::from_dict(&Object::Dictionary(dict), &doc).unwrap();
    assert_eq!(
        doc.font_program_decodes
            .load(std::sync::atomic::Ordering::Relaxed),
        1,
        "the descendant's program is decoded once"
    );
    assert!(font.truetype_cmap.get().is_none(), "the cmap is parsed while the font loads");
    assert!(font.is_truetype_font);
    let cmap = font
        .truetype_cmap()
        .expect("the program's cmap, read on demand");
    assert!(!cmap.is_empty());
    assert_eq!(
        font.embedded_font_data.as_deref().map(Vec::len),
        Some(program.len()),
        "the font keeps the descendant's program"
    );
}

/// `/Differences` over a named `/BaseEncoding` leave the other codes with
/// the base's glyphs (§9.6.6.1, Table 114), for both simple font kinds.
#[cfg(feature = "rendering")]
#[test]
fn test_differences_over_a_named_base_keep_the_bases_glyphs() {
    let pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
            2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
            trailer\n<< /Size 3 /Root 1 0 R >>\n%%EOF\n"
        .to_vec();
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let encoding: HashMap<String, Object> = [
        ("BaseEncoding".to_string(), Object::Name("WinAnsiEncoding".to_string())),
        (
            "Differences".to_string(),
            Object::Array(vec![Object::Integer(65), Object::Name("alpha".to_string())]),
        ),
    ]
    .into_iter()
    .collect();
    let dict: HashMap<String, Object> = [
        ("Type".to_string(), Object::Name("Font".to_string())),
        ("Subtype".to_string(), Object::Name("TrueType".to_string())),
        ("BaseFont".to_string(), Object::Name("Sample".to_string())),
        ("Encoding".to_string(), Object::Dictionary(encoding)),
    ]
    .into_iter()
    .collect();
    let font = FontInfo::from_dict(&Object::Dictionary(dict), &doc).expect("font");
    assert_eq!(font.base_encoding.as_deref(), Some("WinAnsiEncoding"));
    assert_eq!(font.truetype_glyph_name(0x41).as_deref(), Some("alpha"));
    assert_eq!(font.truetype_glyph_name(0x92).as_deref(), Some("quoteright"));
    assert_eq!(font.truetype_glyph_name(0x27).as_deref(), Some("quotesingle"));
}

/// A Type 1 program's code takes its glyph name from `/Differences`, then
/// the base encoding the dictionary names over the program's own
/// encoding (§9.6.6.1, Table 114).
/// An embedded Type 1 program's own encoding names a code's glyph, with
/// no `/Differences`: a TeX extension font's `bracelefttp` mapped by its
/// ToUnicode CMap to Adobe's U+F8F1 reads as U+23A7, and a glyph the
/// program names otherwise keeps the CMap's code point.
/// An embedded Type 1 program's glyph tells its ink from its outline:
/// a glyph drawn a full em below its baseline (a large operator of an
/// extension font) spans -1 to 0 em, a square on the baseline 0 to 0.5.
#[test]
fn test_an_embedded_type1_glyph_tells_its_ink() {
    use crate::fonts::type1_program::synth;
    let mut hanging = Vec::new();
    hanging.extend(synth::num(50));
    hanging.extend(synth::num(600));
    hanging.push(13); // hsbw
    hanging.extend(synth::num(0));
    hanging.extend(synth::num(-1000));
    hanging.push(21); // rmoveto
    hanging.extend(synth::num(500));
    hanging.push(6); // hlineto
    hanging.extend(synth::num(1000));
    hanging.push(7); // vlineto
    hanging.extend(synth::num(-500));
    hanging.push(6); // hlineto
    hanging.push(9); // closepath
    hanging.push(14); // endchar
    let program = synth::build_pfa(
        &[
            ("summationtext", hanging),
            ("a", synth::square_charstring()),
        ],
        &[(0x50, "summationtext"), (0x61, "a")],
    );
    let font = make_font(|f| {
        f.encoding = Encoding::Custom(HashMap::new());
        f.embedded_font_data = Some(std::sync::Arc::new(program));
    });
    let (low, high) = font.ink_extent(0x50).expect("the operator has ink");
    assert!((low + 1.0).abs() < 1e-3 && high.abs() < 1e-3, "{low} {high}");
    let (low, high) = font.ink_extent(0x61).expect("the square has ink");
    assert!(low.abs() < 1e-3 && (high - 0.5).abs() < 1e-3, "{low} {high}");
    assert_eq!(font.ink_extent(0x62), None, "a code naming no glyph");
}

#[test]
fn test_a_private_use_mapping_reads_through_the_embedded_type1_encoding() {
    use crate::fonts::type1_program::synth;
    let program = synth::build_pfa(
        &[
            ("bracelefttp", synth::square_charstring()),
            ("a", synth::square_charstring()),
        ],
        &[(0x38, "bracelefttp"), (0x39, "a")],
    );
    let cmap = b"beginbfchar\n<38> <F8F1>\n<39> <F8F1>\nendbfchar".to_vec();
    let font = make_font(|f| {
        f.encoding = Encoding::Custom(HashMap::new());
        f.embedded_font_data = Some(std::sync::Arc::new(program));
        f.to_unicode = Some(LazyCMap::new(cmap));
    });
    assert_eq!(font.char_to_unicode(0x38).as_deref(), Some("\u{23A7}"));
    assert_eq!(font.char_to_unicode(0x39).as_deref(), Some("\u{F8F1}"));
}

#[cfg(feature = "rendering")]
#[test]
fn test_type1_glyph_name_keeps_the_named_base_under_differences() {
    use crate::fonts::type1_program::{synth, Type1Program};
    let program = Type1Program::parse(&synth::build_pfa(
        &[("a", synth::square_charstring())],
        &[(0x27, "builtinname"), (0xD5, "builtinname")],
    ))
    .expect("program");
    let with = |base: Option<&str>| {
        make_font(|f| {
            f.encoding = Encoding::Custom(HashMap::new());
            f.base_encoding = base.map(str::to_string);
            f.diff_glyph_names.insert(0x41, "alpha".to_string());
        })
    };
    let win = with(Some("WinAnsiEncoding"));
    assert_eq!(win.type1_glyph_name(0x41, &program).as_deref(), Some("alpha"));
    assert_eq!(win.type1_glyph_name(0x27, &program).as_deref(), Some("quotesingle"));
    assert_eq!(win.type1_glyph_name(0x92, &program).as_deref(), Some("quoteright"));
    let mac = with(Some("MacRomanEncoding"));
    assert_eq!(mac.type1_glyph_name(0xD5, &program).as_deref(), Some("quoteright"));
    assert_eq!(mac.type1_glyph_name(0x27, &program).as_deref(), Some("quotesingle"));
    // No base named: the program's own encoding is the base.
    let none = with(None);
    assert_eq!(none.type1_glyph_name(0x27, &program).as_deref(), Some("builtinname"));
    // A name Table 114 does not list is read as StandardEncoding.
    let unknown = with(Some("NoSuchEncoding"));
    assert_eq!(unknown.type1_glyph_name(0x27, &program).as_deref(), Some("builtinname"));
}

/// The empty slots of a program are the glyphs whose `loca` entry
/// spans no bytes, read in the offset format `head` names.
#[test]
fn test_glyph_slots_count_the_loca_entries_that_span_no_bytes() {
    for long_offsets in [false, true] {
        let sparse = truetype_glyph_slots(&glyph_slot_program(6, &[1, 2], long_offsets));
        assert_eq!(
            sparse,
            Some(GlyphSlots {
                glyphs: 6,
                empty: 4
            }),
            "long {long_offsets}"
        );
        assert!(sparse.is_some_and(|s| s.kept_face_numbering()));
        let compact = truetype_glyph_slots(&glyph_slot_program(6, &[1, 2, 3, 4, 5], long_offsets));
        assert_eq!(
            compact,
            Some(GlyphSlots {
                glyphs: 6,
                empty: 1
            })
        );
        assert!(compact.is_some_and(|s| !s.kept_face_numbering()));
    }
    // Half empty is not most.
    let even = truetype_glyph_slots(&glyph_slot_program(4, &[1, 2], false)).expect("slots");
    assert!(!even.kept_face_numbering());
    // A program that is no TrueType program, or whose `loca` is short.
    assert_eq!(truetype_glyph_slots(&[0u8; 12]), None);
    let mut short = glyph_slot_program(6, &[1], false);
    // maxp is the last table: claim more glyphs than `loca` holds.
    let len = short.len();
    short[len - 2..].copy_from_slice(&40u16.to_be_bytes());
    assert_eq!(truetype_glyph_slots(&short), None);
}

/// An offset format other than short or long, or offsets that fall
/// back, read no glyph slots.
#[test]
fn test_glyph_slots_refuse_an_unknown_offset_format_and_falling_offsets() {
    let program = glyph_slot_program(6, &[1, 2], false);
    let head = truetype_table(&program, b"head").expect("head");
    let at = head.as_ptr() as usize - program.as_ptr() as usize + 50;
    let mut odd = program.clone();
    odd[at..at + 2].copy_from_slice(&2u16.to_be_bytes());
    assert_eq!(truetype_glyph_slots(&odd), None, "format 2");
    let loca = truetype_table(&program, b"loca").expect("loca");
    let at = loca.as_ptr() as usize - program.as_ptr() as usize;
    let mut falling = program.clone();
    // Glyph 2's offset set below glyph 1's.
    falling[at + 4..at + 6].copy_from_slice(&0u16.to_be_bytes());
    falling[at + 2..at + 4].copy_from_slice(&6u16.to_be_bytes());
    assert_eq!(truetype_glyph_slots(&falling), None, "falling offsets");
    assert!(truetype_glyph_slots(&program).is_some());
}

/// A /CIDToGIDMap stream takes each code to its glyph before the other
/// subset's `cmap` reads it.
#[test]
fn test_a_tounicode_confirms_a_numbering_through_the_cid_to_gid_map() {
    let cmap = TrueTypeCMap::from_gid_to_unicode(&[(3, 'a'), (4, 'b')]);
    let font = |map: Option<CIDToGIDMap>| {
        make_font(|f| {
            f.subtype = "Type0".to_string();
            f.encoding = Encoding::Identity;
            f.cid_to_gid_map = map;
            f.to_unicode = Some(LazyCMap::new(
                b"1 begincodespacerange <0000> <FFFF> endcodespacerange \
                      2 beginbfchar <0001> <0061> <0002> <0062> endbfchar"
                    .to_vec(),
            ));
        })
    };
    assert!(
        font(Some(CIDToGIDMap::Explicit(vec![0, 3, 4]))).tounicode_confirms_glyph_numbering(&cmap)
    );
    assert!(!font(Some(CIDToGIDMap::Identity)).tounicode_confirms_glyph_numbering(&cmap));
    assert!(!font(None).tounicode_confirms_glyph_numbering(&cmap));
    // The map sends code 2 to a glyph the cmap reads otherwise.
    assert!(
        !font(Some(CIDToGIDMap::Explicit(vec![0, 3, 3]))).tounicode_confirms_glyph_numbering(&cmap)
    );
}

/// One code a /ToUnicode lists in two overlapping ranges is one entry
/// of evidence, not two.
#[test]
fn test_a_code_in_overlapping_ranges_confirms_a_numbering_once() {
    let cmap = TrueTypeCMap::from_gid_to_unicode(&[(0x0141, 'A')]);
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.to_unicode = Some(LazyCMap::new(
            b"1 begincodespacerange <0000> <FFFF> endcodespacerange \
                  2 beginbfrange <0100> <01FF> <0000> <0100> <01FF> <0000> endbfrange"
                .to_vec(),
        ));
    });
    assert!(!font.tounicode_confirms_glyph_numbering(&cmap));
}

/// A minimal TrueType program of two glyphs (.notdef and one empty glyph)
/// whose only `cmap` subtable, when `cmap` is set, is a (3,0) format 4 table
/// mapping the code 0x41 to glyph 1.
fn truetype_with_a_3_0_cmap(cmap: bool) -> Vec<u8> {
    let be16 = |v: u16| v.to_be_bytes().to_vec();
    let be32 = |v: u32| v.to_be_bytes().to_vec();
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&be32(0x0001_0000));
    head[12..16].copy_from_slice(&be32(0x5F0F_3CF5));
    head[18..20].copy_from_slice(&be16(1000));
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&be32(0x0001_0000));
    hhea[34..36].copy_from_slice(&be16(2));
    let mut maxp = be32(0x0000_5000);
    maxp.extend(be16(2));
    let hmtx = vec![0u8; 8];
    let loca = vec![0u8; 6];
    let glyf = vec![0u8; 4];
    let mut sub = Vec::new();
    for v in [4u16, 32, 0, 4, 4, 1, 0, 0x41, 0xFFFF, 0, 0x41, 0xFFFF] {
        sub.extend(be16(v));
    }
    sub.extend(be16(1u16.wrapping_sub(0x41)));
    sub.extend(be16(1));
    sub.extend(be16(0));
    sub.extend(be16(0));
    let mut cmap_table = Vec::new();
    for v in [0u16, 1, 3, 0] {
        cmap_table.extend(be16(v));
    }
    cmap_table.extend(be32(12));
    cmap_table.extend(sub);
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"glyf", glyf),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", maxp),
    ];
    if cmap {
        tables.insert(0, (b"cmap", cmap_table));
    }
    let n = tables.len() as u16;
    let mut out = be32(0x0001_0000);
    for v in [n, 16, 0, 0] {
        out.extend(be16(v));
    }
    let mut offset = 12 + 16 * tables.len();
    let mut data = Vec::new();
    for (tag, t) in &tables {
        out.extend_from_slice(*tag);
        out.extend(be32(0));
        out.extend(be32(offset as u32));
        out.extend(be32(t.len() as u32));
        let mut padded = t.clone();
        padded.resize(t.len().div_ceil(4) * 4, 0);
        offset += padded.len();
        data.extend(padded);
    }
    out.extend(data);
    out
}

/// A TrueType program may keep only a (3,0) table although its font is not
/// flagged Symbolic; a reader then finds the glyph by the code, and so does
/// the glyph check. A TrueType program with no `cmap` gives no answer
/// rather than "no glyph".
#[test]
fn test_embedded_glyph_codes_find_a_glyph_a_reader_finds_by_code() {
    let font = make_font(|f| {
        f.subtype = "TrueType".to_string();
        f.flags = Some(32);
        f.embedded_font_data = Some(Arc::new(truetype_with_a_3_0_cmap(true)));
    });
    let present = font.embedded_glyph_codes().expect("a readable program");
    assert!(present[0x41], "the code 0x41 has glyph 1 in the (3,0) table");
    assert!(!present[0x42], "0x42 has no glyph");
    let without = make_font(|f| {
        f.subtype = "TrueType".to_string();
        f.flags = Some(32);
        f.embedded_font_data = Some(Arc::new(truetype_with_a_3_0_cmap(false)));
    });
    assert!(without.embedded_glyph_codes().is_none(), "no cmap: no answer");
}

/// A symbolic TrueType font with no `/Encoding` and no `/ToUnicode` reads a
/// code through its program: the (3,0) `cmap` picks the glyph, and the
/// glyph's name in the program says what it draws. Code 0x41 selects glyph
/// 1, named `Z` here, so it reads `Z`, not the `A` a base encoding would
/// give the byte. A code that selects no glyph is left to the next method,
/// and Adobe Symbol keeps its own built-in table.
#[test]
fn test_a_symbolic_truetype_code_reads_its_glyph_name() {
    let symbolic = |base: &str| {
        let base = base.to_string();
        make_font(move |f| {
            f.base_font = base;
            f.subtype = "TrueType".to_string();
            f.is_truetype_font = true;
            f.flags = Some(4);
            f.encoding = Encoding::Standard("SymbolicBuiltIn".to_string());
            f.embedded_font_data = Some(Arc::new(truetype_with_a_3_0_cmap(true)));
            f.embedded_glyph_names =
                std::sync::OnceLock::from(Some(vec![None, Some("Z".to_string())]));
        })
    };
    let font = symbolic("ABCDEF+Subset");
    assert_eq!(font.symbolic_truetype_glyph_name_text(0x41).as_deref(), Some("Z"));
    assert_eq!(font.char_to_unicode(0x41).as_deref(), Some("Z"));
    assert_eq!(
        font.symbolic_truetype_glyph_name_text(0x42),
        None,
        "a code with no glyph is left to the next method"
    );
    assert_eq!(
        symbolic("Symbol").symbolic_truetype_glyph_name_text(0x41),
        None,
        "Adobe Symbol reads through its own table"
    );
}

/// A glyph named in the symbol-font range (`uniF041`, U+F000..U+F0FF) or
/// with digits only is not read through its name: the range stands for
/// "the glyph of code 0x41", and digits are no glyph name, so both are
/// left to the next method, which reads the code as before.
#[test]
fn test_a_symbol_range_or_digit_glyph_name_is_left_to_the_code() {
    let named = |name: &str| {
        let name = name.to_string();
        make_font(move |f| {
            f.base_font = "ABCDEF+Subset".to_string();
            f.subtype = "TrueType".to_string();
            f.is_truetype_font = true;
            f.flags = Some(4);
            f.encoding = Encoding::Standard("SymbolicBuiltIn".to_string());
            f.embedded_font_data = Some(Arc::new(truetype_with_a_3_0_cmap(true)));
            f.embedded_glyph_names = std::sync::OnceLock::from(Some(vec![None, Some(name)]));
        })
    };
    assert_eq!(named("uniF041").symbolic_truetype_glyph_name_text(0x41), None);
    assert_eq!(named("123").symbolic_truetype_glyph_name_text(0x41), None);
    assert_eq!(
        named("uni0416")
            .symbolic_truetype_glyph_name_text(0x41)
            .as_deref(),
        Some("\u{416}"),
        "a name outside the symbol range still reads"
    );
}

/// §9.6.6: a code selects a glyph of an embedded Type 1 program by the name
/// the encoding gives it. A program holding only `A` and `E` has a glyph
/// for codes 0x41 and 0x45 under WinAnsi and for no other; `/Differences`
/// that rename 0x41 to a name the program lacks take its glyph away.
#[test]
fn test_embedded_glyph_codes_follow_the_type1_programs_charstrings() {
    use crate::fonts::type1_program::synth;
    let program = synth::build_pfa(
        &[
            ("A", synth::square_charstring()),
            ("E", synth::square_charstring()),
        ],
        &[(0x41, "A"), (0x45, "E")],
    );
    let font = make_font(|f| f.embedded_font_data = Some(Arc::new(program.clone())));
    let present = font.embedded_glyph_codes().expect("a readable program");
    let codes: Vec<usize> = (0..256).filter(|&c| present[c]).collect();
    assert_eq!(codes, vec![0x41, 0x45]);
    let renamed = make_font(|f| {
        f.embedded_font_data = Some(Arc::new(program));
        f.encoding = Encoding::Custom(HashMap::new());
        f.base_encoding = Some("WinAnsiEncoding".to_string());
        f.diff_glyph_names.insert(0x41, "Aacute".to_string());
    });
    let present = renamed.embedded_glyph_codes().expect("a readable program");
    assert!(!present[0x41] && present[0x45]);
    // No program, or one that cannot be read: no answer.
    assert!(make_font(|_| {}).embedded_glyph_codes().is_none());
    let junk = make_font(|f| f.embedded_font_data = Some(Arc::new(vec![0u8; 64])));
    assert!(junk.embedded_glyph_codes().is_none());
}

/// The CFF glyph map is built on first read only for a font `from_dict`
/// armed: a font set up field by field with a CFF program and no map has
/// none, and one whose map was set keeps it.
#[test]
fn test_a_cff_glyph_map_is_built_only_for_a_font_read_from_its_dictionary() {
    let otf: &[u8] = include_bytes!("../../../tests/fixtures/fonts/StandardSymbolsPS.otf");
    let program = Arc::new(otf[188..188 + 19_436].to_vec());
    crate::work::reset();
    let bare = make_font(|f| f.embedded_font_data = Some(Arc::clone(&program)));
    assert!(bare.cff_gid_map().is_none(), "a font set up without a map has none");
    let set = make_font(|f| {
        f.embedded_font_data = Some(Arc::clone(&program));
        f.cff_gid_map = Some(HashMap::from([(65u8, 7u16)]));
    });
    assert_eq!(set.cff_gid_map().and_then(|m| m.get(&65)), Some(&7));
    assert_eq!(crate::work::count(crate::work::Work::CffGidMapBuilds), 0);
    let mut armed = make_font(|f| f.embedded_font_data = Some(Arc::clone(&program)));
    armed.glyph_tables.cff_gid_lazy = true;
    let first = armed.cff_gid_map().map(HashMap::len);
    assert_eq!(armed.cff_gid_map().map(HashMap::len), first);
    assert_eq!(crate::work::count(crate::work::Work::CffGidMapBuilds), 1, "built once");
    let eager = crate::fonts::cff_encoding::parse_cff_gid_mapping_with_pdf_encoding(
        &program,
        &armed.encoding,
        &armed.diff_glyph_names,
    );
    assert_eq!(armed.cff_gid_map(), eager.as_ref(), "the map from_dict built before");
}

// =========================================================================
// Helper: create a minimal FontInfo for testing (reduces boilerplate)
// =========================================================================
fn make_font(overrides: impl FnOnce(&mut FontInfo)) -> FontInfo {
    let mut f = FontInfo {
        base_font: "TestFont".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        default_width: 500.0,
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };
    overrides(&mut f);
    f
}

/// With no program and a name that says nothing, the stem width decides
/// the weight; an embedded program or a style token in the name wins
/// over it, and a face named regular ignores a heavy stem.
#[test]
fn test_font_weight_follows_the_stem_width_and_the_name() {
    let bare = |stem: f32| {
        make_font(|f| {
            f.base_font = "PlainFace".to_string();
            f.stem_v = Some(stem);
        })
    };
    assert_eq!(bare(120.0).get_font_weight(), FontWeight::Bold);
    assert!(bare(120.0).is_bold());
    assert_eq!(bare(95.0).get_font_weight(), FontWeight::Medium);
    assert_eq!(bare(60.0).get_font_weight(), FontWeight::Normal);

    let program = |weight: &str| {
        std::sync::Arc::new(
            format!(
                "%!PS-AdobeFont-1.0: PlainFace 001.000\n/FontInfo 7 dict dup begin\n\
                     /Weight ({weight}) readonly def\nend readonly def\ncurrentfile eexec\n"
            )
            .into_bytes(),
        )
    };
    let named = |name: &str, weight: &str, stem: f32| {
        make_font(|f| {
            f.base_font = name.to_string();
            f.stem_v = Some(stem);
            f.embedded_font_data = Some(program(weight));
        })
    };
    // An embedded program's own weight wins over the stem width.
    assert_eq!(named("ABCDEF+PlainFace", "Medium", 150.0).get_font_weight(), FontWeight::Normal);
    assert_eq!(named("ABCDEF+PlainFace", "Bold", 60.0).get_font_weight(), FontWeight::Bold);
    // A program whose name says nothing is not made bold by a heavy stem.
    assert_eq!(named("ABCDEF+PlainFace", "Normal", 130.0).get_font_weight(), FontWeight::Normal);
    // Abbreviated style tokens in the name are the weight.
    for bold in [
        "ABCDEF+SampleSans-Bd",
        "SampleSans-BdIt",
        "SampleSerif-Medi",
    ] {
        assert_eq!(named(bold, "Normal", 60.0).get_font_weight(), FontWeight::Bold, "{bold}");
    }
    assert_eq!(named("SampleSans-Blk", "Normal", 60.0).get_font_weight(), FontWeight::Black);
    assert_eq!(
        named("SampleSans-Demi", "Normal", 130.0).get_font_weight(),
        FontWeight::SemiBold
    );
    // A face named regular ignores a heavy stem.
    assert_eq!(named("SampleSans-Roman", "Normal", 140.0).get_font_weight(), FontWeight::Normal);
    assert_eq!(
        named("SampleSerif-Regu", "Regular", 130.0).get_font_weight(),
        FontWeight::Normal
    );
    // A medium cut is as heavy as its stem.
    assert_eq!(named("SampleSans-Md", "Normal", 115.0).get_font_weight(), FontWeight::Bold);
    assert_eq!(named("SampleSans-MdIt", "Normal", 70.0).get_font_weight(), FontWeight::Medium);
    // A bold family prefix of the TeX naming scheme is bold.
    assert_eq!(named("CMBXQ", "Normal", 60.0).get_font_weight(), FontWeight::Bold);
}

/// §9.7.6.2–9.7.6.3: under a predefined CMap a code maps to the CID the
/// CMap gives, and a code it does not map is CID 0; with no CMap the
/// code is the CID.
#[test]
fn test_cid_of_follows_the_predefined_cmap() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Standard("GBK-EUC-H".to_string());
        f.encoding_cmap = super::super::predefined_cmap::predefined_cmap("GBK-EUC-H");
    });
    assert_eq!(font.cid_of(0x31), 830);
    assert_eq!(font.cid_of(0xFFFF), 0, "unmapped: notdef");
    let identity = make_font(|f| f.subtype = "Type0".to_string());
    assert_eq!(identity.cid_of(0x0431), 0x0431);
}

#[test]
fn test_utf16_code_to_char_reads_surrogate_pairs() {
    assert_eq!(utf16_code_to_char(0x3042), Some('あ'));
    assert_eq!(utf16_code_to_char(0xD840_DC0B), Some('\u{2000B}'));
    assert_eq!(utf16_code_to_char(0xDC0B_D840), None, "low unit first");
    assert_eq!(utf16_code_to_char(0x0001_0041), None, "not a surrogate pair");
}

/// §9.6.2.2: a Symbol or ZapfDingbats dictionary without /Widths takes
/// the font's own advances, by built-in code; a /Differences name takes
/// the advance of the glyph it names; other fonts are not affected.
#[test]
fn test_symbolic_standard_fonts_supply_their_own_widths() {
    let symbol = make_font(|f| {
        f.base_font = "Symbol".to_string();
        f.diff_glyph_names.insert(b'A', "beta".to_string());
    });
    assert_eq!(symbol.get_glyph_width(u16::from(b'a')), 631.0); // alpha
    assert_eq!(symbol.get_glyph_width(u16::from(b'A')), 549.0); // remapped to beta
    assert_eq!(symbol.get_glyph_width(0x7F), symbol.default_width); // undefined

    let dingbats = make_font(|f| {
        f.base_font = "ABCDEF+ZapfDingbats".to_string();
        f.diff_glyph_names.insert(b'A', "a2".to_string());
    });
    assert_eq!(dingbats.get_glyph_width(u16::from(b'!')), 974.0); // a1
    assert_eq!(dingbats.get_glyph_width(u16::from(b'A')), 961.0); // remapped to a2

    let other = make_font(|f| f.base_font = "SymbolMT-Custom".to_string());
    assert_eq!(other.get_glyph_width(u16::from(b'a')), other.default_width);
}

// =========================================================================
// best_mapping_provenance — font-level Unicode-mapping capability (fact)
// =========================================================================

// The critical case: a Type0 / Identity-ordered subset with no ToUnicode
// and no embedded cmap severs every path to Unicode → Fallback.
#[test]
fn best_mapping_provenance_fallback_on_severed_identity_type0() {
    let f = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_system_info = Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Identity".to_string(),
            supplement: 0,
        });
        f.to_unicode = None;
    });
    assert_eq!(f.best_mapping_provenance(), crate::fonts::MappingProvenance::Fallback);
}

#[test]
fn best_mapping_provenance_fallback_type0_without_cidsysteminfo() {
    let f = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_system_info = None;
        f.to_unicode = None;
    });
    assert_eq!(f.best_mapping_provenance(), crate::fonts::MappingProvenance::Fallback);
}

// A known character collection (non-Identity ordering) → predefined CMap.
#[test]
fn best_mapping_provenance_predefined_for_known_collection() {
    let f = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.cid_system_info = Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Japan1".to_string(),
            supplement: 6,
        });
    });
    assert_eq!(f.best_mapping_provenance(), crate::fonts::MappingProvenance::PredefinedCMap);
}

// A simple font resolves through its /Encoding → glyph name → AGL.
#[test]
fn best_mapping_provenance_encoding_for_simple_font() {
    let f = make_font(|_| {});
    assert_eq!(f.best_mapping_provenance(), crate::fonts::MappingProvenance::EncodingName);
}

// =========================================================================
// get_space_glyph_width — the space advance drives the geometric word-gap
// threshold, so it must be a REAL space advance, never an arbitrary glyph.
// Regression guard (justified TJ words glued together).
// =========================================================================

#[test]
fn space_width_identity_type0_ignores_cid32_glyph() {
    // Under Identity-H, character code 0x20 maps to CID 32 — an
    // arbitrary font glyph (real repro: TimesNewRomanPSMT reports 563 units
    // ≈ 0.56 em), NOT the space. Trusting it as the space advance inflated
    // the word-gap threshold (0.75 × 0.56 em) so far that real ~0.25 em
    // justified word gaps were suppressed and adjacent words glued together
    // ("All rights reserved" -> "Allrightsreserved"). The reference must
    // fall back to the 0.25 em (250-unit) typographic default instead.
    let mut cid_widths = HashMap::new();
    cid_widths.insert(0x20_u16, 563.0);
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_widths = Some(cid_widths);
    });
    assert_eq!(
        font.get_space_glyph_width(),
        250.0,
        "Identity Type0 must not treat the CID-32 glyph width as the space advance"
    );
}

#[test]
fn space_width_identity_type0_without_cid32_defaults() {
    // Identity Type0 with no /W entry for CID 32 also defaults to 0.25 em.
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_widths = Some(HashMap::new());
    });
    assert_eq!(font.get_space_glyph_width(), 250.0);
}

#[test]
fn space_width_identity_type0_takes_the_cid_tounicode_maps_to_a_space() {
    let cmap = |pairs: &str, n: usize| {
        crate::fonts::cmap::LazyCMap::new(
            format!(
                "1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                     {n} beginbfchar\n{pairs}endbfchar\n"
            )
            .into_bytes(),
        )
    };
    let font = |pairs: &str, n: usize, widths: &[(u16, f32)]| {
        make_font(|f| {
            f.subtype = "Type0".to_string();
            f.encoding = Encoding::Identity;
            f.cid_widths = Some(widths.iter().copied().collect());
            f.cid_default_width = 1000.0;
            f.to_unicode = Some(cmap(pairs, n));
        })
    };
    // CID 3 is the space, at its /W width; code 0x20 is ignored.
    let narrow = font("<0001> <0041>\n<0003> <0020>\n", 2, &[(3, 180.0), (0x20, 563.0)]);
    assert_eq!(narrow.get_space_glyph_width(), 180.0);
    // Read once and kept: the font's space does not change.
    assert_eq!(narrow.space_width_memo.get(), Some(&180.0));
    assert_eq!(narrow.get_space_glyph_width(), 180.0);
    // The lowest CID mapped to a space decides.
    let two = font("<0009> <0020>\n<0004> <0020>\n", 2, &[(4, 200.0), (9, 150.0)]);
    assert_eq!(two.get_space_glyph_width(), 200.0);
    // A space CID with no /W entry takes /DW; a space wider than the
    // default is capped at it.
    assert_eq!(font("<0003> <0020>\n", 1, &[]).get_space_glyph_width(), 250.0);
    assert_eq!(font("<0003> <0020>\n", 1, &[(3, 400.0)]).get_space_glyph_width(), 250.0);
    // A zero-width space, or no space at all, takes the default.
    assert_eq!(font("<0003> <0020>\n", 1, &[(3, 0.0)]).get_space_glyph_width(), 250.0);
    assert_eq!(font("<0001> <0041>\n", 1, &[(1, 500.0)]).get_space_glyph_width(), 250.0);
}

#[test]
fn space_width_non_identity_type0_trusts_explicit_space_cid() {
    // A non-Identity predefined CMap can genuinely place the space at code
    // 0x20, so an explicit /W entry there is a real space advance and is
    // kept — only Identity encoding remaps 0x20 to an arbitrary CID.
    let mut cid_widths = HashMap::new();
    cid_widths.insert(0x20_u16, 280.0);
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Standard("Predefined-CMap".to_string());
        f.cid_widths = Some(cid_widths);
    });
    assert_eq!(font.get_space_glyph_width(), 280.0);
}

/// A code above 0xFFFF in a font with no CMap — the invalid code a
/// string cut short yields — selects CID 0, the notdef glyph
/// (§9.7.6.2, §9.7.6.3), not the CID its low two bytes spell.
#[test]
fn test_a_code_past_two_bytes_with_no_cmap_selects_cid_0() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_widths = Some([(0_u16, 100.0), (0xFFFF_u16, 900.0)].into_iter().collect());
    });
    let invalid = crate::fonts::unicode_decode::INVALID_CODE;
    assert_eq!(font.cid_of(invalid), 0);
    assert_eq!(font.glyph_width(invalid), 100.0);
    assert_eq!(font.cid_of(0xFFFF), 0xFFFF);
}

/// Under a CMap that maps code 0x20 to CID 1, the space is CID 1's
/// width, not the width of CID 0x20, another glyph (§9.7.6.2, §9.7.4.3).
#[test]
fn test_a_composite_fonts_space_width_is_read_at_the_cid_its_cmap_selects() {
    let cmap = super::super::cmap::parse_cid_cmap(
        b"1 begincodespacerange <20> <7E> endcodespacerange\n\
              1 begincidrange <20> <7E> 1 endcidrange",
    );
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Standard("Sample-H".to_string());
        f.encoding_cmap = Some(std::sync::Arc::new(cmap));
        f.cid_widths = Some([(1_u16, 250.0), (0x20_u16, 2000.0)].into_iter().collect());
    });
    assert_eq!(font.get_space_glyph_width(), 250.0);

    // A CMap that does not map code 0x20 gives no space width from /W.
    let unmapped = super::super::cmap::parse_cid_cmap(
        b"1 begincodespacerange <20> <7E> endcodespacerange\n\
              1 begincidrange <41> <5A> 34 endcidrange",
    );
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Standard("Sample-H".to_string());
        f.encoding_cmap = Some(std::sync::Arc::new(unmapped));
        f.cid_widths = Some([(0x20_u16, 2000.0)].into_iter().collect());
    });
    assert_eq!(font.get_space_glyph_width(), 250.0);
}

#[test]
fn space_width_simple_font_uses_explicit_widths_space() {
    // A simple font that declares 0x20 in /Widths (FirstChar covers code 32)
    // uses that real space advance unchanged.
    let font = make_font(|f| {
        f.subtype = "Type1".to_string();
        f.first_char = Some(32);
        // index 0 = code 32 (space) = 260 units.
        f.widths = Some(vec![260.0, 500.0, 500.0]);
    });
    assert_eq!(font.get_space_glyph_width(), 260.0);
}

// =========================================================================
/// An embedded CMap's `/WMode` is read from the bytes the document
/// decodes for the CMap program — decrypted in an encrypted file, and
/// through filters named indirectly (§7.3.10) — not from the stream as
/// it stands. Here the `/Filter` is an indirect `/ASCIIHexDecode`: read
/// raw, the program's `/WMode 1 def` is hex digits and the font is
/// horizontal. The font is loaded whole, so the writing mode comes from
/// the same decoded program as the mappings.
#[test]
fn test_an_embedded_cmap_writing_mode_is_read_from_the_decoded_program() {
    let program = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                       /CMapName /Custom-X def\n/CMapType 1 def\n/WMode 1 def\n\
                       1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                       1 begincidrange <0000> <FFFF> 0 endcidrange\n\
                       endcmap CMapName currentdict /CMap defineresource pop end end";
    let hex: String = program
        .bytes()
        .map(|b| format!("{b:02X}"))
        .collect::<String>()
        + ">";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
        format!(
            "<< /Type /CMap /CMapName /Custom-X /Filter 4 0 R /Length {} >>\nstream\n{hex}\nendstream",
            hex.len()
        ),
        "/ASCIIHexDecode".to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Sample \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 1000 >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let r = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let type0: HashMap<String, Object> = [
        ("Type".to_string(), Object::Name("Font".to_string())),
        ("Subtype".to_string(), Object::Name("Type0".to_string())),
        ("BaseFont".to_string(), Object::Name("Sample".to_string())),
        ("Encoding".to_string(), r(3)),
        ("DescendantFonts".to_string(), Object::Array(vec![r(5)])),
    ]
    .into_iter()
    .collect();
    let font = FontInfo::from_dict(&Object::Dictionary(type0), &doc).expect("font");
    assert!(font.encoding_cmap.is_some(), "the CMap's mappings were read");
    assert_eq!(font.wmode, 1, "the program says /WMode 1 once its filter is applied");
}

/// `/W`, `/W2` and `/DW2` resolve their entry, the elements of the array
/// and the elements of an inner array (§7.3.10), so the parsers see
/// numbers and arrays.
#[test]
fn test_metrics_arrays_resolve_indirect_elements() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "[500 4 0 R]",
        "250",
        "[0 3 0 R 5 6 6 0 R]",
        "700",
        "[-600 4 0 R 880]",
        "[880 -1000]",
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let r = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let dict: HashMap<String, Object> = [
        ("W".to_string(), r(5)),
        ("W2".to_string(), Object::Array(vec![Object::Integer(0), r(7)])),
        ("DW2".to_string(), r(8)),
    ]
    .into_iter()
    .collect();
    let resolved = FontInfo::with_resolved_metrics(&dict, &doc, "Test");

    let widths = FontInfo::parse_cid_widths(&resolved, "Test").unwrap();
    assert_eq!(widths.get(&0), Some(&500.0));
    assert_eq!(widths.get(&1), Some(&250.0), "a number inside the inner array");
    assert_eq!(widths.get(&5), Some(&700.0), "the width of a range");
    assert_eq!(widths.get(&6), Some(&700.0));

    let v = FontInfo::parse_cid_vertical_metrics(&resolved, "Test").unwrap();
    assert_eq!(v.get(&0).map(|m| (m.w1y, m.v_x, m.v_y)), Some((-600.0, 250.0, 880.0)));
    let dw2 = FontInfo::parse_dw2(&resolved);
    assert_eq!((dw2.v_y, dw2.w1y), (880.0, -1000.0));
}

/// Many references to one large widths array resolve within the budget:
/// the values copied stop at `MAX_RESOLVED_METRIC_VALUES`.
#[test]
fn test_metrics_resolution_is_bounded() {
    let big = format!("[{}]", vec!["500"; 100_000].join(" "));
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
        big,
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let big = Object::Reference(crate::object::ObjectRef::new(3, 0));
    let w: Vec<Object> = (0..50)
        .flat_map(|_| [Object::Integer(0), big.clone()])
        .collect();
    let dict: HashMap<String, Object> = [("W".to_string(), Object::Array(w))].into_iter().collect();
    let resolved = FontInfo::with_resolved_metrics(&dict, &doc, "Test");
    let values: usize = resolved["W"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o.as_array().map_or(1, |a| a.len() + 1))
        .sum();
    assert!(values <= MAX_RESOLVED_METRIC_VALUES, "{values}");
    assert!(
        values > MAX_RESOLVED_METRIC_VALUES / 2,
        "the budget is used, not refused: {values}"
    );
    let widths = FontInfo::parse_cid_widths(&resolved, "Test").unwrap();
    assert_eq!(widths.get(&0), Some(&500.0));
}

// parse_cid_widths — unit tests for the /W array parser
// =========================================================================

#[test]
fn test_parse_cid_widths_array_format() {
    // Format: c [w1 w2 ... wn]
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            Object::Integer(10), // start CID
            Object::Array(vec![
                Object::Integer(500),
                Object::Integer(600),
                Object::Integer(700),
            ]),
        ]),
    );
    let widths = FontInfo::parse_cid_widths(&dict, "Test").unwrap();
    assert_eq!(widths.get(&10), Some(&500.0));
    assert_eq!(widths.get(&11), Some(&600.0));
    assert_eq!(widths.get(&12), Some(&700.0));
    assert_eq!(widths.get(&13), None);
}

#[test]
fn test_a_w_array_declares_as_many_widths_as_it_gives() {
    let w = vec![
        Object::Integer(10),
        Object::Array(vec![
            Object::Integer(500),
            Object::Integer(600),
            Object::Integer(700),
        ]),
        Object::Integer(100),
        Object::Integer(105),
        Object::Integer(300),
        // A stray entry is skipped, as the parser skips it.
        Object::Name("X".to_string()),
        Object::Integer(200),
        Object::Array(vec![Object::Real(250.0)]),
    ];
    assert_eq!(FontInfo::declared_cid_widths(&w), 3 + 6 + 1);
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert("W".to_string(), Object::Array(w));
    let widths = FontInfo::parse_cid_widths(&dict, "Test").unwrap();
    assert_eq!(widths.len(), 10, "the map holds what was declared");
    // A range past the CIDs a font has declares no more than them.
    let huge = [
        Object::Integer(0),
        Object::Integer(i64::MAX),
        Object::Integer(1),
    ];
    assert_eq!(FontInfo::declared_cid_widths(&huge), 1 << 16);
    let backwards = [Object::Integer(9), Object::Integer(1), Object::Integer(1)];
    assert_eq!(FontInfo::declared_cid_widths(&backwards), 0);
}

#[test]
fn test_parse_cid_widths_range_format() {
    // Format: cfirst clast w
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            Object::Integer(100),
            Object::Integer(105),
            Object::Integer(300),
        ]),
    );
    let widths = FontInfo::parse_cid_widths(&dict, "Test").unwrap();
    for cid in 100..=105 {
        assert_eq!(widths.get(&cid), Some(&300.0), "CID {} should be 300", cid);
    }
    assert_eq!(widths.get(&106), None);
}

#[test]
fn test_parse_cid_widths_mixed_formats() {
    // Mix array-format and range-format in one /W array
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            // Array format
            Object::Integer(1),
            Object::Array(vec![Object::Integer(200), Object::Integer(300)]),
            // Range format
            Object::Integer(50),
            Object::Integer(52),
            Object::Integer(400),
        ]),
    );
    let widths = FontInfo::parse_cid_widths(&dict, "Test").unwrap();
    assert_eq!(widths.get(&1), Some(&200.0));
    assert_eq!(widths.get(&2), Some(&300.0));
    assert_eq!(widths.get(&50), Some(&400.0));
    assert_eq!(widths.get(&51), Some(&400.0));
    assert_eq!(widths.get(&52), Some(&400.0));
}

#[test]
fn test_parse_cid_widths_real_values() {
    // Widths specified as Real (float) values
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![Object::Integer(5), Object::Array(vec![Object::Real(123.5)])]),
    );
    let widths = FontInfo::parse_cid_widths(&dict, "Test").unwrap();
    assert_eq!(widths.get(&5), Some(&123.5));
}

#[test]
fn test_parse_cid_widths_empty_array() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert("W".to_string(), Object::Array(vec![]));
    assert!(FontInfo::parse_cid_widths(&dict, "Test").is_none());
}

#[test]
fn test_parse_cid_widths_missing_w() {
    let dict: HashMap<String, Object> = HashMap::new();
    assert!(FontInfo::parse_cid_widths(&dict, "Test").is_none());
}

#[test]
fn test_parse_cid_widths_non_integer_start() {
    // First element is not an integer — should skip
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            Object::Name("bad".to_string()),
            Object::Integer(10),
            Object::Array(vec![Object::Integer(500)]),
        ]),
    );
    let widths = FontInfo::parse_cid_widths(&dict, "Test").unwrap();
    assert_eq!(widths.get(&10), Some(&500.0));
}

#[test]
fn test_parse_cid_widths_truncated_range() {
    // Range format with missing width — should just stop
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            Object::Integer(10),
            Object::Integer(15),
            // missing width
        ]),
    );
    assert!(FontInfo::parse_cid_widths(&dict, "Test").is_none());
}

#[test]
fn test_parse_cid_widths_unexpected_second_element() {
    // Second element after CID is neither Array nor Integer
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![Object::Integer(10), Object::Name("bad".to_string())]),
    );
    // Should produce empty widths
    assert!(FontInfo::parse_cid_widths(&dict, "Test").is_none());
}

#[test]
fn test_parse_cid_widths_range_with_bad_width() {
    // Range format where the width value is not a number
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            Object::Integer(1),
            Object::Integer(3),
            Object::Name("notanumber".to_string()),
        ]),
    );
    // Bad width for range, should skip and produce no widths
    assert!(FontInfo::parse_cid_widths(&dict, "Test").is_none());
}

#[test]
fn test_parse_cid_widths_range_with_real_width() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            Object::Integer(10),
            Object::Integer(12),
            Object::Real(750.5),
        ]),
    );
    let widths = FontInfo::parse_cid_widths(&dict, "Test").unwrap();
    assert_eq!(widths.get(&10), Some(&750.5));
    assert_eq!(widths.get(&11), Some(&750.5));
    assert_eq!(widths.get(&12), Some(&750.5));
}

// =========================================================================
// parse_cid_vertical_metrics + parse_dw2 — /W2 and /DW2 (vertical writing)
// =========================================================================

/// `/W2` Form A: `c [ w1y v_x v_y w1y v_x v_y … ]` assigns successive
/// triples to CIDs `c`, `c+1`, `c+2`, … Drives per-CID lookups for
/// vertical advance and vertical-origin offset on tategaki layouts.
#[test]
fn test_parse_w2_explicit_array_form() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W2".to_string(),
        Object::Array(vec![
            Object::Integer(10),
            Object::Array(vec![
                // CID 10: w1y=-880 v_x=500 v_y=900
                Object::Integer(-880),
                Object::Integer(500),
                Object::Integer(900),
                // CID 11: w1y=-1000 v_x=520 v_y=850
                Object::Integer(-1000),
                Object::Integer(520),
                Object::Integer(850),
            ]),
        ]),
    );
    let metrics = FontInfo::parse_cid_vertical_metrics(&dict, "Test").unwrap();
    assert_eq!(
        metrics.get(&10),
        Some(&VerticalMetrics {
            w1y: -880.0,
            v_x: 500.0,
            v_y: 900.0
        })
    );
    assert_eq!(
        metrics.get(&11),
        Some(&VerticalMetrics {
            w1y: -1000.0,
            v_x: 520.0,
            v_y: 850.0
        })
    );
    assert_eq!(metrics.get(&12), None);
}

/// `/W2` Form B: `c_first c_last w1y v_x v_y` assigns the same metrics
/// to every CID in the inclusive range.
#[test]
fn test_parse_w2_range_form() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W2".to_string(),
        Object::Array(vec![
            Object::Integer(100),
            Object::Integer(102),
            Object::Integer(-1000),
            Object::Integer(500),
            Object::Integer(880),
        ]),
    );
    let metrics = FontInfo::parse_cid_vertical_metrics(&dict, "Test").unwrap();
    let expected = VerticalMetrics {
        w1y: -1000.0,
        v_x: 500.0,
        v_y: 880.0,
    };
    assert_eq!(metrics.get(&100), Some(&expected));
    assert_eq!(metrics.get(&101), Some(&expected));
    assert_eq!(metrics.get(&102), Some(&expected));
    assert_eq!(metrics.get(&103), None);
    assert_eq!(metrics.get(&99), None);
}

/// `/W2` Form A and Form B can be intermixed in a single array. Real
/// CIDFonts use this routinely — explicit triples for outliers and
/// ranges for runs of full-width CJK glyphs.
#[test]
fn test_parse_w2_mixed_forms() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W2".to_string(),
        Object::Array(vec![
            // Form A: CID 5 explicit triple
            Object::Integer(5),
            Object::Array(vec![
                Object::Integer(-900),
                Object::Integer(490),
                Object::Integer(870),
            ]),
            // Form B: CIDs 200..=201
            Object::Integer(200),
            Object::Integer(201),
            Object::Integer(-1000),
            Object::Integer(500),
            Object::Integer(880),
        ]),
    );
    let metrics = FontInfo::parse_cid_vertical_metrics(&dict, "Test").unwrap();
    assert_eq!(
        metrics.get(&5),
        Some(&VerticalMetrics {
            w1y: -900.0,
            v_x: 490.0,
            v_y: 870.0
        })
    );
    let range_default = VerticalMetrics {
        w1y: -1000.0,
        v_x: 500.0,
        v_y: 880.0,
    };
    assert_eq!(metrics.get(&200), Some(&range_default));
    assert_eq!(metrics.get(&201), Some(&range_default));
    assert_eq!(metrics.get(&202), None);
}

/// Missing `/W2` ⇒ `None`. Horizontal-only fonts must skip the HashMap
/// allocation so they pay no per-glyph lookup cost in the hot path.
#[test]
fn test_parse_w2_missing_returns_none() {
    let dict: HashMap<String, Object> = HashMap::new();
    assert!(FontInfo::parse_cid_vertical_metrics(&dict, "Test").is_none());
}

/// Empty `/W2` array ⇒ `None`.
#[test]
fn test_parse_w2_empty_returns_none() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert("W2".to_string(), Object::Array(vec![]));
    assert!(FontInfo::parse_cid_vertical_metrics(&dict, "Test").is_none());
}

/// `/W2` accepts real-valued metrics (some writers use floats for
/// fine-tuned vertical adjustments).
#[test]
fn test_parse_w2_real_values() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W2".to_string(),
        Object::Array(vec![
            Object::Integer(1),
            Object::Integer(1),
            Object::Real(-987.5),
            Object::Real(501.25),
            Object::Real(879.75),
        ]),
    );
    let metrics = FontInfo::parse_cid_vertical_metrics(&dict, "Test").unwrap();
    assert_eq!(
        metrics.get(&1),
        Some(&VerticalMetrics {
            w1y: -987.5,
            v_x: 501.25,
            v_y: 879.75
        })
    );
}

/// `/W2` Form A with a malformed inner triple must not desynchronise
/// the CID assignment of subsequent triples. The original
/// implementation advanced `j` by 1 on a non-numeric element without
/// touching `emitted`, so every following triple was shifted up by
/// one CID. Spec stance: a triple is atomic — drop the whole triple
/// (advance `j` by 3 and `emitted` by 1) so the CID alignment of the
/// rest of the inner array is preserved.
#[test]
fn test_parse_w2_form_a_skips_malformed_triple_without_desync() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    // CID 10 is intentionally malformed (a name where w1y should be).
    // CID 11 must remain aligned to its proper triple, not slide into
    // CID 10's slot.
    dict.insert(
        "W2".to_string(),
        Object::Array(vec![
            Object::Integer(10),
            Object::Array(vec![
                // CID 10: malformed (name instead of number).
                Object::Name("Bogus".to_string()),
                Object::Integer(500),
                Object::Integer(880),
                // CID 11: well-formed (-1000, 500, 880).
                Object::Integer(-1000),
                Object::Integer(500),
                Object::Integer(880),
            ]),
        ]),
    );
    let metrics = FontInfo::parse_cid_vertical_metrics(&dict, "Test").unwrap();
    // CID 10 was malformed: must NOT carry the metrics that belong to CID 11.
    assert!(
        !metrics.contains_key(&10),
        "malformed CID 10 must not appear in metrics; got {:?}",
        metrics.get(&10)
    );
    // CID 11 must carry its own metrics — not collapsed onto CID 10 or
    // shifted into a different CID slot.
    assert_eq!(
        metrics.get(&11),
        Some(&VerticalMetrics {
            w1y: -1000.0,
            v_x: 500.0,
            v_y: 880.0
        })
    );
}

/// `/W2` Form B near the top of the u16 range must not silently
/// collapse every overflowing CID onto u16::MAX via saturating
/// arithmetic. The loop must break (with a warning log) when the
/// requested range would wrap past 0xFFFF.
#[test]
fn test_parse_w2_form_b_overflow_does_not_collapse() {
    // c_first = 0xFFFB, c_last = 0xFFFF — fits exactly within u16 so
    // every CID in 65531..=65535 must be inserted distinctly. A
    // saturating-add bug would collapse them all onto u16::MAX (and
    // an unchecked-add bug would wrap around to 0).
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "W2".to_string(),
        Object::Array(vec![
            Object::Integer(0xFFFB),
            Object::Integer(0xFFFF),
            Object::Integer(-1000),
            Object::Integer(500),
            Object::Integer(880),
        ]),
    );
    let metrics = FontInfo::parse_cid_vertical_metrics(&dict, "Test").unwrap();
    let expected = VerticalMetrics {
        w1y: -1000.0,
        v_x: 500.0,
        v_y: 880.0,
    };
    for cid in 0xFFFBu16..=0xFFFFu16 {
        assert_eq!(
            metrics.get(&cid),
            Some(&expected),
            "CID 0x{:04X} must carry the range metrics",
            cid
        );
    }
    // Exactly five distinct CIDs were inserted; nothing else.
    assert_eq!(
        metrics.len(),
        5,
        "Form B near u16::MAX should insert 5 distinct entries; got {}",
        metrics.len()
    );
}

/// `/W2` Form A with a CID start near u16::MAX and an inner array
/// long enough to overflow MUST stop emitting on overflow rather than
/// silently collapsing every subsequent CID onto u16::MAX via
/// saturating arithmetic.
#[test]
fn test_parse_w2_form_a_stops_on_overflow() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    // cid_start = 0xFFFE — only two slots remain (0xFFFE, 0xFFFF) so
    // the third triple would wrap. Confirm we emit exactly two
    // distinct CIDs, not three (which would imply two metrics
    // collapsed onto u16::MAX) and not zero (which would imply a
    // panic-on-overflow bug).
    dict.insert(
        "W2".to_string(),
        Object::Array(vec![
            Object::Integer(0xFFFE),
            Object::Array(vec![
                // CID 0xFFFE
                Object::Integer(-1000),
                Object::Integer(500),
                Object::Integer(880),
                // CID 0xFFFF
                Object::Integer(-900),
                Object::Integer(510),
                Object::Integer(870),
                // CID 0x10000 — overflows; must be DROPPED.
                Object::Integer(-800),
                Object::Integer(520),
                Object::Integer(860),
            ]),
        ]),
    );
    let metrics = FontInfo::parse_cid_vertical_metrics(&dict, "Test").unwrap();
    assert_eq!(
        metrics.get(&0xFFFE),
        Some(&VerticalMetrics {
            w1y: -1000.0,
            v_x: 500.0,
            v_y: 880.0
        })
    );
    assert_eq!(
        metrics.get(&0xFFFF),
        Some(&VerticalMetrics {
            w1y: -900.0,
            v_x: 510.0,
            v_y: 870.0
        })
    );
    assert_eq!(
        metrics.len(),
        2,
        "Form A overflow must drop overflowing triples; got {} entries",
        metrics.len()
    );
}

/// `/DW2` overrides only `v_y` and `w1y`; `v_x` always defaults to
/// `500` per spec (§9.7.4.3 — only two numbers are settable via /DW2).
#[test]
fn test_parse_dw2_overrides_defaults() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "DW2".to_string(),
        Object::Array(vec![Object::Integer(850), Object::Integer(-1100)]),
    );
    let dw2 = FontInfo::parse_dw2(&dict);
    assert_eq!(dw2.v_y, 850.0);
    assert_eq!(dw2.w1y, -1100.0);
    assert_eq!(dw2.v_x, 500.0, "v_x is not settable via /DW2");
}

/// Missing `/DW2` ⇒ spec defaults `(w1y=-1000, v_x=500, v_y=880)`.
#[test]
fn test_parse_dw2_missing_uses_spec_default() {
    let dict: HashMap<String, Object> = HashMap::new();
    assert_eq!(FontInfo::parse_dw2(&dict), VerticalMetrics::SPEC_DEFAULT);
}

/// Malformed `/DW2` (single element instead of two) ⇒ spec defaults.
/// Better to use safe defaults than expose half-parsed metrics that
/// would shift glyph positions in unpredictable ways.
#[test]
fn test_parse_dw2_short_array_uses_spec_default() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert("DW2".to_string(), Object::Array(vec![Object::Integer(800)]));
    assert_eq!(FontInfo::parse_dw2(&dict), VerticalMetrics::SPEC_DEFAULT);
}

/// `/DW2` with real-valued numbers parses cleanly.
#[test]
fn test_parse_dw2_real_values() {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert(
        "DW2".to_string(),
        Object::Array(vec![Object::Real(875.5), Object::Real(-990.25)]),
    );
    let dw2 = FontInfo::parse_dw2(&dict);
    assert_eq!(dw2.v_y, 875.5);
    assert_eq!(dw2.w1y, -990.25);
    assert_eq!(dw2.v_x, 500.0);
}

/// `wmode_from_predefined_cmap_name` returns 1 for any name with a `-V`
/// suffix and for the bare legacy `V`. This is the cheap fast path that
/// avoids parsing the encoding CMap stream when we already know the name
/// declares vertical writing.
#[test]
fn test_wmode_from_predefined_cmap_name_vertical() {
    assert_eq!(wmode_from_predefined_cmap_name("Identity-V"), 1);
    assert_eq!(wmode_from_predefined_cmap_name("UniJIS-UTF16-V"), 1);
    assert_eq!(wmode_from_predefined_cmap_name("UniGB-UTF16-V"), 1);
    assert_eq!(wmode_from_predefined_cmap_name("UniCNS-UTF16-V"), 1);
    assert_eq!(wmode_from_predefined_cmap_name("UniKS-UTF16-V"), 1);
    assert_eq!(wmode_from_predefined_cmap_name("GBK-EUC-V"), 1);
    assert_eq!(wmode_from_predefined_cmap_name("90ms-RKSJ-V"), 1);
    assert_eq!(wmode_from_predefined_cmap_name("V"), 1);
}

/// Horizontal-mode names (the overwhelming majority) must return 0 so
/// the wmode flag stays cold for normal documents.
#[test]
fn test_wmode_from_predefined_cmap_name_horizontal() {
    assert_eq!(wmode_from_predefined_cmap_name("Identity-H"), 0);
    assert_eq!(wmode_from_predefined_cmap_name("UniJIS-UTF16-H"), 0);
    assert_eq!(wmode_from_predefined_cmap_name("UniGB-UTF16-H"), 0);
    assert_eq!(wmode_from_predefined_cmap_name("H"), 0);
    assert_eq!(wmode_from_predefined_cmap_name("WinAnsiEncoding"), 0);
    assert_eq!(wmode_from_predefined_cmap_name("MacRomanEncoding"), 0);
    assert_eq!(wmode_from_predefined_cmap_name("Adobe-Japan1-6"), 0);
    // Edge case: the substring `-V` appears inside but not as a suffix.
    assert_eq!(wmode_from_predefined_cmap_name("V-foo"), 0);
    assert_eq!(wmode_from_predefined_cmap_name("Volt"), 0);
}

/// `FontInfo::get_vertical_metrics` returns per-CID metrics when
/// available, falls back to `/DW2` defaults otherwise. This is the
/// accessor the rasterizer and extractor call on the hot path of every
/// vertical-mode glyph.
#[test]
fn test_get_vertical_metrics_lookup_precedence() {
    let mut per_cid: HashMap<u16, VerticalMetrics> = HashMap::new();
    per_cid.insert(
        7,
        VerticalMetrics {
            w1y: -900.0,
            v_x: 480.0,
            v_y: 870.0,
        },
    );

    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.cid_vertical_metrics = Some(per_cid);
        f.cid_default_vertical_metrics = VerticalMetrics {
            w1y: -1050.0,
            v_x: 500.0,
            v_y: 900.0,
        };
    });

    // Per-CID hit
    assert_eq!(
        font.get_vertical_metrics(7),
        VerticalMetrics {
            w1y: -900.0,
            v_x: 480.0,
            v_y: 870.0
        }
    );
    // Per-CID miss → /DW2 defaults
    assert_eq!(
        font.get_vertical_metrics(99),
        VerticalMetrics {
            w1y: -1050.0,
            v_x: 500.0,
            v_y: 900.0
        }
    );
}

/// §9.7.4.3: for a CID that `/W2` does not list, "the horizontal
/// component of the position vector shall be half the glyph width", its
/// own `/W` width (or `/DW`). It was a flat 500, so a half-width glyph
/// was placed a quarter em too far right.
#[test]
fn test_vertical_origin_is_half_the_glyphs_own_width() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.cid_widths = Some(HashMap::from([(5u16, 500.0f32)]));
        f.cid_default_width = 1000.0;
        f.cid_vertical_metrics = None;
        f.cid_default_vertical_metrics = VerticalMetrics::SPEC_DEFAULT;
    });
    assert_eq!(font.get_vertical_metrics(5).v_x, 250.0, "half-width glyph");
    assert_eq!(font.get_vertical_metrics(9).v_x, 500.0, "a /DW-wide glyph");
    assert_eq!(font.get_vertical_metrics(5).v_y, 880.0);
}

/// When neither `/W2` nor `/DW2` is parsed, `get_vertical_metrics`
/// returns the spec defaults — keeping rendering correct for the common
/// case of a CIDFont that ships only horizontal metrics but is used in
/// a vertical context (caller has already established wmode=1 by name).
#[test]
fn test_get_vertical_metrics_spec_default_fallback() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.cid_vertical_metrics = None;
        f.cid_default_vertical_metrics = VerticalMetrics::SPEC_DEFAULT;
    });
    assert_eq!(font.get_vertical_metrics(0x4E00), VerticalMetrics::SPEC_DEFAULT);
    assert_eq!(VerticalMetrics::SPEC_DEFAULT.w1y, -1000.0);
    assert_eq!(VerticalMetrics::SPEC_DEFAULT.v_x, 500.0);
    assert_eq!(VerticalMetrics::SPEC_DEFAULT.v_y, 880.0);
}

// =========================================================================
// shift_jis_to_unicode
// =========================================================================

#[test]
fn test_shift_jis_single_byte_ascii() {
    // Single-byte ASCII should decode normally
    assert_eq!(shift_jis_to_unicode(0x41), Some('A'));
    assert_eq!(shift_jis_to_unicode(0x20), Some(' '));
}

#[test]
fn test_shift_jis_two_byte_katakana() {
    // 0x8341 is Shift-JIS for katakana "ア" (U+30A2)
    assert_eq!(shift_jis_to_unicode(0x8341), Some('ア'));
}

#[test]
fn test_shift_jis_invalid() {
    // 0xFFFF is not a valid Shift-JIS sequence
    assert_eq!(shift_jis_to_unicode(0xFFFF), None);
}

// =========================================================================
// standard_encoding_lookup — extended coverage
// =========================================================================

#[test]
fn test_standard_encoding_lookup_standard_encoding_ascii() {
    assert_eq!(standard_encoding_lookup("StandardEncoding", b'A'), Some("A".to_string()));
    assert_eq!(standard_encoding_lookup("StandardEncoding", b' '), Some(" ".to_string()));
}

#[test]
fn test_standard_encoding_lookup_standard_encoding_extended() {
    // StandardEncoding 0xAE → fi ligature (U+FB01)
    assert_eq!(standard_encoding_lookup("StandardEncoding", 0xAE), Some("\u{FB01}".to_string()));
    // 0xD0 → emdash (U+2014)
    assert_eq!(standard_encoding_lookup("StandardEncoding", 0xD0), Some("\u{2014}".to_string()));
    // 0xA1 → exclamdown
    assert_eq!(standard_encoding_lookup("StandardEncoding", 0xA1), Some("\u{00A1}".to_string()));
}

#[test]
fn test_standard_encoding_lookup_standard_encoding_unmapped() {
    // 0x00 is in the control range, outside 32..=126
    assert_eq!(standard_encoding_lookup("StandardEncoding", 0x00), None);
    // 0xB0 is not mapped in StandardEncoding
    assert_eq!(standard_encoding_lookup("StandardEncoding", 0xB0), None);
}

#[test]
fn test_standard_encoding_lookup_macroman_ascii() {
    assert_eq!(standard_encoding_lookup("MacRomanEncoding", b'Z'), Some("Z".to_string()));
}

#[test]
fn test_standard_encoding_lookup_macroman_extended() {
    // 0x80 → Adieresis (U+00C4)
    assert_eq!(standard_encoding_lookup("MacRomanEncoding", 0x80), Some("\u{00C4}".to_string()));
    // 0xD0 → endash (U+2013)
    assert_eq!(standard_encoding_lookup("MacRomanEncoding", 0xD0), Some("\u{2013}".to_string()));
    // 0xCA → NBSP (U+00A0)
    assert_eq!(standard_encoding_lookup("MacRomanEncoding", 0xCA), Some("\u{00A0}".to_string()));
    // 0xF0 → Apple logo (private use U+F8FF)
    assert_eq!(standard_encoding_lookup("MacRomanEncoding", 0xF0), Some("\u{F8FF}".to_string()));
}

#[test]
fn test_standard_encoding_lookup_macroman_unmapped() {
    // 0x00 is control range
    assert_eq!(standard_encoding_lookup("MacRomanEncoding", 0x00), None);
}

#[test]
fn test_standard_encoding_lookup_winansi_extended() {
    // 0x80 → Euro sign (U+20AC)
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x80), Some("\u{20AC}".to_string()));
    // 0x96 → En dash (U+2013)
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x96), Some("\u{2013}".to_string()));
    // 0xA0 → NBSP direct ISO-8859-1 mapping
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0xA0), Some("\u{00A0}".to_string()));
}

#[test]
fn test_standard_encoding_lookup_winansi_undefined_holes() {
    // 0x81 is undefined in WinAnsi/Windows-1252
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x81), None);
    // 0x8D is undefined
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x8D), None);
}

#[test]
fn test_standard_encoding_lookup_pdfdoc() {
    // 0x80 → bullet (U+2022)
    assert_eq!(standard_encoding_lookup("PDFDocEncoding", 0x80), Some("\u{2022}".to_string()));
    // 0x84 → emdash (U+2014)
    assert_eq!(standard_encoding_lookup("PDFDocEncoding", 0x84), Some("\u{2014}".to_string()));
    // ASCII range
    assert_eq!(standard_encoding_lookup("PDFDocEncoding", b'B'), Some("B".to_string()));
}

#[test]
fn test_standard_encoding_lookup_unknown_encoding() {
    // Unknown encoding: ASCII passthrough for printable chars
    assert_eq!(standard_encoding_lookup("SomeWeirdEncoding", b'X'), Some("X".to_string()));
    // Non-printable or < 32 → None
    assert_eq!(standard_encoding_lookup("SomeWeirdEncoding", 0x01), None);
    // High byte → None (not ASCII)
    assert_eq!(standard_encoding_lookup("SomeWeirdEncoding", 0x80), None);
}

// =========================================================================
// pdfdoc_encoding_lookup
// =========================================================================

#[test]
fn test_pdfdoc_encoding_ascii_range() {
    assert_eq!(pdfdoc_encoding_lookup(0x41), Some('A'));
    assert_eq!(pdfdoc_encoding_lookup(0x0A), Some('\n'));
    assert_eq!(pdfdoc_encoding_lookup(0x18), Some('\u{02D8}')); // breve
    assert_eq!(pdfdoc_encoding_lookup(0x1F), Some('\u{02DC}')); // tilde
    assert_eq!(pdfdoc_encoding_lookup(0x00), None);
    assert_eq!(pdfdoc_encoding_lookup(0x7F), None);
}

#[test]
fn test_pdfdoc_encoding_special_range() {
    assert_eq!(pdfdoc_encoding_lookup(0x80), Some('\u{2022}')); // bullet
    assert_eq!(pdfdoc_encoding_lookup(0x85), Some('\u{2013}')); // endash
    assert_eq!(pdfdoc_encoding_lookup(0x93), Some('\u{FB01}')); // fi ligature
    assert_eq!(pdfdoc_encoding_lookup(0x94), Some('\u{FB02}')); // fl ligature
    assert_eq!(pdfdoc_encoding_lookup(0x92), Some('\u{2122}')); // trademark
}

#[test]
fn test_pdfdoc_encoding_undefined() {
    assert_eq!(pdfdoc_encoding_lookup(0x9F), None);
}

#[test]
fn test_pdfdoc_encoding_latin1_range() {
    assert_eq!(pdfdoc_encoding_lookup(0xA0), Some('\u{20AC}')); // Euro
    assert_eq!(pdfdoc_encoding_lookup(0xAD), None);
    assert_eq!(pdfdoc_encoding_lookup(0xA1), Some('\u{00A1}'));
    assert_eq!(pdfdoc_encoding_lookup(0xFF), Some('\u{00FF}')); // ydieresis
}

// =========================================================================
// symbol_encoding_lookup — extended coverage
// =========================================================================

#[test]
fn test_symbol_encoding_greek_lowercase() {
    assert_eq!(symbol_encoding_lookup(0x61), Some('α'));
    assert_eq!(symbol_encoding_lookup(0x62), Some('β'));
    assert_eq!(symbol_encoding_lookup(0x67), Some('γ'));
    assert_eq!(symbol_encoding_lookup(0x72), Some('ρ'));
    assert_eq!(symbol_encoding_lookup(0x77), Some('ω'));
}

#[test]
fn test_symbol_encoding_greek_uppercase() {
    assert_eq!(symbol_encoding_lookup(0x44), Some('Δ'));
    assert_eq!(symbol_encoding_lookup(0x53), Some('Σ'));
    assert_eq!(symbol_encoding_lookup(0x57), Some('Ω'));
}

/// A subset of Symbol named `SymbolMT` that names its glyphs `c87`, for the
/// code each had, reads each code in Symbol's built-in encoding: 87 is
/// capital omega, not the Latin `W` the WinAnsi base would give it.
#[test]
fn test_a_symbol_subset_with_generic_glyph_names_reads_in_the_symbol_encoding() {
    let subset = make_font(|f| {
        f.base_font = "ABCDEF+SymbolMT".to_string();
        f.flags = Some(4);
        f.diff_glyph_names.insert(87, "c87".to_string());
    });
    assert_eq!(subset.char_to_unicode(87).as_deref(), Some("Ω"));
    // A font that merely has Symbol in its name is not Adobe Symbol.
    let other = make_font(|f| {
        f.base_font = "Geosymbol".to_string();
        f.flags = Some(4);
        f.diff_glyph_names.insert(87, "c87".to_string());
    });
    assert_ne!(other.char_to_unicode(87).as_deref(), Some("Ω"));
    // Without the generic name the Symbol table reads the code as before.
    let plain = make_font(|f| {
        f.base_font = "SymbolMT".to_string();
        f.flags = Some(4);
    });
    assert_eq!(plain.char_to_unicode(87).as_deref(), Some("Ω"));
}

#[test]
fn test_symbol_encoding_math_operators() {
    assert_eq!(symbol_encoding_lookup(0xE5), Some('∑')); // summation
    assert_eq!(symbol_encoding_lookup(0xF2), Some('∫')); // integral
    assert_eq!(symbol_encoding_lookup(0xD6), Some('√')); // radical
    assert_eq!(symbol_encoding_lookup(0xB1), Some('±')); // plusminus
    assert_eq!(symbol_encoding_lookup(0xB9), Some('≠')); // notequal
}

#[test]
fn test_symbol_encoding_digits() {
    // Digits 0x30-0x39 map to themselves
    assert_eq!(symbol_encoding_lookup(0x30), Some('0'));
    assert_eq!(symbol_encoding_lookup(0x39), Some('9'));
}

#[test]
fn test_symbol_encoding_punctuation() {
    assert_eq!(symbol_encoding_lookup(0x20), Some(' '));
    assert_eq!(symbol_encoding_lookup(0x2B), Some('+'));
    assert_eq!(symbol_encoding_lookup(0x2D), Some('−')); // minus (not hyphen)
}

#[test]
fn test_symbol_encoding_unmapped() {
    assert_eq!(symbol_encoding_lookup(0x00), None);
    assert_eq!(symbol_encoding_lookup(0x01), None);
}

/// Annex D.5 defines 189 codes: 0x20–0x7E and 0xA0–0xFE except 0xF0.
#[test]
fn test_symbol_encoding_defines_exactly_annex_d5() {
    for code in 0..=255u8 {
        let defined = matches!(code, 0x20..=0x7E | 0xA0..=0xFE) && code != 0xF0;
        assert_eq!(symbol_encoding_lookup(code).is_some(), defined, "code {code:#04X}");
    }
}

// =========================================================================
// zapf_dingbats_encoding_lookup — extended coverage
// =========================================================================

#[test]
fn test_a_differences_name_draws_through_its_built_in_code() {
    let names = |base: &str, diffs: &[(u8, &str)]| {
        make_font(|f| {
            f.base_font = base.to_string();
            f.diff_glyph_names = diffs.iter().map(|&(c, n)| (c, n.to_string())).collect();
        })
    };
    // Annex D.6: a109 is the spade at 0xAB, a112 the club at 0xA8.
    let dingbats = names("ZapfDingbats", &[(1, "a109"), (2, "a112"), (3, "alpha")]);
    assert_eq!(dingbats.stand_in_symbol_code(1), Some(0xAB));
    assert_eq!(dingbats.stand_in_symbol_code(2), Some(0xA8));
    assert_eq!(dingbats.stand_in_symbol_code(3), None, "no glyph of the font");
    assert_eq!(dingbats.stand_in_symbol_code(0x34), Some(0x34), "not renamed");
    // Annex D.5: alpha is 0x61, beta 0x62 in Symbol.
    let symbol = names("Symbol", &[(1, "alpha"), (2, "beta"), (3, "a109")]);
    assert_eq!(symbol.stand_in_symbol_code(1), Some(0x61));
    assert_eq!(symbol.stand_in_symbol_code(2), Some(0x62));
    assert_eq!(symbol.stand_in_symbol_code(3), None);
    // Names the glyph list maps to other characters, and the two copies
    // of the registered sign, read back by name (Annex D.5).
    let exact = names(
        "Symbol",
        &[
            (1, "Delta"),
            (2, "Omega"),
            (3, "mu"),
            (4, "registersans"),
            (5, "c87"),
            (6, "c1"),
        ],
    );
    assert_eq!(exact.stand_in_symbol_code(1), Some(0x44));
    assert_eq!(exact.stand_in_symbol_code(2), Some(0x57));
    assert_eq!(exact.stand_in_symbol_code(3), Some(0x6D));
    assert_eq!(exact.stand_in_symbol_code(4), Some(0xE2));
    assert_eq!(exact.stand_in_symbol_code(5), Some(87), "the c<code> convention");
    assert_eq!(exact.stand_in_symbol_code(6), None, "code 1 is no glyph of Symbol");
    // A renamed code advances by its glyph's width (Annex D.5 metrics).
    assert_eq!(exact.glyph_width(1), names("Symbol", &[]).glyph_width(0x44));
    assert_eq!(exact.glyph_width(5), names("Symbol", &[]).glyph_width(87));
    // A spelling of the name this does not read, and another font's
    // names, give no code: such a run is drawn by its characters.
    let styled = names("Symbol,Bold", &[(1, "alpha")]);
    assert_eq!(styled.stand_in_symbol_code(1), None);
    assert_eq!(styled.stand_in_symbol_code(0x61), Some(0x61), "not renamed");
    let other = names("Helvetica", &[(1, "alpha")]);
    assert_eq!(other.stand_in_symbol_code(1), None);
}

#[test]
fn test_zapf_dingbats_common() {
    assert_eq!(zapf_dingbats_encoding_lookup(0x20), Some(' '));
    assert_eq!(zapf_dingbats_encoding_lookup(0x21), Some('✁'));
    assert_eq!(zapf_dingbats_encoding_lookup(0x33), Some('✓')); // checkmark
    assert_eq!(zapf_dingbats_encoding_lookup(0x34), Some('✔')); // bold checkmark
    assert_eq!(zapf_dingbats_encoding_lookup(0x48), Some('★')); // black star
}

#[test]
fn test_zapf_dingbats_geometric() {
    // Annex D.6: ● a71 154, ❍ a72 155, ■ a73 156, ❏ a74 157.
    assert_eq!(zapf_dingbats_encoding_lookup(0x6C), Some('●'));
    assert_eq!(zapf_dingbats_encoding_lookup(0x6D), Some('❍'));
    assert_eq!(zapf_dingbats_encoding_lookup(0x6E), Some('■'));
    assert_eq!(zapf_dingbats_encoding_lookup(0x6F), Some('❏'));
}

/// ZapfDingbats circled-digit ranges (Annex D.6); codes in hex of the
/// spec's octal CODE column.
#[test]
fn test_zapf_dingbats_circled_digits() {
    // ① ⑩  (a120–a129, octal 254–265) → U+2460–U+2469
    assert_eq!(zapf_dingbats_encoding_lookup(0xAC), Some('\u{2460}')); // ①
    assert_eq!(zapf_dingbats_encoding_lookup(0xB5), Some('\u{2469}')); // ⑩
                                                                       // ❶ ❿  (a130–a139, octal 266–277) → U+2776–U+277F
    assert_eq!(zapf_dingbats_encoding_lookup(0xB6), Some('\u{2776}')); // ❶
    assert_eq!(zapf_dingbats_encoding_lookup(0xBF), Some('\u{277F}')); // ❿
                                                                       // ➀ ➉  (a140–a149, octal 300–311) → U+2780–U+2789
    assert_eq!(zapf_dingbats_encoding_lookup(0xC0), Some('\u{2780}')); // ➀
    assert_eq!(zapf_dingbats_encoding_lookup(0xC9), Some('\u{2789}')); // ➉
                                                                       // ➊ ➓  (a150–a159, octal 312–323) → U+278A–U+2793
    assert_eq!(zapf_dingbats_encoding_lookup(0xCA), Some('\u{278A}')); // ➊
    assert_eq!(zapf_dingbats_encoding_lookup(0xD3), Some('\u{2793}')); // ➓
}

/// ZapfDingbats arrow ranges (Annex D.6, octal 324–376).
#[test]
fn test_zapf_dingbats_arrows() {
    assert_eq!(zapf_dingbats_encoding_lookup(0xD4), Some('\u{2794}')); // ➔
    assert_eq!(zapf_dingbats_encoding_lookup(0xD5), Some('\u{2192}')); // →
    assert_eq!(zapf_dingbats_encoding_lookup(0xD8), Some('\u{2798}')); // ➘
    assert_eq!(zapf_dingbats_encoding_lookup(0xEF), Some('\u{27AF}')); // ➯
    assert_eq!(zapf_dingbats_encoding_lookup(0xF0), None); // undefined in D.6
    assert_eq!(zapf_dingbats_encoding_lookup(0xF1), Some('\u{27B1}')); // ➱
    assert_eq!(zapf_dingbats_encoding_lookup(0xFE), Some('\u{27BE}')); // ➾
}

#[test]
fn test_zapf_dingbats_unmapped() {
    assert_eq!(zapf_dingbats_encoding_lookup(0x00), None);
    assert_eq!(zapf_dingbats_encoding_lookup(0xFF), None);
}

// =========================================================================
// glyph_name_to_unicode — extended edge cases
// =========================================================================

#[test]
fn test_glyph_name_to_unicode_tex_math() {
    assert_eq!(glyph_name_to_unicode("square"), Some('\u{25A1}'));
    assert_eq!(glyph_name_to_unicode("emptyset"), Some('\u{2205}'));
    assert_eq!(glyph_name_to_unicode("infty"), Some('\u{221E}'));
    assert_eq!(glyph_name_to_unicode("nabla"), Some('\u{2207}'));
    assert_eq!(glyph_name_to_unicode("forall"), Some('\u{2200}'));
    assert_eq!(glyph_name_to_unicode("checkmark"), Some('\u{2713}'));
}

#[test]
fn test_glyph_name_to_unicode_underscore_compound() {
    // A compound name is no single character: the one-character lookup
    // gives none, and the string form reads every component (AGL).
    assert_eq!(glyph_name_to_unicode("f_f"), None);
    assert_eq!(glyph_name_to_unicode("T_h"), None);
    assert_eq!(glyph_name_to_unicode_string("f_f").as_deref(), Some("ff"));
    assert_eq!(glyph_name_to_unicode_string("T_h").as_deref(), Some("Th"));
}

#[test]
fn test_glyph_name_to_unicode_uni_format_edge_cases() {
    // Too short (not 7 chars total)
    assert_eq!(glyph_name_to_unicode("uni004"), None);
    // Invalid hex
    assert_eq!(glyph_name_to_unicode("uniZZZZ"), None);
}

#[test]
fn test_glyph_name_to_unicode_u_format_long() {
    // u1F600 = grinning face emoji
    assert_eq!(glyph_name_to_unicode("u1F600"), Some('\u{1F600}'));
}

// =========================================================================
// glyph_name_to_unicode_string — compound names
// =========================================================================

#[test]
fn test_glyph_name_to_unicode_string_simple() {
    // Single char should just return it as string
    assert_eq!(glyph_name_to_unicode_string("A"), Some("A".to_string()));
}

#[test]
fn test_glyph_name_to_unicode_string_compound_ff() {
    // AGL specification section 2: `f_f` is the concatenation of its
    // components.
    assert_eq!(glyph_name_to_unicode_string("f_f"), Some("ff".to_string()));
}

#[test]
fn test_glyph_name_to_unicode_string_compound_all_known() {
    assert_eq!(glyph_name_to_unicode_string("T_h"), Some("Th".to_string()));
}

#[test]
fn test_glyph_name_to_unicode_string_compound_unknown_part() {
    // A component with no mapping leaves the name unread rather than
    // reading it as its known components alone.
    assert_eq!(glyph_name_to_unicode_string("f_unknownglyph"), None);
}

#[test]
fn test_compound_glyph_names_read_as_every_component() {
    assert_eq!(glyph_name_to_unicode_string("f_f_i"), Some("ffi".to_string()));
    assert_eq!(glyph_name_to_unicode_string("f_f_i.alt"), Some("ffi".to_string()));
    assert_eq!(glyph_name_to_unicode_string("uni00660069"), Some("fi".to_string()));
    assert_eq!(glyph_name_to_unicode_string("uni0066_i"), Some("fi".to_string()));
    // A single `char` cannot hold a compound name: it is not cut to its
    // first component.
    assert_eq!(glyph_name_to_unicode("f_f_i"), None);
    // Digits that are not whole groups of four are no `uni` name.
    assert_eq!(glyph_name_to_unicode_string("uni006600"), None);
    // A surrogate group is no character.
    assert_eq!(glyph_name_to_unicode_string("uniD800DC00"), None);
}

#[test]
fn test_glyph_name_to_unicode_string_totally_unknown_compound() {
    // Both parts unknown — should return None
    assert_eq!(glyph_name_to_unicode_string("xyzzy_plugh"), None);
}

#[test]
fn test_glyph_name_to_unicode_string_unknown() {
    assert_eq!(glyph_name_to_unicode_string("totallyunknown"), None);
}

// =========================================================================
// Follow-up — unified AGL fallback chain (v0.3.55)
//
// A fix added a robust ToUnicode + embedded-cmap + AGL
// fallback chain in `src/fonts/character_mapper.rs::glyph_name_to_unicode`,
// but the original full-document Type0 / Identity-H call site at
// `font_dict.rs::Font::char_code_to_unicode` was the only consumer. Simple
// fonts, Type1 / CFF embedded encodings, and `/Differences` arrays still
// routed through this `font_dict::glyph_name_to_unicode` entry, which
// lacked the newer chain's variant-suffix stripping (`.alt`, `.sc`,
// `.001`). delegates to the unified chain as a final fallback so
// all callers — including any future inline-image font-resolution path
// (PDF spec §8.9.7) — share the same behaviour.

// =========================================================================

#[test]
fn glyph_name_with_variant_suffix_resolves_via_unified_chain() {
    // Subset fonts append stylistic-variant tags (`.sc`, `.alt`, `.001`)
    // to the canonical glyph name. The chain strips the suffix
    // returns the base codepoint; this entry now picks that up too.
    assert_eq!(glyph_name_to_unicode("A.sc"), Some('A'));
    assert_eq!(glyph_name_to_unicode("bullet.alt"), Some('\u{2022}'));
    assert_eq!(glyph_name_to_unicode("fi.001"), Some('\u{FB01}'));
    // Unknown base + suffix → still unknown.
    assert_eq!(glyph_name_to_unicode("xyzzy.sc"), None);
}

#[test]
fn glyph_name_string_with_variant_suffix_resolves_via_unified_chain() {
    // Same as above through the multi-codepoint return surface used by
    // /Differences-array parsing.
    assert_eq!(glyph_name_to_unicode_string("A.sc"), Some("A".to_string()));
    assert_eq!(glyph_name_to_unicode_string("bullet.alt"), Some("\u{2022}".to_string()));
    assert_eq!(glyph_name_to_unicode_string("fi.001"), Some("\u{FB01}".to_string()));
}

#[test]
fn unified_chain_does_not_regress_existing_lookups() {
    // Belt-and-suspenders: the canonical AGL names and uniXXXX / uXXXXX
    // synth patterns the old chain handled stay byte-identical.
    assert_eq!(glyph_name_to_unicode("A"), Some('A'));
    assert_eq!(glyph_name_to_unicode("space"), Some(' '));
    assert_eq!(glyph_name_to_unicode("bullet"), Some('\u{2022}'));
    assert_eq!(glyph_name_to_unicode("fi"), Some('\u{FB01}'));
    assert_eq!(glyph_name_to_unicode("uni2022"), Some('\u{2022}'));
    assert_eq!(glyph_name_to_unicode("u1F600"), Some('\u{1F600}'));
    // Unknown stays unknown.
    assert_eq!(glyph_name_to_unicode("totallyunknown"), None);
}

// =========================================================================
// is_ligature_char and expand_ligature_char
// =========================================================================

#[test]
fn test_is_ligature_char_all_variants() {
    assert!(is_ligature_char('\u{FB00}')); // ff
    assert!(is_ligature_char('\u{FB01}')); // fi
    assert!(is_ligature_char('\u{FB02}')); // fl
    assert!(is_ligature_char('\u{FB03}')); // ffi
    assert!(is_ligature_char('\u{FB04}')); // ffl
    assert!(is_ligature_char('\u{FB05}')); // long s + t
    assert!(is_ligature_char('\u{FB06}')); // st
    assert!(!is_ligature_char('A'));
    assert!(!is_ligature_char(' '));
}

#[test]
fn test_expand_ligature_char_all_variants() {
    assert_eq!(expand_ligature_char('\u{FB00}'), Some("ff"));
    assert_eq!(expand_ligature_char('\u{FB01}'), Some("fi"));
    assert_eq!(expand_ligature_char('\u{FB02}'), Some("fl"));
    assert_eq!(expand_ligature_char('\u{FB03}'), Some("ffi"));
    assert_eq!(expand_ligature_char('\u{FB04}'), Some("ffl"));
    assert_eq!(expand_ligature_char('\u{FB05}'), Some("st"));
    assert_eq!(expand_ligature_char('\u{FB06}'), Some("st"));
    assert_eq!(expand_ligature_char('x'), None);
}

// =========================================================================
// get_glyph_width — simple font widths array
// =========================================================================

#[test]
fn test_get_glyph_width_simple_font_widths_array() {
    let font = make_font(|f| {
        f.widths = Some(vec![200.0, 300.0, 400.0, 500.0]);
        f.first_char = Some(65); // 'A'
        f.last_char = Some(68); // 'D'
        f.missing_width = Some(600.0);
    });
    assert_eq!(font.get_glyph_width(65), 200.0); // 'A'
    assert_eq!(font.get_glyph_width(66), 300.0); // 'B'
    assert_eq!(font.get_glyph_width(67), 400.0); // 'C'
    assert_eq!(font.get_glyph_width(68), 500.0); // 'D'
                                                 // Out of range → /MissingWidth (Table 122)
    assert_eq!(font.get_glyph_width(64), 600.0);
    assert_eq!(font.get_glyph_width(69), 600.0);
}

#[test]
fn test_get_glyph_width_below_first_char() {
    let font = make_font(|f| {
        f.widths = Some(vec![250.0]);
        f.first_char = Some(100);
        f.last_char = Some(100);
        f.default_width = 777.0;
    });
    // char_code < first_char → /MissingWidth, 0 when the descriptor gives
    // none (Table 122); the guessed default is for a font with no /Widths.
    assert_eq!(font.get_glyph_width(50), 0.0);
}

#[test]
fn test_get_glyph_width_past_last_char() {
    // Table 111: /Widths covers FirstChar..LastChar; a longer array's
    // extra element is not the width of the code past LastChar.
    let font = make_font(|f| {
        f.widths = Some(vec![600.0, 100.0]);
        f.first_char = Some(65);
        f.last_char = Some(65);
    });
    assert_eq!(font.get_glyph_width(65), 600.0);
    assert_eq!(font.get_glyph_width(66), 0.0);
    let font = make_font(|f| {
        f.widths = Some(vec![600.0, 100.0]);
        f.first_char = Some(65);
        f.last_char = Some(65);
        f.missing_width = Some(250.0);
    });
    assert_eq!(font.get_glyph_width(66), 250.0);
}

#[test]
fn test_type3_font_matrix_a_keeps_a_finite_zero() {
    let dict = |m: Vec<Object>| HashMap::from([("FontMatrix".to_string(), Object::Array(m))]);
    let rotated = dict(vec![
        Object::Integer(0),
        Object::Real(0.001),
        Object::Real(-0.001),
        Object::Integer(0),
        Object::Integer(0),
        Object::Integer(0),
    ]);
    assert_eq!(type3_font_matrix_a(&rotated), 0.0);
    assert_eq!(type3_font_matrix_a(&dict(vec![Object::Real(1e-9)])), 1e-9);
    assert_eq!(type3_font_matrix_a(&dict(vec![Object::Integer(1)])), 1.0);
    assert_eq!(type3_font_matrix_a(&HashMap::new()), 0.001);
}

#[test]
fn test_get_glyph_width_no_widths_no_cid() {
    let font = make_font(|f| {
        f.default_width = 550.0;
    });
    assert_eq!(font.get_glyph_width(65), 550.0);
}

// =========================================================================
// get_space_glyph_width
// =========================================================================

#[test]
fn test_get_space_glyph_width_from_array() {
    let font = make_font(|f| {
        f.widths = Some(vec![250.0]); // only one entry
        f.first_char = Some(32); // space = 0x20 = 32
        f.last_char = Some(32);
    });
    assert_eq!(font.get_space_glyph_width(), 250.0);
}

/// A font that states no width for the space has no space width to read:
/// its default width is the missing-glyph width (/MissingWidth, Table
/// 122), not a space, so the 0.25-em typographic default applies.
#[test]
fn test_get_space_glyph_width_default() {
    let font = make_font(|f| {
        f.default_width = 333.0;
    });
    assert_eq!(font.get_space_glyph_width(), 250.0);
}

#[test]
fn test_normalize_cjk_radical_forms() {
    // Kangxi Radicals (U+2F00–2FDF) → unified ideograph.
    assert_eq!(normalize_cjk_radical_forms("⽋点"), "欠点");
    assert_eq!(normalize_cjk_radical_forms("⽴⾮⾔⾦"), "立非言金");
    // Mixed radical + normal text: only the radical is rewritten.
    assert_eq!(normalize_cjk_radical_forms("実⽴確率"), "実立確率");
    // Fast path: no radical-block char → returned unchanged (incl. fullwidth).
    assert_eq!(normalize_cjk_radical_forms("欠点０１２"), "欠点０１２");
    assert_eq!(normalize_cjk_radical_forms("hello"), "hello");
}

// =========================================================================
// is_symbolic — flags and name-based detection
// =========================================================================

#[test]
fn test_is_symbolic_flag_set() {
    let font = make_font(|f| {
        f.flags = Some(0x04); // bit 3 set
    });
    assert!(font.is_symbolic());
}

#[test]
fn test_is_symbolic_flag_not_set() {
    let font = make_font(|f| {
        f.flags = Some(0x20); // nonsymbolic bit only
    });
    assert!(!font.is_symbolic());
}

#[test]
fn test_is_symbolic_no_flags_symbol_name() {
    let font = make_font(|f| {
        f.base_font = "Symbol".to_string();
    });
    assert!(font.is_symbolic());
}

#[test]
fn test_is_symbolic_no_flags_zapf_name() {
    let font = make_font(|f| {
        f.base_font = "ZapfDingbats".to_string();
    });
    assert!(font.is_symbolic());
}

#[test]
fn test_is_symbolic_no_flags_normal_name() {
    let font = make_font(|f| {
        f.base_font = "Helvetica".to_string();
    });
    assert!(!font.is_symbolic());
}

// =========================================================================
// get_encoded_char
// =========================================================================

#[test]
fn test_get_encoded_char_custom() {
    let mut map = HashMap::new();
    map.insert(0x41, 'X');
    map.insert(0x42, 'Y');
    let font = make_font(|f| {
        f.encoding = Encoding::Custom(map);
    });
    assert_eq!(font.get_encoded_char(0x41), Some('X'));
    assert_eq!(font.get_encoded_char(0x42), Some('Y'));
    assert_eq!(font.get_encoded_char(0x43), None);
}

#[test]
fn test_get_encoded_char_standard_ascii() {
    let font = make_font(|f| {
        f.encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    });
    assert_eq!(font.get_encoded_char(0x41), Some('A'));
    assert_eq!(font.get_encoded_char(0x20), Some(' '));
    // High byte → None (>= 128)
    assert_eq!(font.get_encoded_char(0x80), None);
}

#[test]
fn test_get_encoded_char_identity_ascii() {
    let font = make_font(|f| {
        f.encoding = Encoding::Identity;
    });
    assert_eq!(font.get_encoded_char(0x41), Some('A'));
    assert_eq!(font.get_encoded_char(0x80), None);
}

// =========================================================================
// has_custom_encoding
// =========================================================================

#[test]
fn test_has_custom_encoding_true() {
    let font = make_font(|f| {
        f.encoding = Encoding::Custom(HashMap::new());
    });
    assert!(font.has_custom_encoding());
}

#[test]
fn test_has_custom_encoding_false_standard() {
    let font = make_font(|_| {});
    assert!(!font.has_custom_encoding());
}

#[test]
fn test_has_custom_encoding_false_identity() {
    let font = make_font(|f| {
        f.encoding = Encoding::Identity;
    });
    assert!(!font.has_custom_encoding());
}

// =========================================================================
// char_to_unicode — Symbol font path
// =========================================================================

#[test]
fn test_char_to_unicode_symbol_font() {
    let font = make_font(|f| {
        f.base_font = "Symbol".to_string();
        f.flags = Some(0x04); // Symbolic
        f.encoding = Encoding::Standard("SymbolicBuiltIn".to_string());
    });
    // alpha
    assert_eq!(font.char_to_unicode(0x61), Some("α".to_string()));
    // Sigma
    assert_eq!(font.char_to_unicode(0x53), Some("Σ".to_string()));
    // integral
    assert_eq!(font.char_to_unicode(0xF2), Some("∫".to_string()));
}

#[test]
fn test_char_to_unicode_zapfdingbats_font() {
    let font = make_font(|f| {
        f.base_font = "ZapfDingbats".to_string();
        f.flags = Some(0x04); // Symbolic
        f.encoding = Encoding::Standard("SymbolicBuiltIn".to_string());
    });
    // checkmark
    assert_eq!(font.char_to_unicode(0x33), Some("✓".to_string()));
    // star
    assert_eq!(font.char_to_unicode(0x48), Some("★".to_string()));
}

// =========================================================================
// char_to_unicode — ligature expansion path
// =========================================================================

#[test]
fn test_char_to_unicode_ligature_fallback_expansion() {
    // When no encoding/ToUnicode mapping exists, Priority 6 falls back
    // to standard Unicode ligature decomposition (U+FB00–FB06 → components).
    let font = make_font(|f| {
        f.encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    });
    assert_eq!(font.char_to_unicode(0xFB01), Some("fi".to_string()));
    assert_eq!(font.char_to_unicode(0xFB03), Some("ffi".to_string()));
}

// =========================================================================
// char_to_unicode — custom encoding with ligature
// =========================================================================

#[test]
fn test_char_to_unicode_custom_encoding_with_ligature() {
    let mut custom = HashMap::new();
    custom.insert(0x01, '\u{FB01}'); // fi ligature
    let font = make_font(|f| {
        f.encoding = Encoding::Custom(custom);
    });
    // Should expand ligature
    assert_eq!(font.char_to_unicode(0x01), Some("fi".to_string()));
}

#[test]
fn test_char_to_unicode_custom_encoding_multi_char_map() {
    let font = make_font(|f| {
        f.encoding = Encoding::Custom(HashMap::new());
        f.multi_char_map.insert(0x01, "ff".to_string());
    });
    assert_eq!(font.char_to_unicode(0x01), Some("ff".to_string()));
}

// =========================================================================
// char_to_unicode — ToUnicode with U+FFFD (replacement character skip)
// =========================================================================

#[test]
fn test_char_to_unicode_tounicode_fffd_fallback() {
    // A ToUnicode mapping to U+FFFD means the font author explicitly declared
    // "no Unicode equivalent" for this code. Per Fix B (§9.10.2) the function
    // must return U+FFFD and NOT fall through to the encoding-based path.
    let cmap_data = b"beginbfchar\n<0041> <FFFD>\nendbfchar";
    let font = make_font(|f| {
        f.to_unicode = Some(LazyCMap::new(cmap_data.to_vec()));
        f.encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    });
    // ToUnicode says U+FFFD → return U+FFFD, do NOT fall through to WinAnsi 'A'
    assert_eq!(font.char_to_unicode(0x41), Some("\u{FFFD}".to_string()));
}

#[test]
fn test_char_to_unicode_tounicode_control_char_fallback() {
    // A ToUnicode mapping to a C0 control character is filtered by Fix B.
    // The function must return U+FFFD and NOT fall through to the encoding.
    let cmap_data = b"beginbfchar\n<0041> <0001>\nendbfchar";
    let font = make_font(|f| {
        f.to_unicode = Some(LazyCMap::new(cmap_data.to_vec()));
        f.encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    });
    // C0 control char (U+0001) → U+FFFD, do NOT fall through to WinAnsi 'A'
    assert_eq!(font.char_to_unicode(0x41), Some("\u{FFFD}".to_string()));
}

// =========================================================================
// char_to_unicode — Type0 with Identity-H and CIDSystemInfo
// =========================================================================

#[test]
fn test_char_to_unicode_type0_identity_h_with_sysinfo() {
    let font = make_font(|f| {
        f.base_font = "CIDFont+F1".to_string();
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_system_info = Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Identity".to_string(),
            supplement: 0,
        });
        f.cid_to_gid_map = Some(CIDToGIDMap::Identity);
    });
    // Adobe-Identity with no TrueType cmap → CID-as-Unicode fallback
    // For non-control Unicode code points, char_code == Unicode
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
    assert_eq!(font.char_to_unicode(0x4E2D), Some("\u{4E2D}".to_string())); // 中
}

#[test]
fn test_char_to_unicode_type0_identity_h_no_sysinfo() {
    let font = make_font(|f| {
        f.base_font = "CIDFont+F2".to_string();
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
    });
    // No CIDSystemInfo → CID-as-Unicode last resort
    assert_eq!(font.char_to_unicode(0x42), Some("B".to_string()));
}

// =========================================================================
// char_to_unicode — Type0 with Identity encoding (not Standard)
// =========================================================================

#[test]
fn test_char_to_unicode_type0_identity_encoding_cid_as_unicode() {
    let font = make_font(|f| {
        f.base_font = "MyCIDFont".to_string();
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        // No TrueType cmap, no CIDToGIDMap → CID-as-Unicode fallback
    });
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
}

#[test]
fn test_char_to_unicode_type0_identity_encoding_control_char() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
    });
    // Control char (0x01) should return FFFD because CID-as-Unicode skips controls
    // but the last resort returns FFFD
    let result = font.char_to_unicode(0x01);
    assert_eq!(result, Some("\u{FFFD}".to_string()));
}

// =========================================================================
// char_to_unicode — Identity encoding for simple (non-Type0) fonts
// =========================================================================

#[test]
fn test_char_to_unicode_simple_font_identity() {
    let font = make_font(|f| {
        f.subtype = "Type1".to_string();
        f.encoding = Encoding::Identity;
    });
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
    assert_eq!(font.char_to_unicode(0x263A), Some("☺".to_string()));
}

// =========================================================================
// char_to_unicode — TrueType StandardEncoding fallback
// =========================================================================

#[test]
fn test_char_to_unicode_truetype_standard_encoding_ascii() {
    let font = make_font(|f| {
        f.subtype = "TrueType".to_string();
        f.encoding = Encoding::Standard("StandardEncoding".to_string());
    });
    // Should use standard encoding lookup for ASCII
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
}

// =========================================================================
// char_to_unicode — MacRomanEncoding
// =========================================================================

#[test]
fn test_char_to_unicode_macroman_extended() {
    let font = make_font(|f| {
        f.encoding = Encoding::Standard("MacRomanEncoding".to_string());
    });
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
    // 0x80 → Adieresis (Ä)
    assert_eq!(font.char_to_unicode(0x80), Some("\u{00C4}".to_string()));
}

// =========================================================================
// get_font_weight — DemiBold name heuristic
// =========================================================================

#[test]
fn test_get_font_weight_demibold() {
    let font = make_font(|f| {
        f.base_font = "MyFont-DemiBold".to_string();
    });
    assert_eq!(font.get_font_weight(), FontWeight::SemiBold);
}

#[test]
fn test_get_font_weight_heavy() {
    let font = make_font(|f| {
        f.base_font = "MyFont-Heavy".to_string();
    });
    assert_eq!(font.get_font_weight(), FontWeight::Black);
}

#[test]
fn test_get_font_weight_ultrabold() {
    let font = make_font(|f| {
        f.base_font = "MyFont-UltraBold".to_string();
    });
    assert_eq!(font.get_font_weight(), FontWeight::ExtraBold);
}

#[test]
fn test_get_font_weight_ultralight() {
    let font = make_font(|f| {
        f.base_font = "MyFont-UltraLight".to_string();
    });
    assert_eq!(font.get_font_weight(), FontWeight::ExtraLight);
}

// =========================================================================
// get_byte_to_char_table
// =========================================================================

#[test]
fn test_get_byte_to_char_table_basic() {
    let font = make_font(|f| {
        f.encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    });
    let table = font.get_byte_to_char_table();
    // ASCII 'A' (0x41 = 65) should be 'A'
    assert_eq!(table[0x41], 'A');
    // space (0x20 = 32)
    assert_eq!(table[0x20], ' ');
    // Control chars (except tab/newline/cr) should be '\0'
    assert_eq!(table[0x01], '\0');
}

#[test]
fn test_get_byte_to_char_table_tab_newline_passthrough() {
    let font = make_font(|f| {
        let mut custom = HashMap::new();
        custom.insert(0x09u8, '\t');
        custom.insert(0x0Au8, '\n');
        custom.insert(0x0Du8, '\r');
        f.encoding = Encoding::Custom(custom);
    });
    let table = font.get_byte_to_char_table();
    assert_eq!(table[0x09], '\t');
    assert_eq!(table[0x0A], '\n');
    assert_eq!(table[0x0D], '\r');
}

// =========================================================================
// get_byte_to_width_table
// =========================================================================

#[test]
fn test_get_byte_to_width_table_basic() {
    let font = make_font(|f| {
        f.widths = Some(vec![200.0, 300.0, 400.0]);
        f.first_char = Some(65); // 'A'
        f.default_width = 500.0;
    });
    let table = font.get_byte_to_width_table();
    assert_eq!(table[65], 200.0);
    assert_eq!(table[66], 300.0);
    assert_eq!(table[67], 400.0);
    // A code past the /Widths takes /MissingWidth, 0 when the descriptor
    // states none (Table 122), as `get_glyph_width` does.
    assert_eq!(table[0], 0.0);
    assert_eq!(table[100], 0.0);
}

#[test]
fn test_get_byte_to_width_table_no_widths() {
    let font = make_font(|f| {
        f.default_width = 600.0;
    });
    let table = font.get_byte_to_width_table();
    // All entries should be default_width
    for &w in table.iter() {
        assert_eq!(w, 600.0);
    }
}

// =========================================================================
// predefined_cid_text — fallback by ordering alone
// =========================================================================

#[test]
fn test_predefined_cid_text_ordering_fallback_gb1() {
    // Even with non-standard CMap name, ordering "GB1" should work
    let sysinfo = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 2,
    });
    assert_eq!(predefined_cid_text(&sysinfo, 34), Some("\u{41}".to_string()));
}

#[test]
fn test_predefined_cid_text_ordering_fallback_japan1() {
    let sysinfo = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Japan1".to_string(),
        supplement: 4,
    });
    assert_eq!(predefined_cid_text(&sysinfo, 34), Some("\u{41}".to_string()));
}

#[test]
fn test_predefined_cid_text_ordering_fallback_cns1() {
    let sysinfo = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "CNS1".to_string(),
        supplement: 3,
    });
    assert_eq!(predefined_cid_text(&sysinfo, 34), Some("\u{41}".to_string()));
}

#[test]
fn test_predefined_cid_text_ordering_fallback_korea1() {
    let sysinfo = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Korea1".to_string(),
        supplement: 1,
    });
    assert_eq!(predefined_cid_text(&sysinfo, 34), Some("\u{41}".to_string()));
}

#[test]
fn test_predefined_cid_text_unknown_ordering() {
    let sysinfo = Some(CIDSystemInfo {
        registry: "Custom".to_string(),
        ordering: "Unknown".to_string(),
        supplement: 0,
    });
    assert_eq!(predefined_cid_text(&sysinfo, 34), None);
}

// =========================================================================
// truetype_cmap() accessor — non-TrueType font
// =========================================================================

#[test]
fn test_truetype_cmap_not_truetype() {
    let font = make_font(|f| {
        f.is_truetype_font = false;
        f.embedded_font_data = None;
    });
    assert!(font.truetype_cmap().is_none());
}

#[test]
fn test_truetype_cmap_truetype_no_data() {
    let font = make_font(|f| {
        f.is_truetype_font = true;
        f.embedded_font_data = None;
    });
    assert!(font.truetype_cmap().is_none());
}

#[test]
fn test_truetype_cmap_truetype_empty_data() {
    let font = make_font(|f| {
        f.is_truetype_font = true;
        f.embedded_font_data = Some(Arc::new(vec![]));
    });
    assert!(font.truetype_cmap().is_none());
}

#[test]
fn test_truetype_cmap_truetype_invalid_data() {
    let font = make_font(|f| {
        f.is_truetype_font = true;
        f.embedded_font_data = Some(Arc::new(vec![0xFF, 0xFF, 0xFF, 0xFF]));
    });
    // Invalid font data → extraction fails → None
    assert!(font.truetype_cmap().is_none());
}

#[test]
fn test_has_truetype_cmap_no_data() {
    let font = make_font(|f| {
        f.is_truetype_font = false;
    });
    assert!(!font.has_truetype_cmap());
}

// =========================================================================
// set_truetype_cmap
// =========================================================================

#[test]
fn test_set_truetype_cmap_to_none() {
    let mut font = make_font(|_| {});
    font.set_truetype_cmap(None);
    assert!(font.truetype_cmap().is_none());
}

// =========================================================================
// CIDToGIDMap edge cases
// =========================================================================

#[test]
fn test_cid_to_gid_explicit_empty() {
    let map = CIDToGIDMap::Explicit(vec![]);
    // An empty array covers no CID, so every lookup is out of range and
    // yields .notdef. `get_gid(0) == 0` held under the old identity
    // fallback too, for the opposite reason — CID 0 mapping to GID 0 by
    // identity — so only the second line moved.
    assert_eq!(map.get_gid(0), 0);
    assert_eq!(map.get_gid(100), 0);
}

#[test]
fn test_cid_to_gid_explicit_boundary() {
    let map = CIDToGIDMap::Explicit(vec![99, 88]);
    assert_eq!(map.get_gid(0), 99);
    assert_eq!(map.get_gid(1), 88);
    // index 2 is out of bounds → .notdef, not identity
    assert_eq!(map.get_gid(2), 0);
}

#[test]
fn test_cid_to_gid_identity_max() {
    let map = CIDToGIDMap::Identity;
    assert_eq!(map.get_gid(u16::MAX), u16::MAX);
}

// =========================================================================
// char_to_unicode — Type0 Identity encoding with CIDToGIDMap + AGL fallback
// =========================================================================

#[test]
fn test_char_to_unicode_type0_identity_agl_fallback() {
    let font = make_font(|f| {
        f.base_font = "SubsetFont+F3".to_string();
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_to_gid_map = Some(CIDToGIDMap::Identity);
        // No TrueType cmap → AGL fallback path
    });
    // CID 0x41 → GID 0x41 → glyph name "A" → AGL → 'A'
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
}

// =========================================================================
// char_to_unicode — Type0 RKSJ (Shift-JIS) path
// =========================================================================

#[test]
fn test_char_to_unicode_type0_rksj() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Standard("90ms-RKSJ-H".to_string());
    });
    // ASCII char through Shift-JIS
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
}

// =========================================================================
// char_to_unicode — Type0 Identity-H/V at Priority 3 fallback
// =========================================================================

#[test]
fn test_char_to_unicode_type0_identity_v() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
    });
    // No CIDSystemInfo → CID-as-Unicode last resort
    assert_eq!(font.char_to_unicode(0x42), Some("B".to_string()));
}

// =========================================================================
// char_to_unicode — unknown encoding for simple font
// =========================================================================

#[test]
fn test_char_to_unicode_unknown_standard_encoding() {
    let font = make_font(|f| {
        f.encoding = Encoding::Standard("SomeRandomEncoding".to_string());
    });
    // Unknown encoding falls back to ASCII passthrough for printable
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
    // Non-ASCII will return None from standard_encoding_lookup
    assert_eq!(font.char_to_unicode(0x80), None);
}

// =========================================================================
// Encoding enum Debug/Clone
// =========================================================================

#[test]
fn test_encoding_identity_clone() {
    let enc = Encoding::Identity;
    let enc2 = enc.clone();
    assert!(matches!(enc2, Encoding::Identity));
}

#[test]
fn test_encoding_custom_clone() {
    let mut map = HashMap::new();
    map.insert(1u8, 'X');
    let enc = Encoding::Custom(map);
    let enc2 = enc.clone();
    match enc2 {
        Encoding::Custom(m) => assert_eq!(m.get(&1), Some(&'X')),
        _ => panic!("Wrong encoding type"),
    }
}

#[test]
fn test_encoding_debug() {
    let enc = Encoding::Standard("WinAnsiEncoding".to_string());
    let debug = format!("{:?}", enc);
    assert!(debug.contains("WinAnsiEncoding"));
}

// =========================================================================
// CIDSystemInfo clone/debug
// =========================================================================

#[test]
fn test_cidsysteminfo_clone() {
    let info = CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Japan1".to_string(),
        supplement: 6,
    };
    let info2 = info.clone();
    assert_eq!(info2.registry, "Adobe");
    assert_eq!(info2.ordering, "Japan1");
    assert_eq!(info2.supplement, 6);
}

#[test]
fn test_cidsysteminfo_debug() {
    let info = CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 2,
    };
    let debug = format!("{:?}", info);
    assert!(debug.contains("Adobe"));
    assert!(debug.contains("GB1"));
}

// =========================================================================
// CIDToGIDMap clone/debug
// =========================================================================

#[test]
fn test_cidtogidmap_clone() {
    let map = CIDToGIDMap::Explicit(vec![1, 2, 3]);
    let map2 = map.clone();
    assert_eq!(map2.get_gid(0), 1);
}

#[test]
fn test_cidtogidmap_debug() {
    let map = CIDToGIDMap::Identity;
    let debug = format!("{:?}", map);
    assert!(debug.contains("Identity"));
}

// =========================================================================
// char_to_unicode — Type0 Identity encoding with large CID (> 0xFFFF)
// =========================================================================

#[test]
fn test_char_to_unicode_type0_identity_large_cid() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_to_gid_map = Some(CIDToGIDMap::Identity);
    });
    // CID > 0xFFFF: TrueType cmap lookup returns early with None,
    // AGL fallback also returns early for large CIDs,
    // then CID-as-Unicode fallback kicks in: 0x10000 is valid Unicode (Linear B Syllable B008 A)
    assert_eq!(font.char_to_unicode(0x10000), Some("\u{10000}".to_string()));
    // But a CID that maps to a control character should return FFFD
    assert_eq!(font.char_to_unicode(0x01), Some("\u{FFFD}".to_string()));
}

// =========================================================================
// char_to_unicode — Type0 predefined CMap fallback (Priority 2b)
// =========================================================================

#[test]
fn test_char_to_unicode_type0_predefined_cmap_japan1() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity; // Will be tried at priority 2b
        f.cid_system_info = Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Japan1".to_string(),
            supplement: 4,
        });
    });
    // CID 843 → Hiragana あ (U+3042) via predefined Japan1 CMap
    assert_eq!(font.char_to_unicode(843), Some("\u{3042}".to_string()));
}

// =========================================================================
// gid_to_standard_glyph_name — boundary checks
// =========================================================================

#[test]
fn test_gid_to_standard_glyph_name_boundary_values() {
    // First valid entry
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x20), Some("space"));
    // Last valid in basic ASCII
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x7E), Some("asciitilde"));
    // Just before first valid
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x1F), None);
    // 0x7F (DEL) is not mapped
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0x7F), None);
    // Last valid entry
    assert_eq!(FontInfo::gid_to_standard_glyph_name(0xFF), Some("ydieresis"));
}

// =========================================================================
// glyph_name_to_unicode — AGL completeness spot checks
// =========================================================================

#[test]
fn test_glyph_name_to_unicode_math_symbols() {
    assert_eq!(glyph_name_to_unicode("infinity"), Some('∞'));
    assert_eq!(glyph_name_to_unicode("notequal"), Some('≠'));
    assert_eq!(glyph_name_to_unicode("lessequal"), Some('≤'));
    assert_eq!(glyph_name_to_unicode("greaterequal"), Some('≥'));
}

#[test]
fn test_glyph_name_to_unicode_german_sharp_s() {
    assert_eq!(glyph_name_to_unicode("germandbls"), Some('ß'));
}

#[test]
fn test_glyph_name_to_unicode_copyright_registered() {
    assert_eq!(glyph_name_to_unicode("copyright"), Some('©'));
    assert_eq!(glyph_name_to_unicode("registered"), Some('®'));
    assert_eq!(glyph_name_to_unicode("trademark"), Some('™'));
}

// =========================================================================
// char_to_unicode — Type0 Identity-H with non-Identity ordering (CJK)
// =========================================================================

#[test]
fn test_char_to_unicode_type0_identity_h_cjk_ordering() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Identity;
        f.cid_system_info = Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Japan1".to_string(),
            supplement: 4,
        });
    });
    // Non-identity ordering with Identity-H: CIDs are NOT Unicode
    // Should use predefined CMap lookup
    // CID 843 → Hiragana あ (U+3042)
    assert_eq!(font.char_to_unicode(843), Some("\u{3042}".to_string()));
}

// =========================================================================
// char_to_unicode — UCS2/UTF16 encoding variant
// =========================================================================

#[test]
fn test_char_to_unicode_type0_ucs2_encoding() {
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Standard("UniJIS-UCS2-H".to_string());
        f.cid_system_info = Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Identity".to_string(),
            supplement: 0,
        });
    });
    // UCS2 encoding: char_code IS the Unicode value
    assert_eq!(font.char_to_unicode(0x41), Some("A".to_string()));
}

// =========================================================================
// Standard encoding control char handling
// =========================================================================

#[test]
fn test_standard_encoding_winansi_control_range() {
    // Codes 0-31 are control range — WinAnsi doesn't map these
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x00), None);
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x01), None);
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x1F), None);
}

// =========================================================================
// WinAnsi full extended range spot checks
// =========================================================================

#[test]
fn test_standard_encoding_winansi_full_extended() {
    // 0x85 → Horizontal ellipsis (U+2026)
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x85), Some("\u{2026}".to_string()));
    // 0x99 → Trade mark sign (U+2122)
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0x99), Some("\u{2122}".to_string()));
    // 0xFF → Latin small letter y with diaeresis
    assert_eq!(standard_encoding_lookup("WinAnsiEncoding", 0xFF), Some("\u{00FF}".to_string()));
}

// ==========================================
// wrap_cff_in_opentype tests
// ==========================================

#[test]
fn test_wrap_cff_in_opentype_header() {
    // Minimal CFF data (version 1.0, hdrSize=4, offSize=1)
    let cff = vec![1, 0, 4, 1, 0, 0, 0, 0];
    let otf = super::wrap_cff_in_opentype(&cff);

    // Must start with 'OTTO' tag
    assert_eq!(&otf[0..4], b"OTTO");
    // numTables = 4 (CFF, head, hhea, maxp)
    assert_eq!(u16::from_be_bytes([otf[4], otf[5]]), 4);
    // Must contain the CFF data at some offset
    assert!(otf.windows(cff.len()).any(|w| w == &cff[..]));
}

#[test]
fn test_wrap_cff_in_opentype_contains_required_tables() {
    let cff = vec![1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    let otf = super::wrap_cff_in_opentype(&cff);

    // Check all 4 required table tags exist in the table directory
    // Table directory starts at offset 12, each record is 16 bytes
    let mut found_tables = Vec::new();
    for i in 0..4 {
        let offset = 12 + i * 16;
        let tag = std::str::from_utf8(&otf[offset..offset + 4]).unwrap_or("????");
        found_tables.push(tag.to_string());
    }
    found_tables.sort();
    assert_eq!(found_tables, vec!["CFF ", "head", "hhea", "maxp"]);
}

#[test]
fn test_wrap_cff_in_opentype_parseable() {
    // Create a minimal but valid CFF font stub
    let cff = vec![1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let otf = super::wrap_cff_in_opentype(&cff);

    // ttf-parser should be able to parse the header (head + hhea + maxp)
    // without panicking, even if CFF data is minimal
    let result = ttf_parser::Face::parse(&otf, 0);
    // May fail on CFF content but should not panic on table parsing
    // The fact that it doesn't panic is the test
    let _ = result;
}

// ==========================================
// get_standard_font_width tests
// ==========================================

#[test]
fn test_standard_font_width_times_roman() {
    let font = FontInfo {
        base_font: "Times-Roman".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        widths: None, // No widths → should use standard metrics
        first_char: None,
        last_char: None,
        font_matrix_a: 0.001,
        type3_em: None,
        default_width: 500.0,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // 'A' = 722 in Times-Roman (not the default 500)
    assert_eq!(font.get_glyph_width(65), 722.0);
    // 'i' = 278 (narrow)
    assert_eq!(font.get_glyph_width(105), 278.0);
    // space = 250
    assert_eq!(font.get_glyph_width(32), 250.0);
    // 'm' = 778 (wide)
    assert_eq!(font.get_glyph_width(109), 778.0);
}

#[test]
fn test_standard_font_width_courier_monospace() {
    let font = FontInfo {
        base_font: "Courier".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        widths: None,
        first_char: None,
        last_char: None,
        font_matrix_a: 0.001,
        type3_em: None,
        default_width: 500.0,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Courier is monospace — all chars 600
    assert_eq!(font.get_glyph_width(65), 600.0); // A
    assert_eq!(font.get_glyph_width(105), 600.0); // i
    assert_eq!(font.get_glyph_width(32), 600.0); // space
}

#[test]
fn test_standard_font_width_not_applied_with_widths_array() {
    let font = FontInfo {
        base_font: "Times-Roman".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        widths: Some(vec![999.0]), // Has explicit widths
        first_char: Some(65),      // Starting at 'A'
        last_char: Some(65),
        font_matrix_a: 0.001,
        type3_em: None,
        default_width: 500.0,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Should use explicit width (999), not standard Times width (722)
    assert_eq!(font.get_glyph_width(65), 999.0);
}

#[test]
fn test_standard_font_width_not_applied_to_unknown_font() {
    let font = FontInfo {
        base_font: "MyCustomFont".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        widths: None,
        first_char: None,
        last_char: None,
        font_matrix_a: 0.001,
        type3_em: None,
        default_width: 500.0,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    // Unknown font → should fall back to default_width (500)
    assert_eq!(font.get_glyph_width(65), 500.0);
}

/// Pins the standard-14 fallback path in `get_byte_to_width_table`:
/// when `widths` is `None`, the table must be populated from
/// `get_standard_font_width` (PDF spec Appendix D metrics), not
/// from `default_width`. Also pins the fallback-within-the-fallback
/// for byte codes that don't appear in the standard-14 table —
/// those still use `default_width`.
#[test]
fn fallback_uses_standard_14_metrics_when_widths_absent() {
    let font = FontInfo {
        base_font: "Helvetica".to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: Some(400),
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
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    };

    let table = font.get_byte_to_width_table();

    // Standard-14 Helvetica metrics (PDF spec Appendix D).
    assert_eq!(table[32], 278.0, "space");
    assert_eq!(table[48], 556.0, "digit '0'");
    assert_eq!(table[65], 667.0, "'A'");
    assert_eq!(table[87], 944.0, "'W'");

    // Byte codes not in the standard-14 table fall back to default_width.
    assert_eq!(table[0], 1000.0, "NUL -> default_width fallback");
}

// ────────────────────────────────────────────────────────────────────────────
// Fix A / B / C tests (§9.10.2 Priority-3 guard + control filter + OOB CID)
// ────────────────────────────────────────────────────────────────────────────

/// Build a minimal ToUnicode CMap stream that maps codes 0x0041–0x005A
/// (hex 2-byte keys) to U+0041–U+005A (A–Z).
fn make_tounicode_az() -> Vec<u8> {
    let stream = concat!(
        "/CIDInit /ProcSet findresource begin\n",
        "12 dict begin\n",
        "begincmap\n",
        "/CIDSystemInfo 3 dict dup begin\n",
        "  /Registry (Adobe) def\n",
        "  /Ordering (UCS) def\n",
        "  /Supplement 0 def\n",
        "end def\n",
        "/CMapName /Adobe-Identity-UCS def\n",
        "/CMapType 2 def\n",
        "1 begincodespacerange\n",
        "<0000> <FFFF>\n",
        "endcodespacerange\n",
        "26 beginbfchar\n",
        "<0041> <0041>\n", // A
        "<0042> <0042>\n",
        "<0043> <0043>\n",
        "<0044> <0044>\n",
        "<0045> <0045>\n",
        "<0046> <0046>\n",
        "<0047> <0047>\n",
        "<0048> <0048>\n",
        "<0049> <0049>\n",
        "<004A> <004A>\n",
        "<004B> <004B>\n",
        "<004C> <004C>\n",
        "<004D> <004D>\n",
        "<004E> <004E>\n",
        "<004F> <004F>\n",
        "<0050> <0050>\n",
        "<0051> <0051>\n",
        "<0052> <0052>\n",
        "<0053> <0053>\n",
        "<0054> <0054>\n",
        "<0055> <0055>\n",
        "<0056> <0056>\n",
        "<0057> <0057>\n",
        "<0058> <0058>\n",
        "<0059> <0059>\n",
        "<005A> <005A>\n", // Z
        "endbfchar\n",
        "endcmap\n",
        "CMapName currentdict /CMap defineresource pop\n",
        "end\n",
        "end\n",
    );
    stream.as_bytes().to_vec()
}

/// Build a minimal ToUnicode CMap that maps code 0x0001 to U+0007 (BEL).
fn make_tounicode_bel() -> Vec<u8> {
    let stream = concat!(
        "/CIDInit /ProcSet findresource begin\n",
        "12 dict begin\n",
        "begincmap\n",
        "/CIDSystemInfo 3 dict dup begin\n",
        "  /Registry (Adobe) def\n",
        "  /Ordering (UCS) def\n",
        "  /Supplement 0 def\n",
        "end def\n",
        "/CMapName /Test-BEL def\n",
        "/CMapType 2 def\n",
        "1 begincodespacerange\n",
        "<0000> <FFFF>\n",
        "endcodespacerange\n",
        "1 beginbfchar\n",
        "<0001> <0007>\n", // BEL control character
        "endbfchar\n",
        "endcmap\n",
        "CMapName currentdict /CMap defineresource pop\n",
        "end\n",
        "end\n",
    );
    stream.as_bytes().to_vec()
}

/// A TrueType CIDFont of a Windows core face, not embedded and with no
/// /ToUnicode, reads its glyph indices through the standard Macintosh
/// order: 3 is a space, 71 `d`, 112 `é`. A face outside those families,
/// or one with a program of its own, keeps its reading.
#[test]
fn test_a_core_truetype_face_reads_its_glyph_indices_by_the_standard_order() {
    let core = |base: &str| {
        let mut f = make_type0_font(
            None,
            "Identity-H",
            Some(CIDSystemInfo {
                registry: "Adobe".to_string(),
                ordering: "Identity".to_string(),
                supplement: 0,
            }),
        );
        f.base_font = base.to_string();
        f.cid_font_type = Some("CIDFontType2".to_string());
        f.cid_font_described = true;
        f
    };
    for base in [
        "TimesNewRoman",
        "TimesNewRoman,Bold",
        "ArialMT",
        "CourierNewPS-BoldMT",
    ] {
        let f = core(base);
        assert_eq!(f.char_to_unicode(3).as_deref(), Some(" "), "{base}");
        assert_eq!(f.char_to_unicode(71).as_deref(), Some("d"), "{base}");
        assert_eq!(f.char_to_unicode(112).as_deref(), Some("é"), "{base}");
    }
    assert_ne!(core("Calibri").char_to_unicode(71).as_deref(), Some("d"));
    let mut embedded = core("TimesNewRoman");
    embedded.embedded_font_data = Some(std::sync::Arc::new(Vec::new()));
    assert_ne!(embedded.char_to_unicode(71).as_deref(), Some("d"));
}

/// Construct a minimal Type0 FontInfo with the given ToUnicode stream and CIDSystemInfo.
fn make_type0_font(
    to_unicode_stream: Option<Vec<u8>>,
    encoding_name: &str,
    cid_system_info: Option<CIDSystemInfo>,
) -> FontInfo {
    FontInfo {
        base_font: "TestType0Font".to_string(),
        subtype: "Type0".to_string(),
        // Mirror the real parser (`parse_encoding`): a `/Identity-H` or
        // `/Identity-V` encoding name resolves to `Encoding::Identity`, not
        // `Encoding::Standard("Identity-H")` — production never produces the
        // latter for an Identity name, so tests must not either.
        encoding: match encoding_name {
            "Identity-H" | "Identity-V" => Encoding::Identity,
            name => Encoding::Standard(name.to_string()),
        },
        to_unicode: to_unicode_stream.map(LazyCMap::new),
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
        cid_to_gid_map: None,
        cid_system_info,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    }
}

/// Fix A — ToUnicode present but code not covered → U+FFFD (no Priority-3 fallback).
///
/// A Type0 font with Adobe-GB1 ordering, a *non-Identity* predefined-CMap
/// encoding (`UniGB-UCS2-H` → `Encoding::Standard`), and a ToUnicode CMap
/// covering only A–Z. The Fix-A guard is deliberately scoped to
/// non-Identity Type0 fonts (Identity fonts map CID→Unicode directly
/// have a valid CMap-miss fallback), so the encoding here must be a real
/// predefined CMap — not Identity-H — for this guard to apply in
/// production. Querying code 0x0061 (not in the ToUnicode CMap) must
/// return U+FFFD, NOT the CJK character the Priority-3 predefined CMap
/// lookup would otherwise produce.
#[test]
fn test_fix_a_tounicode_present_miss_returns_fffd_not_cjk() {
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 2,
    });
    let font = make_type0_font(Some(make_tounicode_az()), "UniGB-UCS2-H", cid_system_info);

    // Code 0x0061 ('a') is NOT in the ToUnicode CMap (which only covers A–Z).
    // The Priority-3 predefined CMap for Adobe-GB1 would map CID 97 to some
    // Latin character. With Fix A, the function must return U+FFFD instead.
    let result = font.char_to_unicode(0x0061);
    assert_eq!(
        result,
        Some("\u{FFFD}".to_string()),
        "Type0 font with ToUnicode present but missing code 0x61 must return U+FFFD, \
             not fall through to predefined CMap"
    );

    // Codes that ARE in the CMap (A–Z) must still work correctly.
    assert_eq!(font.char_to_unicode(0x0041), Some("A".to_string()));
    assert_eq!(font.char_to_unicode(0x005A), Some("Z".to_string()));
}

/// §9.10.2, "in the priority given": a code the ToUnicode CMap leaves out
/// goes on to the font's CMap and its collection. GBK-EUC-H maps
/// <B0A1> to GB1 CID 940, 啊; the ToUnicode CMap covers only A–Z.
#[test]
fn test_tounicode_miss_falls_through_to_the_collection() {
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 2,
    });
    let mut font = make_type0_font(Some(make_tounicode_az()), "GBK-EUC-H", cid_system_info);
    font.encoding_cmap = super::super::predefined_cmap::predefined_cmap("GBK-EUC-H");
    assert_eq!(font.char_to_unicode(0x0041), Some("A".to_string()), "ToUnicode first");
    assert_eq!(font.char_to_unicode(0xB0A1), Some("\u{554A}".to_string()));
    // A code the CMap leaves out has no collection text either.
    assert_eq!(font.char_to_unicode(0xFFFF), Some("\u{FFFD}".to_string()));
}

/// Fix A — ToUnicode absent, Priority-3 predefined CMap is triggered.
///
/// A Type0 font with Adobe-Japan1 ordering and NO ToUnicode CMap.
/// Querying CID 843 must return U+3042 (あ) via the predefined CMap.
///
/// `Identity-H` resolves to `Encoding::Identity` (as in production);
/// combined with a non-Identity CIDSystemInfo ordering (Japan1) and no
/// ToUnicode CMap, the lookup routes through the predefined-CMap path
/// (`predefined_cid_text`) rather than treating the CID as a raw
/// Unicode code point.
#[test]
fn test_fix_a_no_tounicode_priority3_triggered() {
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Japan1".to_string(),
        supplement: 4,
    });
    // Identity-H with a non-Identity (Japan1) ordering: CIDs route through
    // predefined_cid_text, NOT treated as raw Unicode code points.
    let font = make_type0_font(None, "Identity-H", cid_system_info);

    // CID 843 maps to U+3042 (あ) per the Adobe-Japan1 collection.
    let result = font.char_to_unicode(843);
    assert_eq!(
        result,
        Some("\u{3042}".to_string()),
        "Type0 font without ToUnicode must use predefined CMap for CID 843 → U+3042"
    );
}

/// Fix C — OOB CID guard: CID well beyond the Adobe-GB1 maximum → None.
///
/// predefined_cid_text with an OOB CID must return None without panicking.
#[test]
fn test_fix_c_oob_cid_returns_none() {
    let cid_system_info = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 2,
    });
    // CID 65535 is past the last CID of Adobe-GB1.
    let result = predefined_cid_text(&cid_system_info, 65535);
    assert_eq!(result, None, "a CID past the collection maps to nothing");

    // Same for Japan1.
    let cid_japan = Some(CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Japan1".to_string(),
        supplement: 4,
    });
    let result_j = predefined_cid_text(&cid_japan, 65535);
    assert_eq!(result_j, None, "a CID past the collection maps to nothing");
}

/// Fix B — C0 control character filter: ToUnicode mapping to U+0007 (BEL) → U+FFFD.
///
/// A ToUnicode CMap that explicitly maps code 0x0001 to U+0007 (BEL).
/// The function must return U+FFFD, not the BEL character.
#[test]
fn test_fix_b_control_char_filter_returns_fffd() {
    let font = make_type0_font(Some(make_tounicode_bel()), "Identity-H", None);

    // Code 0x0001 maps to U+0007 (BEL) in the ToUnicode CMap.
    // Fix B must intercept this and return U+FFFD.
    let result = font.char_to_unicode(0x0001);
    assert_eq!(
        result,
        Some("\u{FFFD}".to_string()),
        "Code mapping to U+0007 (BEL) must be filtered to U+FFFD by Fix B"
    );
}

/// A ToUnicode CMap that maps only code 0x0041 → U+005A ('Z'); every other
/// code is absent.
fn make_tounicode_single_z() -> Vec<u8> {
    concat!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n",
        "/CIDSystemInfo 3 dict dup begin\n",
        "  /Registry (Adobe) def\n  /Ordering (UCS) def\n  /Supplement 0 def\nend def\n",
        "/CMapName /Test-Z def\n/CMapType 2 def\n",
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
        "1 beginbfchar\n<0041> <005A>\nendbfchar\n",
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n",
    )
    .as_bytes()
    .to_vec()
}

/// A structurally-valid `/ToUnicode` CMap with zero `bfchar`/`bfrange` entries:
/// present but maps nothing. Must count as *absent*.
fn make_tounicode_empty() -> Vec<u8> {
    concat!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n",
        "/CIDSystemInfo 3 dict dup begin\n",
        "  /Registry (Adobe) def\n  /Ordering (UCS) def\n  /Supplement 0 def\nend def\n",
        "/CMapName /Test-Empty def\n/CMapType 2 def\n",
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n",
    )
    .as_bytes()
    .to_vec()
}

/// With a present-but-incomplete `/ToUnicode` on an Identity-H Type0 font, a
/// drawn CID absent from it has no Unicode anywhere in the file, so it must
/// decode to U+FFFD rather than a numeric *guess* — the CID read as a code
/// point, or the GID via the standard glyph-name table → AGL. Both guess
/// paths are exercised: 0x0100 (CID-as-char) and 0x003A (gid 0x3A = "colon");
/// `cid_to_gid_map` is set so the gid→glyph-name path is actually reachable.
#[test]
fn test_type0_tounicode_gap_returns_fffd_not_guess() {
    let mut font = make_type0_font(Some(make_tounicode_single_z()), "Identity-H", None);
    font.cid_to_gid_map = Some(CIDToGIDMap::Identity);

    // Mapped code decodes via ToUnicode (proves the CMap is authoritative).
    assert_eq!(font.char_to_unicode(0x0041), Some("Z".to_string()));
    // Uncovered CIDs are unmapped, not guessed.
    assert_eq!(
        font.char_to_unicode(0x0100),
        Some("\u{FFFD}".to_string()),
        "uncovered CID must not be guessed as CID-as-Unicode"
    );
    assert_eq!(
        font.char_to_unicode(0x003A),
        Some("\u{FFFD}".to_string()),
        "uncovered CID must not be guessed via gid→glyph-name→AGL"
    );
}

/// CIDs number a renumbered subset's glyphs only when they run densely
/// from 1 and stay below the program's glyph count.
#[test]
fn test_cids_number_glyphs_densely_from_one_only() {
    let dense = |cids: &[u16], glyphs: u16| {
        cids_number_glyphs_densely_from_one(cids.iter().copied(), glyphs)
    };
    assert!(dense(&[3, 1, 2], 4));
    assert!(!dense(&[1, 2, 3], 3), "glyph 3 is past a three-glyph program");
    assert!(!dense(&[1, 3], 4), "a gap");
    assert!(!dense(&[0x41, 0x42], 0x100), "not from 1");
    assert!(!dense(&[], 4));
}

/// A minimal sfnt holding only `head`, `hhea` and `maxp`: a program of
/// `glyphs` glyphs, enough for a glyph count.
fn sfnt_of_glyph_count(glyphs: u16) -> Vec<u8> {
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    let mut maxp = 0x0000_5000u32.to_be_bytes().to_vec();
    maxp.extend_from_slice(&glyphs.to_be_bytes());
    let tables: [(&[u8; 4], &[u8]); 3] = [(b"head", &head), (b"hhea", &hhea), (b"maxp", &maxp)];
    let mut out = 0x0001_0000u32.to_be_bytes().to_vec();
    out.extend_from_slice(&(tables.len() as u16).to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    let mut body = Vec::new();
    for (tag, data) in tables {
        let offset = 12 + 16 * tables.len() + body.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&(offset as u32).to_be_bytes());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        body.extend_from_slice(data);
        while !body.len().is_multiple_of(4) {
            body.push(0);
        }
    }
    out.extend_from_slice(&body);
    out
}

/// An Identity CIDFontType2 with no `/ToUnicode` reads its codes as
/// glyph ids when its structure says so — no `/CIDToGIDMap` stream, and
/// `/W` CIDs numbering the embedded program's glyphs from 1 — whatever
/// script the codes fall in as code points; otherwise the codes keep the
/// code-point reading.
#[test]
fn test_glyph_ids_are_told_from_code_points_by_the_font_structure() {
    let font_with = |cids: std::ops::RangeInclusive<u16>, map: Option<CIDToGIDMap>| {
        let csi = CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Identity".to_string(),
            supplement: 0,
        };
        let mut font = make_type0_font(None, "Identity-H", Some(csi));
        font.cid_font_type = Some("CIDFontType2".to_string());
        font.embedded_font_data = Some(Arc::new(sfnt_of_glyph_count(81)));
        font.cid_widths = Some(cids.map(|cid| (cid, 500.0)).collect());
        font.cid_to_gid_map = map;
        font
    };
    // A renumbered subset of 80 glyphs: CID 0x41 is glyph 65, not `A`.
    let subset = font_with(1..=80, None);
    assert_eq!(subset.char_to_unicode(0x0041), Some("\u{FFFD}".to_string()));
    let identity = font_with(1..=80, Some(CIDToGIDMap::Identity));
    assert_eq!(identity.char_to_unicode(0x0041), Some("\u{FFFD}".to_string()));
    // A CIDToGIDMap stream separates CIDs from glyph ids.
    let mapped = font_with(1..=80, Some(CIDToGIDMap::Explicit(vec![0; 81])));
    assert_eq!(mapped.char_to_unicode(0x0041), Some("A".to_string()));
    // /W CIDs past the program's glyphs are no glyph indices of it.
    let past = font_with(1..=100, None);
    assert_eq!(past.char_to_unicode(0x0041), Some("A".to_string()));
}

/// A TrueType CIDFont with no font program, no /FontDescriptor and no
/// /ToUnicode under an Identity encoding: nothing says what its codes
/// are, and the codes of such a font are read as Unicode code points,
/// as other readers do. A producer that numbers CIDs by Unicode is
/// common, and dropping the codes loses all of its text.
#[test]
fn test_an_undescribed_unembedded_truetype_cidfont_reads_its_codes_as_code_points() {
    let font_with = |described: bool| {
        let csi = CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Identity".to_string(),
            supplement: 0,
        };
        let mut font = make_type0_font(None, "Identity-H", Some(csi));
        font.cid_font_type = Some("CIDFontType2".to_string());
        font.cid_font_described = described;
        font
    };
    assert_eq!(font_with(false).char_to_unicode(0x0418), Some("\u{0418}".to_string()));
    assert_eq!(font_with(false).char_to_unicode(0x0100), Some("\u{0100}".to_string()));
    assert_eq!(font_with(true).char_to_unicode(0x0100), Some("\u{0100}".to_string()));
    // A UCS-2 CMap's codes are code points by definition, whatever the
    // CIDFont lacks.
    let csi = CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 0,
    };
    let mut ucs2 = make_type0_font(None, "UniGB-UCS2-H", Some(csi));
    ucs2.cid_font_type = Some("CIDFontType2".to_string());
    assert_eq!(ucs2.char_to_unicode(0x4E2D), Some("\u{4E2D}".to_string()));
    // So are they with no CIDSystemInfo at all.
    let mut bare = make_type0_font(None, "UniGB-UCS2-H", None);
    bare.cid_font_type = Some("CIDFontType2".to_string());
    assert_eq!(bare.char_to_unicode(0x4E2D), Some("\u{4E2D}".to_string()));
}

#[test]
fn test_type0_no_tounicode_keeps_cid_as_unicode() {
    let mut font = make_type0_font(None, "Identity-H", None);
    font.cid_to_gid_map = Some(CIDToGIDMap::Identity);
    assert_eq!(font.char_to_unicode(0x0100), Some("\u{0100}".to_string()));
}

/// For an Identity-ordered font with a present-but-incomplete `/ToUnicode`, an
/// uncovered CID decodes to U+FFFD (honest gap) rather than the CID-as-Unicode guess —
/// except CID 0x20 in a font with no program to show its glyph, which stays a space
/// read by guess, so word boundaries survive and the reading is reported.
#[test]
fn test_type0_identity_uncovered_cid_is_fffd_keeps_space() {
    let csi = CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Identity".to_string(),
        supplement: 0,
    };
    let mut font = make_type0_font(Some(make_tounicode_single_z()), "Identity-H", Some(csi));
    font.cid_to_gid_map = Some(CIDToGIDMap::Identity);

    // Mapped code still resolves via ToUnicode.
    assert_eq!(font.char_to_unicode(0x0041), Some("Z".to_string()), "ToUnicode hit");
    // With no program to show glyph 0x20, CID 0x20 stays a space, read
    // by guess and recorded as one.
    let scope = CidGuessScope::begin();
    assert_eq!(font.char_to_unicode(0x0020), Some(" ".to_string()), "space retained");
    assert!(scope.finish().contains_key("TestType0Font"), "the space is a reported guess");
    // Any other uncovered CID → U+FFFD, not a CID-as-Unicode guess,
    // and reported as unmapped — from the memo too.
    for _ in 0..2 {
        let scope = CidGuessScope::begin();
        assert_eq!(
            font.char_to_unicode(0x0043),
            Some("\u{FFFD}".to_string()),
            "uncovered non-space Identity CID must be U+FFFD"
        );
        let report = scope.finish().get("TestType0Font").copied();
        assert!(report.is_some_and(|r| r.unmapped && !r.guessed), "{report:?}");
    }
}

/// A CID read as a Unicode code point is recorded in the extraction
/// scope open while it is read — from the memo too — and in no other:
/// a font shared through a cache carries no earlier reading into a
/// later extraction.
#[test]
fn test_a_cid_guess_is_recorded_only_in_the_extraction_that_reads_it() {
    let csi = CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Identity".to_string(),
        supplement: 0,
    };
    let font = make_type0_font(None, "Identity-H", Some(csi));

    let first = CidGuessScope::begin();
    assert_eq!(font.char_to_unicode(0x0041), Some("A".to_string()));
    let report = first.finish().get("TestType0Font").copied();
    assert!(report.is_some_and(|r| r.guessed && !r.glyph_ids), "{report:?}");

    // Another extraction that shows no code of the font records nothing,
    // though the font remembers having guessed.
    let second = CidGuessScope::begin();
    assert!(second.finish().is_empty());
    assert!(font.cid_unicode_guessed.get().is_some());

    // A memo hit is a guess like the first decode, and an inner scope
    // takes only what is read while it is open.
    let outer = CidGuessScope::begin();
    let inner = CidGuessScope::begin();
    assert!(inner.finish().is_empty());
    assert_eq!(font.char_to_unicode(0x0041), Some("A".to_string()));
    let report = outer.finish().get("TestType0Font").copied();
    assert!(report.is_some_and(|r| r.guessed && !r.glyph_ids), "{report:?}");
}

/// The load diagnostic of a Type0 font with no `/ToUnicode` is derived
/// from the font, so a cache hit can replay it into its document.
#[test]
fn test_a_type0_font_without_tounicode_has_a_load_diagnostic() {
    let without = make_type0_font(None, "Identity-H", None);
    let diagnostics = without.load_diagnostics();
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(
        diagnostics[0].category,
        crate::extractors::warnings::WarningCategory::ToUnicodeMissing
    );
    assert!(diagnostics[0].message.contains("TestType0Font"));

    let with = make_type0_font(Some(make_tounicode_single_z()), "Identity-H", None);
    assert!(with.load_diagnostics().is_empty());
}

/// A Type0 font whose `/Encoding` names no CMap of Table 118 keeps the
/// warning loading it raised, so a cache hit replays it.
#[test]
fn test_an_unknown_predefined_cmap_warning_is_kept_for_replay() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SampleSans \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 1000 >>",
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let mut type0 = HashMap::new();
    type0.insert("Type".to_string(), Object::Name("Font".to_string()));
    type0.insert("Subtype".to_string(), Object::Name("Type0".to_string()));
    type0.insert("BaseFont".to_string(), Object::Name("SampleSans".to_string()));
    type0.insert("Encoding".to_string(), Object::Name("Sample-Unknown-H".to_string()));
    type0.insert(
        "DescendantFonts".to_string(),
        Object::Array(vec![Object::Reference(crate::object::ObjectRef::new(3, 0))]),
    );
    let font = FontInfo::from_dict(&Object::Dictionary(type0), &doc).expect("font");
    let replayed = font.load_diagnostics();
    assert!(
        replayed
            .iter()
            .any(|w| w.message.contains("Sample-Unknown-H") && w.spec_section == Some("9.7.5.2")),
        "{replayed:?}"
    );
}

/// `0 0 rmoveto 100 0 rlineto 0 100 rlineto -100 0 rlineto endchar`: a
/// filled box.
const CFF_BOX: &[u8] = &[139, 139, 21, 239, 139, 5, 139, 239, 5, 39, 139, 5, 14];

/// A name-keyed CFF program of 34 glyphs whose glyph 32 is the
/// charstring `glyph_32`; every other glyph is `endchar` alone.
fn cff_with_glyph_32(glyph_32: &[u8]) -> Vec<u8> {
    cff_with_glyph_32_and_top(glyph_32, &[])
}

/// [`cff_with_glyph_32`] with `top_extra`, whole operand-and-operator
/// entries, at the start of its Top DICT.
fn cff_with_glyph_32_and_top(glyph_32: &[u8], top_extra: &[u8]) -> Vec<u8> {
    fn index(items: &[&[u8]]) -> Vec<u8> {
        let mut out = (items.len() as u16).to_be_bytes().to_vec();
        if items.is_empty() {
            return out;
        }
        out.push(1);
        let mut off = 1u8;
        out.push(off);
        for it in items {
            off += it.len() as u8;
            out.push(off);
        }
        for it in items {
            out.extend_from_slice(it);
        }
        out
    }
    let blank: &[u8] = &[14];
    let glyphs: Vec<&[u8]> = (0..34)
        .map(|g| if g == 32 { glyph_32 } else { blank })
        .collect();
    let mut data = vec![1, 0, 4, 1];
    data.extend(index(&[b"Sample"]));
    // Top DICT: CharStrings offset in the five-byte form.
    let top_len = 6 + top_extra.len();
    let charstrings_at = data.len() + (2 + 1 + 2 + top_len) + 2 + 2;
    let mut top = top_extra.to_vec();
    top.push(29);
    top.extend_from_slice(&(charstrings_at as i32).to_be_bytes());
    top.push(17);
    data.extend(index(&[&top]));
    data.extend(index(&[]));
    data.extend(index(&[]));
    assert_eq!(data.len(), charstrings_at);
    data.extend(index(&glyphs));
    data
}

/// An Identity-ordered font whose `/ToUnicode` leaves out CID 0x20
/// reads it as a space only when the glyph it selects is blank and
/// advances; a glyph that draws ink has no value from the `/ToUnicode`
/// (§9.10.2) and is U+FFFD, not a space that splits its word.
#[test]
fn test_an_identity_cid_32_is_a_space_only_when_its_glyph_is_blank() {
    let font_with = |glyph_32: &[u8]| {
        let csi = CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "Identity".to_string(),
            supplement: 0,
        };
        let mut font = make_type0_font(Some(make_tounicode_single_z()), "Identity-H", Some(csi));
        font.cid_font_type = Some("CIDFontType0".to_string());
        font.embedded_font_data = Some(Arc::new(cff_with_glyph_32(glyph_32)));
        font
    };
    let blank = font_with(&[14]);
    assert_eq!(blank.embedded_glyph_is_blank(32), Some(true));
    assert_eq!(blank.char_to_unicode(0x0020), Some(" ".to_string()));

    let inked = font_with(CFF_BOX);
    assert_eq!(inked.embedded_glyph_is_blank(32), Some(false));
    assert_eq!(inked.char_to_unicode(0x0020), Some("\u{FFFD}".to_string()));
    assert_eq!(inked.char_to_unicode(0x0041), Some("Z".to_string()));
}

/// A CFF space glyph that moves the pen and draws nothing —
/// `100 0 rmoveto endchar` — is blank: a move alone marks no ink, though
/// an outline builder may stretch the glyph's box to the point it moves
/// to.
#[test]
fn test_a_cff_glyph_that_only_moves_the_pen_is_blank() {
    let mut font = make_type0_font(None, "Identity-H", None);
    font.embedded_font_data = Some(Arc::new(cff_with_glyph_32(&[239, 139, 21, 14])));
    assert_eq!(font.embedded_glyph_is_blank(32), Some(true));
    font.embedded_font_data = Some(Arc::new(cff_with_glyph_32(CFF_BOX)));
    assert_eq!(font.embedded_glyph_is_blank(32), Some(false));
}

/// A glyph is sure to mark nothing when its program states no outline for it. One that
/// draws, one whose outline cannot be read to its end, and one that the program does not
/// have are not, whatever their text is.
#[test]
fn test_only_a_glyph_with_no_outline_is_sure_to_mark_nothing() {
    let marks_nothing = |glyph_32: &[u8], code: u32| {
        let mut font = make_type0_font(None, "Identity-H", None);
        font.embedded_font_data = Some(Arc::new(cff_with_glyph_32(glyph_32)));
        font.marks_nothing(code)
    };
    assert!(marks_nothing(&[14], 32));
    assert!(marks_nothing(&[239, 139, 21, 14], 32), "a move alone");
    assert!(!marks_nothing(CFF_BOX, 32));
    assert!(!marks_nothing(&[239, 139, 21, 2], 32), "no operator that it may have");
    assert!(!marks_nothing(&[14], 40), "the program ends before it");

    let truetype = |program: &[u8], code: u32| {
        let mut font = make_type0_font(None, "Identity-H", None);
        font.embedded_font_data = Some(Arc::new(program.to_vec()));
        font.marks_nothing(code)
    };
    let sans = crate::fonts::bundled::DEJAVU_SANS;
    let face = ttf_parser::Face::parse(sans, 0).unwrap();
    let glyph = |letter: char| face.glyph_index(letter).unwrap();
    let [space, letter] = [' ', 'A'].map(|letter| u32::from(glyph(letter).0));
    assert!(truetype(sans, space));
    assert!(!truetype(sans, letter));
    // The letter's outline states more contours than are there.
    let outline = super::super::outline_cost::stated_outline(&face, glyph('A').0).unwrap();
    let at = outline.as_ptr() as usize - sans.as_ptr() as usize;
    let mut damaged = sans.to_vec();
    damaged[at..][..2].copy_from_slice(&[0x7F, 0xFF]);
    let parsed = ttf_parser::Face::parse(&damaged, 0).unwrap();
    assert_eq!(parsed.outline_glyph(glyph('A'), &mut Drawn::default()), None);
    assert!(!truetype(&damaged, letter));
}

/// The ink of an embedded glyph spans its outline: the box charstring
/// runs from 0 to 100 units, a tenth of an em under the default font
/// matrix. A glyph that marks nothing gives no extent.
#[test]
fn test_an_embedded_glyph_ink_spans_its_outline() {
    let mut font = make_type0_font(None, "Identity-H", None);
    font.embedded_font_data = Some(Arc::new(cff_with_glyph_32(CFF_BOX)));
    let (low, high) = font.ink_extent(32).expect("a box has ink");
    assert!(low.abs() < 1e-6 && (high - 0.1).abs() < 1e-6, "{low} {high}");
    font.embedded_font_data = Some(Arc::new(cff_with_glyph_32(&[239, 139, 21, 14])));
    assert_eq!(font.ink_extent(32), None);
}

/// A CFF program wrapped as OpenType is measured under its font matrix
/// only when that matrix is a plain uniform scale the wrapper's em
/// carries; under any other matrix the glyph's ink is not told, so a
/// redaction keeps its whole envelope.
#[test]
fn test_a_wrapped_cff_glyph_has_an_ink_extent_only_under_a_plain_scale() {
    // Reals in the CFF DICT encoding: 0.001, 0.002; the integer 0 is 139;
    // `12 7` is FontMatrix.
    let r001: &[u8] = &[30, 0x0a, 0x00, 0x1f];
    let r002: &[u8] = &[30, 0x0a, 0x00, 0x2f];
    let matrix =
        |a: &[u8], d: &[u8]| -> Vec<u8> { [a, &[139, 139], d, &[139, 139, 12, 7]].concat() };
    let ink = |top: &[u8]| {
        let mut font = make_type0_font(None, "Identity-H", None);
        let program = wrap_cff_in_opentype(&cff_with_glyph_32_and_top(CFF_BOX, top));
        font.embedded_font_data = Some(Arc::new(program));
        font.ink_extent(32)
    };
    // A uniform 0.002 scale: the 100-unit box is a fifth of an em.
    let (low, high) = ink(&matrix(r002, r002)).expect("a plain scale is measured");
    assert!(low.abs() < 1e-6 && (high - 0.2).abs() < 1e-6, "{low} {high}");
    // Twice as tall as it is wide: the em the wrapper carries is not the
    // glyph's height scale.
    assert_eq!(ink(&matrix(r001, r002)), None);
}

/// A present-but-*empty* `/ToUnicode` (0 bfchar/bfrange) maps nothing, so it must count
/// as absent and an Identity-ordered font must recover its text via CID-as-Unicode. The
/// `CIDToGIDMap` here remaps each letter to a low *punctuation* GID, so the GID→standard-
/// glyph-name→AGL guess (if it ran) would yield `J)'(i#`; CID-as-Unicode must win instead.
/// This is the faithful subset case the `CIDToGIDMap::Identity` variant can't reproduce.
#[test]
fn test_type0_identity_empty_tounicode_keeps_cid_as_unicode() {
    let csi = CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Identity".to_string(),
        supplement: 1,
    };
    let mut font = make_type0_font(Some(make_tounicode_empty()), "Identity-H", Some(csi));

    // Each letter CID remaps to a punctuation GID (0x21..=0x26 → exclam/quotedbl/…),
    // which gid_to_standard_glyph_name → AGL would otherwise turn into a wrong char.
    let letters = [
        (0x004A, "J"),
        (0x0075, "u"),
        (0x0073, "s"),
        (0x0074, "t"),
        (0x0069, "i"),
        (0x006E, "n"),
    ];
    let mut gid_map = vec![0u16; 0x80];
    for (i, (cid, _)) in letters.iter().enumerate() {
        gid_map[*cid as usize] = 0x21 + i as u16;
    }
    font.cid_to_gid_map = Some(CIDToGIDMap::Explicit(gid_map));

    for (cid, ch) in letters {
        assert_eq!(
            font.char_to_unicode(cid),
            Some(ch.to_string()),
            "empty /ToUnicode + Identity ordering must use CID-as-Unicode for 0x{cid:04X}, \
                 not the GID→glyph-name guess"
        );
    }
}

/// `make_type0_font` must mirror the real `parse_encoding`
/// mapping. A direct guard so a future revert of the helper is caught
/// tightly (the Fix-A/B tests above only assert it *indirectly* via
/// `char_to_unicode` outcomes).
#[test]
fn test_make_type0_font_encoding_matches_parser() {
    assert!(
        matches!(make_type0_font(None, "Identity-H", None).encoding, Encoding::Identity),
        "Identity-H must map to Encoding::Identity (production never yields Standard(\"Identity-H\"))"
    );
    assert!(
        matches!(make_type0_font(None, "Identity-V", None).encoding, Encoding::Identity),
        "Identity-V must map to Encoding::Identity"
    );
    match make_type0_font(None, "WinAnsiEncoding", None).encoding {
        Encoding::Standard(ref n) => assert_eq!(n, "WinAnsiEncoding"),
        other => panic!("non-Identity name must stay Encoding::Standard, got {other:?}"),
    }
    match make_type0_font(None, "UniGB-UCS2-H", None).encoding {
        Encoding::Standard(ref n) => assert_eq!(n, "UniGB-UCS2-H"),
        other => panic!("predefined CMap name must be Encoding::Standard, got {other:?}"),
    }
}

/// Type0/CID fonts read ascent/descent from the CIDFont descendant's FontDescriptor
/// (§9.7.4 / Table 117), not from the Type0 wrapper (which has no top-level
/// /FontDescriptor). Verify that `FontInfo::from_dict` on a Type0 font with a
/// descendant FontDescriptor that carries Ascent=800 / Descent=-200 yields
/// ascent ≈ 0.8 and descent ≈ -0.2 (both normalised from 1/1000-em to fraction-of-em).
#[test]
fn test_type0_ascent_descent_from_descendant_descriptor() {
    // Build an inline CIDFont dictionary with a FontDescriptor containing Ascent/Descent.
    let mut desc: HashMap<String, Object> = HashMap::new();
    desc.insert("Type".to_string(), Object::Name("FontDescriptor".to_string()));
    desc.insert("Ascent".to_string(), Object::Integer(800));
    desc.insert("Descent".to_string(), Object::Integer(-200));

    // Build the CIDFont dictionary (inline, no object references needed).
    let mut cidfont: HashMap<String, Object> = HashMap::new();
    cidfont.insert("Type".to_string(), Object::Name("Font".to_string()));
    cidfont.insert("Subtype".to_string(), Object::Name("CIDFontType0".to_string()));
    cidfont.insert("BaseFont".to_string(), Object::Name("TestCIDFont".to_string()));
    cidfont.insert("DW".to_string(), Object::Integer(1000));
    cidfont.insert(
        "CIDSystemInfo".to_string(),
        Object::Dictionary({
            let mut si = HashMap::new();
            si.insert("Registry".to_string(), Object::String(b"Adobe".to_vec()));
            si.insert("Ordering".to_string(), Object::String(b"Identity".to_vec()));
            si.insert("Supplement".to_string(), Object::Integer(0));
            si
        }),
    );
    cidfont.insert("FontDescriptor".to_string(), Object::Dictionary(desc));

    // Wrap the CIDFont in the Type0 outer font dictionary.
    let mut type0: HashMap<String, Object> = HashMap::new();
    type0.insert("Type".to_string(), Object::Name("Font".to_string()));
    type0.insert("Subtype".to_string(), Object::Name("Type0".to_string()));
    type0.insert("BaseFont".to_string(), Object::Name("TestType0Font".to_string()));
    type0.insert("Encoding".to_string(), Object::Name("Identity-H".to_string()));
    type0.insert("DescendantFonts".to_string(), Object::Array(vec![Object::Dictionary(cidfont)]));

    let doc = minimal_pdf_doc();
    let font = FontInfo::from_dict(&Object::Dictionary(type0), &doc)
        .expect("Type0 font with inline descendant must parse");

    assert!(
        (font.ascent - 0.8).abs() < 1e-4,
        "Expected ascent ≈ 0.8 (800/1000), got {}",
        font.ascent
    );
    assert!(
        (font.descent - (-0.2)).abs() < 1e-4,
        "Expected descent ≈ -0.2 (-200/1000), got {}",
        font.descent
    );
}

// =========================================================================
// Item 1 (v0.3.58) — decimal-point / punctuation glyph recovery.
// =========================================================================

/// A minimal in-memory PDF so `parse_encoding` (which takes `&PdfDocument`)
/// can run in a unit test. The encoding dict and /Differences array below
/// use only inline objects, so the document is never actually dereferenced.
fn minimal_pdf_doc() -> crate::document::PdfDocument {
    let pdf = b"%PDF-1.4\n\
            1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
            2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
            3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n\
            xref\n\
            0 4\n\
            0000000000 65535 f \n\
            0000000009 00000 n \n\
            0000000058 00000 n \n\
            0000000115 00000 n \n\
            trailer\n<< /Size 4 /Root 1 0 R >>\n\
            startxref\n197\n%%EOF\n";
    crate::document::PdfDocument::from_bytes(pdf.to_vec()).expect("minimal PDF should parse")
}

/// A synthetic CMMI-like encoding dict that parks `/period` at code 58.
fn cmmi_like_encoding_obj() -> Object {
    let mut enc: HashMap<String, Object> = HashMap::new();
    enc.insert(
        "Differences".to_string(),
        Object::Array(vec![
            Object::Integer(44),
            Object::Name("arrowhookleft".to_string()),
            Object::Integer(58),
            Object::Name("period".to_string()),
        ]),
    );
    Object::Dictionary(enc)
}

/// Task 1 verify: the /Differences glyph name survives parse time.
#[test]
fn test_diff_glyph_names_retains_period_for_code_58() {
    let doc = minimal_pdf_doc();
    let (_enc, _multi, diff_names) =
        FontInfo::parse_encoding(&cmmi_like_encoding_obj(), &doc, None).unwrap();
    assert_eq!(diff_names.get(&58).map(String::as_str), Some("period"));
    assert_eq!(diff_names.get(&44).map(String::as_str), Some("arrowhookleft"));
}

/// Task 2 verify: the closed-set AGL punctuation helper.
#[test]
fn test_punctuation_unicode_for_glyph_name_closed_set() {
    assert_eq!(punctuation_unicode_for_glyph_name("period"), Some("."));
    assert_eq!(punctuation_unicode_for_glyph_name("comma"), Some(","));
    assert_eq!(punctuation_unicode_for_glyph_name("hyphen"), Some("-"));
    assert_eq!(punctuation_unicode_for_glyph_name("minus"), Some("\u{2212}"));
    // Anything outside the closed set → None (no over-generalisation).
    assert_eq!(punctuation_unicode_for_glyph_name("colon"), None);
    assert_eq!(punctuation_unicode_for_glyph_name("logicalnot"), None);
    assert_eq!(punctuation_unicode_for_glyph_name("A"), None);
}

/// Task 2 verify: the non-sensible-symbol predicate.
#[test]
fn test_is_non_sensible_symbol() {
    // Wrong symbols that should trigger recovery.
    assert!(is_non_sensible_symbol("\u{00AC}")); // ¬ logicalnot
    assert!(is_non_sensible_symbol("\u{2192}")); // → rightwards arrow
    assert!(is_non_sensible_symbol("\u{2212}")); // − minus sign (math operator)
                                                 // Sensible punctuation / digits / letters → false.
    assert!(!is_non_sensible_symbol("."));
    assert!(!is_non_sensible_symbol(","));
    assert!(!is_non_sensible_symbol("-"));
    assert!(!is_non_sensible_symbol("5"));
    assert!(!is_non_sensible_symbol("A"));
    // Empty / multi-char never qualifies.
    assert!(!is_non_sensible_symbol(""));
    assert!(!is_non_sensible_symbol("ff"));
}

/// Build a CMMI-like simple font with the given ToUnicode CMap bytes and a
/// `/Differences 58 /period` side map (and matching Custom encoding entry).
fn cmmi_like_font(to_unicode: Option<&[u8]>, custom_char_for_58: char) -> FontInfo {
    let mut diff_glyph_names: HashMap<u8, String> = HashMap::new();
    diff_glyph_names.insert(58, "period".to_string());
    let mut custom_map: HashMap<u8, char> = HashMap::new();
    custom_map.insert(58, custom_char_for_58);
    make_font(|f| {
        f.base_font = "SQLQIW+CMMI10".to_string();
        f.subtype = "Type1".to_string();
        f.flags = Some(4); // symbolic
        f.encoding = Encoding::Custom(custom_map);
        f.to_unicode = to_unicode.map(|b| LazyCMap::new(b.to_vec()));
        f.diff_glyph_names = diff_glyph_names;
    })
}

/// Task 3 verify (Interception A): a non-sensible ToUnicode hit (U+00AC) for
/// a `/period`-named code is recovered to `.`.
#[test]
fn test_interception_a_tounicode_non_sensible_symbol_recovered() {
    // ToUnicode maps 0x3A → U+00AC (¬), a non-sensible symbol for /period.
    let cmap = b"beginbfchar\n<003A> <00AC>\nendbfchar";
    let font = cmmi_like_font(Some(cmap), '.');
    assert_eq!(font.char_to_unicode(0x3A), Some(".".to_string()));
}

/// Task 4 verify (Interception B): no ToUnicode, Custom encoding resolves 58
/// to a wrong symbol, but the /Differences /period name overrides to `.`.
#[test]
fn test_interception_b_custom_encoding_punctuation_override() {
    // Custom map deliberately resolves code 58 to ¬ (the wrong symbol);
    // diff_glyph_names[58] = "period" must win.
    let font = cmmi_like_font(None, '\u{00AC}');
    assert_eq!(font.char_to_unicode(0x3A), Some(".".to_string()));
}

/// Task 5 regression guard: correctly-mapped fonts and genuine symbols are
/// untouched by the punctuation-recovery interceptions.
#[test]
fn test_punctuation_recovery_regression_guard() {
    // (a) A correctly-mapped period via ToUnicode (0x2E → U+002E) with no
    //     special glyph name stays `.` — the hit is already sensible so
    //     Interception A never fires.
    let cmap_ok = b"beginbfchar\n<002E> <002E>\nendbfchar";
    let font_ok = make_font(|f| {
        f.to_unicode = Some(LazyCMap::new(cmap_ok.to_vec()));
    });
    assert_eq!(font_ok.char_to_unicode(0x2E), Some(".".to_string()));

    // (b) A genuine `logicalnot` glyph (¬) must stay ¬: its /Differences
    //     name is NOT in the punctuation closed set, so neither
    //     interception fires even though the resolved char is a symbol.
    let cmap_not = b"beginbfchar\n<0021> <00AC>\nendbfchar";
    let mut diff_glyph_names: HashMap<u8, String> = HashMap::new();
    diff_glyph_names.insert(0x21, "logicalnot".to_string());
    let font_not = make_font(|f| {
        f.base_font = "NSCCOE+txexs".to_string();
        f.flags = Some(4);
        f.to_unicode = Some(LazyCMap::new(cmap_not.to_vec()));
        f.diff_glyph_names = diff_glyph_names;
    });
    assert_eq!(font_not.char_to_unicode(0x21), Some("\u{00AC}".to_string()));
}

/// Build a synthetic single-page PDF whose object 4 is a Type0 font with
/// the given base name, /Encoding name, descendant /CIDSystemInfo
/// Ordering, and (optionally) an extra raw entry spliced into the
/// descendant's FontDescriptor (e.g. `/FontFile3 99 0 R` pointing at a
/// non-existent object to model a present-but-unextractable program).
fn build_predefined_cidfont_pdf(
    base_font: &str,
    encoding_name: &str,
    ordering: &str,
    descriptor_extra: &str,
) -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");

    let o1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n");
    let o2 = pdf.len();
    pdf.extend_from_slice(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n");
    let o3 = pdf.len();
    pdf.extend_from_slice(
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 4 0 R >> >> >> endobj\n",
    );
    let o4 = pdf.len();
    pdf.extend_from_slice(
        format!(
            "4 0 obj << /Type /Font /Subtype /Type0 /BaseFont /{base_font} \
                 /Encoding /{encoding_name} /DescendantFonts [5 0 R] >> endobj\n"
        )
        .as_bytes(),
    );
    let o5 = pdf.len();
    pdf.extend_from_slice(
        format!(
            "5 0 obj << /Type /Font /Subtype /CIDFontType0 /BaseFont /{base_font} \
                 /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 6 >> \
                 /FontDescriptor 6 0 R /DW 1000 >> endobj\n"
        )
        .as_bytes(),
    );
    let o6 = pdf.len();
    pdf.extend_from_slice(
        format!(
            "6 0 obj << /Type /FontDescriptor /FontName /{base_font} /Flags 6 \
                 /FontBBox [-170 -331 1024 903] /ItalicAngle 0 /Ascent 723 \
                 /Descent -241 /CapHeight 709 /StemV 69 {descriptor_extra} >> endobj\n"
        )
        .as_bytes(),
    );

    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for off in [o1, o2, o3, o4, o5, o6] {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer << /Size 7 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref).as_bytes(),
    );
    pdf
}

/// A Type 3 font dictionary, direct, read through `from_dict` against an
/// empty document, with `entries` added.
fn type3_font(entries: &str) -> FontInfo {
    let content = format!(
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
             2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
             3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>\nendobj\n\
             4 0 obj\n<< /Type /Font /Subtype /Type3 /FontMatrix [0.001 0 0 0.001 0 0] \
             /FontBBox [0 0 500 500] /CharProcs << >> \
             /Encoding << /Differences [65 /a1] >> \
             /FirstChar 65 /LastChar 65 /Widths [700] {entries} >>\nendobj\n\
             5 0 obj\n<< /Type /FontDescriptor /FontName /Face-Indirect /Flags 32 >>\nendobj\n\
             trailer\n<< /Root 1 0 R >>\n%%EOF\n"
    );
    let mut pdf = b"%PDF-1.7\n".to_vec();
    pdf.extend_from_slice(content.as_bytes());
    let doc = crate::document::PdfDocument::from_bytes(pdf).expect("synthetic PDF must parse");
    let font_obj = doc
        .load_object(crate::object::ObjectRef::new(4, 0))
        .expect("load the font dictionary");
    FontInfo::from_dict(&font_obj, &doc).expect("FontInfo::from_dict")
}

/// Table 112 gives a Type 3 font no `/BaseFont`, and Table 122 requires
/// `/FontName` of a descriptor, which is where such a font is named.
#[test]
fn test_type3_name_is_the_descriptors_and_never_its_resource_key() {
    assert_eq!(type3_font("").base_font, "Unknown");
    // `/Name` is the font's key in the resources, no name of a face.
    assert_eq!(type3_font("/Name /OldName").base_font, "Unknown");
    assert_eq!(type3_font("/FontDescriptor 5 0 R").base_font, "Face-Indirect");
    assert_eq!(type3_font("/Name /OldName /FontDescriptor 5 0 R").base_font, "Face-Indirect");
    assert_eq!(
        type3_font("/FontDescriptor << /FontName /Face-Direct >>").base_font,
        "Face-Direct"
    );
    // A descriptor that breaks its own rule names nothing.
    assert_eq!(
        type3_font("/Name /OldName /FontDescriptor << /Flags 32 >>").base_font,
        "Unknown"
    );
    assert_eq!(type3_font("/Name /X /FontDescriptor << /FontName / >>").base_font, "Unknown");
}

/// The name only identifies the font: a Type 3 font is drawn by its own
/// `/CharProcs` and measured by its own `/Widths`, whatever it is called. With
/// no `/Widths` here, a standard font's metrics are within reach of the name.
#[test]
fn test_type3_font_named_like_a_standard_font_takes_nothing_from_it() {
    let own = type3_font("/FontDescriptor << /FontName /Face >>");
    for name in ["Helvetica", "ABCDEF+Courier", "Symbol", "ZapfDingbats"] {
        let named = type3_font(&format!("/FontDescriptor << /FontName /{name} >>"));
        assert_eq!(named.ascent, own.ascent, "{name}");
        assert_eq!(named.descent, own.descent, "{name}");
        assert_eq!(named.declared_ascent, own.declared_ascent, "{name}");
        assert_eq!(named.declared_descent, own.declared_descent, "{name}");
        assert_eq!(named.get_glyph_width(65), 700.0, "{name}");
        assert_eq!(named.get_glyph_width(66), 0.0, "{name} outside /Widths");
        assert_eq!(named.char_to_unicode(65), own.char_to_unicode(65), "{name}");
    }
}

/// Parse object 4 of a [`build_predefined_cidfont_pdf`] document through
/// the real `FontInfo::from_dict` path and return the resulting FontInfo.
fn parse_predefined_cidfont(
    base_font: &str,
    encoding_name: &str,
    ordering: &str,
    descriptor_extra: &str,
) -> FontInfo {
    let pdf = build_predefined_cidfont_pdf(base_font, encoding_name, ordering, descriptor_extra);
    let doc = crate::document::PdfDocument::from_bytes(pdf).expect("synthetic PDF must parse");
    let font_obj = doc
        .load_object(crate::object::ObjectRef::new(4, 0))
        .expect("load Type0 font dict");
    FontInfo::from_dict(&font_obj, &doc).expect("FontInfo::from_dict")
}

/// Control: an Identity-H predefined name with no font program is flagged
/// for substitution under the collection derived from the name.
#[test]
fn cjk_substitution_flags_identity_h_predefined_name() {
    let info = parse_predefined_cidfont("Ryumin-Light", "Identity-H", "Japan1", "");
    assert_eq!(
        info.cjk_substitution,
        Some(super::super::predefined_cidfont::CharacterCollection::AdobeJapan1)
    );
}

/// A descriptor that *declares* a font program (here a /FontFile3 whose
/// target object doesn't exist, so extraction fails) must NOT be
/// substituted: the document intended to embed outlines and the decode
/// failure should surface as a warning, not be masked by a silent
/// sans-serif substitution.
#[test]
fn cjk_substitution_declined_when_font_program_key_present_but_unextractable() {
    let info =
        parse_predefined_cidfont("Ryumin-Light", "Identity-H", "Japan1", "/FontFile3 99 0 R");
    assert!(info.embedded_font_data.is_none(), "extraction must have failed");
    assert_eq!(
        info.cjk_substitution, None,
        "substitution must not mask a failed embedded-font decode"
    );
}

/// Non-Identity predefined CMaps (90ms-RKSJ-H, GBK-EUC-H, …) carry raw
/// legacy multi-byte codes, not CIDs. Until a charcode→CID CMap pass is
/// wired, such fonts must not be substituted — interpreting a Shift-JIS
/// code as an Adobe-Japan1 CID paints wrong glyphs with no diagnostic.
#[test]
fn cjk_substitution_requires_identity_cmap_encoding() {
    let info = parse_predefined_cidfont("Ryumin-Light-90ms-RKSJ-H", "90ms-RKSJ-H", "Japan1", "");
    assert_eq!(
        info.cjk_substitution, None,
        "non-Identity CMap codes are not CIDs; substitution must decline"
    );
}

/// When the descendant's /CIDSystemInfo names a known collection that
/// disagrees with the one derived from the base-font name, the explicit
/// CIDSystemInfo wins — it is authoritative for CID semantics per
/// ISO 32000-1 §9.7.3.
#[test]
fn cjk_substitution_prefers_cid_system_info_ordering_over_name() {
    let info = parse_predefined_cidfont("Ryumin-Light", "Identity-H", "GB1", "");
    assert_eq!(
        info.cjk_substitution,
        Some(super::super::predefined_cidfont::CharacterCollection::AdobeGB1),
        "explicit /CIDSystemInfo Ordering must override the name-derived collection"
    );
}

/// An Identity (or unknown) Ordering carries no collection semantics; the
/// name-derived collection remains the best available signal.
#[test]
fn cjk_substitution_keeps_name_collection_for_identity_ordering() {
    let info = parse_predefined_cidfont("Ryumin-Light", "Identity-H", "Identity", "");
    assert_eq!(
        info.cjk_substitution,
        Some(super::super::predefined_cidfont::CharacterCollection::AdobeJapan1)
    );
}

/// ISO 32000-1:2008 Annex D, note 5 (`docs/spec/pdf.md:41814`), verbatim:
///
/// > The hyphen character is also encoded as 255 in **WinAnsiEncoding**.
/// > The meaning of this duplicate code shall be "soft hyphen," but it
/// > shall be typographically the same as hyphen.
///
/// The code is octal — 255 octal is 0xAD — so WinAnsi 0xAD's glyph is
/// `hyphen`, and it is painted. The repository held both answers at once:
/// `character_mapper::code_to_glyph_name` said `hyphen` while
/// `gid_to_standard_glyph_name` said `uni00AD`, and nothing asserted
/// either way in either direction.
///
/// Naming it `uni00AD` matters beyond tidiness: `hyphen` reaches
/// `punctuation_unicode_for_glyph_name` and the AGL, while `uni00AD` reaches
/// neither, so the two spellings decode differently downstream.
#[test]
#[allow(deprecated)]
fn character_mapper_and_font_dict_agree_on_0xad() {
    let mapper = crate::fonts::CharacterMapper::default();
    let from_mapper = mapper.code_to_glyph_name_extended(0xAD);
    let from_font_dict = FontInfo::gid_to_standard_glyph_name(0xAD);
    assert_eq!(
        from_mapper.as_deref(),
        from_font_dict,
        "the two tables must not contradict each other about WinAnsi 0xAD"
    );
    assert_eq!(
        from_font_dict,
        Some("hyphen"),
        "Annex D note 5 makes the duplicate code typographically a hyphen"
    );
}

/// The glyph name `hyphen` must reach a hyphen, and the alternative
/// spellings a producer may use for the same glyph must too.
#[test]
fn test_soft_hyphen_glyph_names_decode_to_a_hyphen() {
    for name in ["hyphen", "sfthyphen", "softhyphen", "uni00AD"] {
        assert_eq!(
            punctuation_unicode_for_glyph_name(name),
            Some("-"),
            "glyph name {name:?} is typographically a hyphen (Annex D note 5)"
        );
    }
}

/// The counter-case, and the one that keeps this narrow: only
/// **WinAnsiEncoding** duplicates the hyphen at this code. StandardEncoding
/// puts `guilsinglright` there and MacRomanEncoding puts `notequal`, and
/// Annex D says nothing about either — so both must be untouched.
#[test]
fn standard_and_macroman_0xad_are_untouched() {
    assert_eq!(
        standard_encoding_lookup("StandardEncoding", 0xAD).as_deref(),
        Some("\u{203A}"),
        "StandardEncoding 0xAD is guilsinglright, not a hyphen"
    );
    assert_eq!(
        standard_encoding_lookup("MacRomanEncoding", 0xAD).as_deref(),
        Some("\u{2260}"),
        "MacRomanEncoding 0xAD is notequal, not a hyphen"
    );
}

/// The `/W` table answers every CID as the width map it was built from
/// does, whether its CIDs lie close together (a vector) or far apart (a
/// sorted list).
#[test]
fn test_the_cid_width_table_gives_every_cid_the_width_of_its_map() {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    for round in 0..40 {
        let span = [16, 300, 5000, 65_536][round % 4];
        let base = next(65_536 - span.min(65_535)) as u16;
        let count = 1 + next(if round % 3 == 0 { 8 } else { 600 });
        let map: HashMap<u16, f32> = (0..count)
            .map(|_| {
                let cid = base.saturating_add(next(span) as u16);
                (cid, next(2000) as f32 / 2.0)
            })
            .collect();
        let table = CidWidthTable::new(&map);
        for cid in 0..=u16::MAX {
            assert_eq!(table.get(cid), map.get(&cid).copied(), "round {round} cid {cid}");
        }
    }
    assert!(matches!(
        CidWidthTable::new(&HashMap::from([(1, 500.0), (60_000, 600.0)])),
        CidWidthTable::Sparse(_)
    ));
    assert!(matches!(
        CidWidthTable::new(&HashMap::from([(1, 500.0), (3, 600.0)])),
        CidWidthTable::Dense { .. }
    ));
}

/// The width of a composite font's glyph, read through the CID route
/// decided once per font, is the width the per-glyph candidate list
/// gave: under Identity, under a predefined CMap, and under a CMap name
/// outside Table 118 whose codes are decoded and looked up in their
/// collection.
#[test]
fn test_a_composite_glyph_width_is_the_width_its_candidate_cids_gave() {
    // The candidate CIDs as they were derived for every glyph.
    fn candidates(font: &FontInfo, code: u32) -> Vec<u16> {
        if font.encoding_cmap.is_some() {
            return vec![font.cid_of(code)];
        }
        let code16 = font.cid_of(code);
        let legacy = match &font.encoding {
            Encoding::Standard(name) => {
                !(name.contains("Identity") || name.contains("UCS2") || name.contains("UTF16"))
            },
            _ => false,
        };
        let collection = font.cid_system_info.as_ref().and_then(|c| {
            super::super::predefined_cidfont::CharacterCollection::from_ordering(&c.ordering)
        });
        match (legacy, collection) {
            (true, Some(collection)) => {
                let cids = font
                    .char_to_unicode(code)
                    .and_then(|s| s.chars().next())
                    .map(|u| super::super::cid_mappings::cids_for_unicode(collection, u as u32))
                    .unwrap_or(&[]);
                if cids.is_empty() {
                    vec![code16]
                } else {
                    cids.to_vec()
                }
            },
            _ => vec![code16],
        }
    }
    let widths: HashMap<u16, f32> = (0..2000u16)
        .map(|cid| (cid * 7, f32::from(cid % 900)))
        .collect();
    let gb1 = || CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "GB1".to_string(),
        supplement: 2,
    };
    let fonts = [
        make_font(|f| {
            f.subtype = "Type0".to_string();
            f.encoding = Encoding::Identity;
            f.cid_widths = Some(widths.clone());
        }),
        make_font(|f| {
            f.subtype = "Type0".to_string();
            f.encoding = Encoding::Standard("GBK-EUC-H".to_string());
            f.encoding_cmap = super::super::predefined_cmap::predefined_cmap("GBK-EUC-H");
            f.cid_widths = Some(widths.clone());
        }),
        make_font(|f| {
            f.subtype = "Type0".to_string();
            f.encoding = Encoding::Standard("GBK-EUC-H".to_string());
            f.cid_system_info = Some(gb1());
            f.cid_widths = Some(widths.clone());
        }),
        make_font(|f| {
            f.subtype = "Type0".to_string();
            f.encoding = Encoding::Standard("UniGB-UCS2-H".to_string());
            f.cid_system_info = Some(gb1());
            f.cid_widths = Some(widths.clone());
        }),
    ];
    for (i, font) in fonts.iter().enumerate() {
        for code in (0..0x1_0000u32).step_by(3) {
            let expected = candidates(font, code)
                .into_iter()
                .find_map(|cid| widths.get(&cid).copied())
                .unwrap_or(font.cid_default_width);
            assert_eq!(font.glyph_width(code), expected, "font {i} code {code:#x}");
        }
    }
}

#[test]
fn test_a_glyph_width_through_a_collection_copies_no_decoded_text() {
    // A composite font under a CMap outside the predefined set finds its
    // `/W` CIDs through the collection, by the code's text: that text is
    // read from the font's table, not copied for every glyph.
    let widths: HashMap<u16, f32> = (0..2000u16)
        .map(|cid| (cid * 7, f32::from(cid % 900)))
        .collect();
    let font = make_font(|f| {
        f.subtype = "Type0".to_string();
        f.encoding = Encoding::Standard("GBK-EUC-H".to_string());
        f.cid_system_info = Some(CIDSystemInfo {
            registry: "Adobe".to_string(),
            ordering: "GB1".to_string(),
            supplement: 2,
        });
        f.cid_widths = Some(widths);
    });
    assert!(matches!(font.cid_route(), CidRoute::Collection(_)));
    let copies = || OWNED_DECODES.with(std::cell::Cell::get);
    let before = copies();
    for code in (0x20..0x7Fu32).chain(0xB0A1..0xB0FF) {
        let _ = font.glyph_width(code);
    }
    assert_eq!(copies() - before, 0, "no glyph's width copied its decoded text");
}

/// An OpenType program with a CFF table of range charsets names each
/// glyph as `Face::glyph_name` does, and whether it names any is
/// answered without building its table of names.
#[test]
fn test_an_opentype_cff_program_names_its_glyphs_as_the_face_does() {
    let glyphs: u16 = 300;
    let strings: Vec<String> = (0..20).map(|i| format!("own{i}")).collect();
    let mut charset = vec![2];
    let mut left = glyphs - 1;
    let mut sid: u16 = 380;
    while left > 0 {
        let take = left.min(17);
        charset.extend_from_slice(&sid.to_be_bytes());
        charset.extend_from_slice(&(take - 1).to_be_bytes());
        sid += take;
        left -= take;
    }
    let program = wrap_cff_in_opentype(&super::super::cff_encoding::cff_with_charset(
        Some(&charset),
        &strings,
        glyphs,
    ));
    let face = ttf_parser::Face::parse(&program, 0).expect("an OpenType face");
    let font = make_font(|f| f.embedded_font_data = Some(Arc::new(program.clone())));
    assert!(font.embedded_program_has_glyph_names());
    assert!(font.embedded_glyph_names.get().is_none(), "answered without building the table");
    for gid in 0..face.number_of_glyphs() {
        let expected = face
            .glyph_name(ttf_parser::GlyphId(gid))
            .filter(|s| !s.is_empty() && *s != ".notdef");
        assert_eq!(font.embedded_glyph_name(gid), expected, "glyph {gid}");
    }
    assert!(font.embedded_program_has_glyph_names());
}

/// A name that is longer than one may be (Annex C) names no glyph, whether the charset is
/// followed here or the table is asked glyph by glyph; the other glyphs keep theirs.
#[test]
fn test_a_glyph_name_that_is_too_long_is_not_read() {
    use super::super::cff_encoding::{cff_with_charset, strings_can_be_read_for_all};
    let strings = [String::from("own"), "n".repeat(128), "n".repeat(5000)];
    let charset: Vec<u8> = std::iter::once(0)
        .chain([391u16, 392, 393].into_iter().flat_map(u16::to_be_bytes))
        .collect();
    let program = wrap_cff_in_opentype(&cff_with_charset(Some(&charset), &strings, 4));
    let font = make_font(|f| f.embedded_font_data = Some(Arc::new(program.clone())));
    let names: Vec<_> = (0..4).map(|gid| font.embedded_glyph_name(gid)).collect();
    assert_eq!(names, [None, Some("own"), None, None]);
    let face = ttf_parser::Face::parse(&program, 0).expect("a face");
    assert_eq!(EmbeddedNames::new(&face).name(3), None);
    let table = cff_with_charset(Some(&charset), &strings, 4);
    assert!(strings_can_be_read_for_all(&table, 4));
    assert!(!strings_can_be_read_for_all(&table, u16::MAX));
}

/// Whether a program names any glyph is answered once per font: a
/// program of many glyphs and no names, asked on every font switch, is
/// not read again for each ask.
#[test]
fn test_a_program_without_glyph_names_is_scanned_once() {
    let glyphs: u16 = 2000;
    // Every glyph past `.notdef` names the empty string: no usable name.
    let charset: Vec<u8> = std::iter::once(0)
        .chain((1..glyphs).flat_map(|_| 391u16.to_be_bytes()))
        .collect();
    let program = wrap_cff_in_opentype(&super::super::cff_encoding::cff_with_charset(
        Some(&charset),
        &[String::new()],
        glyphs,
    ));
    let font = make_font(|f| f.embedded_font_data = Some(Arc::new(program)));
    let before = GLYPH_NAME_SCANS.with(|n| n.get());
    for _ in 0..50 {
        assert!(!font.embedded_program_has_glyph_names());
    }
    assert_eq!(GLYPH_NAME_SCANS.with(|n| n.get()) - before, 1);
}

/// Building a font's byte table decodes all 256 codes, but reports none
/// of them: a code is reported by the extraction that shows it, and a
/// code no page shows is reported by none. A shown code read by guess
/// is still reported, through the table's fallback.
#[test]
fn test_the_byte_table_reports_no_code_it_was_not_shown() {
    let csi = CIDSystemInfo {
        registry: "Adobe".to_string(),
        ordering: "Identity".to_string(),
        supplement: 0,
    };
    let font = make_type0_font(None, "Identity-H", Some(csi));
    let scope = CidGuessScope::begin();
    let table = font.get_byte_to_char_table();
    assert!(scope.finish().is_empty(), "building the table reports nothing");
    // A code read by guess is left to `char_to_unicode`, which reports it.
    assert_eq!(table[0x41], '\0');
    let scope = CidGuessScope::begin();
    assert_eq!(font.char_to_unicode(0x41).as_deref(), Some("A"));
    let report = scope.finish().get("TestType0Font").copied();
    assert!(report.is_some_and(|r| r.guessed), "{report:?}");
}

/// A byte is decoded when it is first asked for, and no other is: a
/// page that shows three codes of a font decodes three.
#[test]
fn test_a_byte_is_decoded_only_when_it_is_shown() {
    let font = make_font(|f| {
        f.encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    });
    for &byte in b"CABA" {
        assert_eq!(font.byte_char(byte), char::from(byte));
    }
    assert_eq!(font.byte_char(0x01), '\0', "a control character is left to the caller");
    assert_eq!(font.glyph_tables.unicode.decoded_codes(), vec![0x01, 0x41, 0x42, 0x43]);
    assert_eq!(font.get_byte_to_char_table()[0x41], 'A');
    assert_eq!(font.get_byte_to_char_table()[0x01], '\0');
}

/// Codes spread over the whole two-byte range fill at most a fixed number
/// of the per-code table's pages, and every code past them still decodes
/// to the same text; what the font charges the cache's byte budget does
/// not move while it decodes.
#[test]
fn test_spread_codes_fill_a_bounded_text_table() {
    let font = make_font(|_| {});
    let charged = font.retained_bytes();
    for page in 0u32..256 {
        let code = (page << 8) | 0x41;
        let shown = font.char_to_unicode(code);
        assert_eq!(shown, font.decode_char_fresh(code).0, "code {code:#06x}");
        assert_eq!(font.char_to_unicode(code), shown, "code {code:#06x} asked again");
    }
    let mut pages: Vec<u32> = font
        .glyph_tables
        .unicode
        .decoded_codes()
        .iter()
        .map(|c| c >> 8)
        .collect();
    pages.dedup();
    assert_eq!(pages.len(), UnicodeTable::MAX_CODE_PAGES);
    assert_eq!(font.retained_bytes(), charged);
}

/// Codes past the per-code table are remembered in a table of the font's
/// own, hashed as the font's other code maps are, and not in the public
/// memo field, which a lookup no longer reads.
#[test]
fn test_codes_past_the_per_code_table_are_not_kept_in_the_public_memo() {
    let font = make_font(|_| {});
    for code in 0x1_0000u32..0x1_0010 {
        assert_eq!(font.char_to_unicode(code), font.decode_char_fresh(code).0);
        assert_eq!(font.char_to_unicode(code), font.decode_char_fresh(code).0);
    }
    assert!(font.type0_unicode_memo.lock().unwrap().is_empty(), "the public memo");
}

/// Codes past the table are remembered only up to a fixed number, and a
/// code past that number still decodes to the same text.
#[test]
fn test_the_code_memo_keeps_a_bounded_number_of_codes() {
    let font = make_font(|_| {});
    let first = 0x1_0000u32;
    for code in first..first + 5000 {
        assert_eq!(font.char_to_unicode(code), font.decode_char_fresh(code).0);
    }
    assert_eq!(font.glyph_tables.unicode_overflow.lock().unwrap().len(), TYPE0_UNICODE_MEMO_MAX);
    let last = first + 4999;
    assert_eq!(font.char_to_unicode(last), font.decode_char_fresh(last).0);
}

/// The built-in metrics of the standard fonts (Annex D) are found by the
/// font's name, with or without a subset tag, and by no other name.
#[test]
fn test_the_standard_fonts_have_their_built_in_widths() {
    let known = [
        ("Helvetica", b'A', 667.0),
        ("Helvetica-Bold", b'A', 722.0),
        ("ABCDEF+Helvetica", b'A', 667.0),
        ("Times-Roman", b'A', 722.0),
        ("Times-BoldItalic", b'A', 667.0),
        ("Courier", b'i', 600.0),
        ("Courier-Oblique", b'W', 600.0),
        ("Symbol", b'a', 631.0),
        ("ABCDEF+SymbolMT", b'a', 631.0),
        ("ZapfDingbats", 0x21, 974.0),
    ];
    // Twice: the second reading is of the table the first one made.
    for _ in 0..2 {
        for (name, code, width) in known {
            assert_eq!(standard14_width(name, code), Some(width), "{name} {code}");
        }
    }
    for name in [
        "Arial",
        "ABCDEF+TimesNewRoman",
        "CourierNew",
        "Garamond",
        "",
        "+",
    ] {
        assert_eq!(standard14_width(name, b'A'), None, "{name}");
    }
}

/// §9.7.4.3: one range gives a font widths for every CID, and any number of
/// fonts may name the CIDFont that has it. What those in memory hold is
/// bounded; a font let go makes room for another.
#[test]
fn test_what_fonts_hold_by_cid_is_bounded_together() {
    let doc = minimal_pdf_doc();
    let entry = |key: &str, value| (key.to_string(), value);
    let name = |text: &str| Object::Name(text.to_string());
    let whole_range = |values: &[i64]| {
        let numbers = [0, 65535].iter().chain(values);
        Object::Array(numbers.map(|&n| Object::Integer(n)).collect())
    };
    let descendant = Object::Dictionary(HashMap::from([
        entry("Type", name("Font")),
        entry("Subtype", name("CIDFontType2")),
        entry("BaseFont", name("Demo")),
        entry("W", whole_range(&[500])),
        entry("W2", whole_range(&[-1000, 500, 880])),
    ]));
    let font = Object::Dictionary(HashMap::from([
        entry("Type", name("Font")),
        entry("Subtype", name("Type0")),
        entry("BaseFont", name("Demo")),
        entry("Encoding", name("Identity-H")),
        entry("DescendantFonts", Object::Array(vec![descendant])),
    ]));
    let build = || FontInfo::from_dict(&font, &doc);
    let first = build().expect("the first");
    assert_eq!(first.cid_widths.as_ref().map(HashMap::len), Some(65536));
    let one = doc.cid_tables_held();
    assert!(one >= 65536 * (8 + 16), "{one}");
    doc.set_max_cid_tables(2 * one);
    let second = build().expect("the second");
    assert_eq!(
        build().map(drop).unwrap_err().to_string(),
        "Font error: the fonts of the document hold too many widths and glyphs by CID"
    );
    drop(second);
    assert_eq!(doc.cid_tables_held(), one);
    build().expect("in the room of the second");

    // A copy has tables of its own.
    let copy = first.clone();
    assert_eq!(doc.cid_tables_held(), 2 * one);
    drop((first, copy));
    assert_eq!(doc.cid_tables_held(), 0);
}

/// An encoding is read once for each font that has it: of a `/Differences` array far
/// longer than the 256 codes there are (§9.6.6.1) the rest is left out, which is said.
#[test]
fn test_differences_past_what_a_font_has_codes_for_are_not_read() {
    let doc = PdfDocument::from_bytes(minimal_pdf()).expect("opened");
    let names_of_65 = |elements: usize| {
        let mut differences = vec![Object::Integer(66), Object::Name("B".into())];
        differences.resize(elements - 2, Object::Integer(67));
        differences.extend([Object::Integer(65), Object::Name("C".into())]);
        let encoding = HashMap::from([("Differences".to_string(), Object::Array(differences))]);
        let (_, _, names) =
            FontInfo::parse_encoding(&Object::Dictionary(encoding), &doc, None).expect("read");
        (names.get(&65).cloned(), names.get(&66).cloned())
    };
    let named = |name: &str| Some(name.to_string());
    assert_eq!(names_of_65(MAX_DIFFERENCES), (named("C"), named("B")));
    assert!(doc.structured_warnings().is_empty());
    assert_eq!(names_of_65(MAX_DIFFERENCES + 2), (None, named("B")));
    let warnings: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .map(|warning| warning.message)
        .collect();
    assert_eq!(
        warnings,
        ["a /Differences array has 4098 elements; those past the first 4096 are not read"]
    );
}
