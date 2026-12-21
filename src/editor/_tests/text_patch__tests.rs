use super::*;
use crate::document::PdfDocument;

/// The parsed font object 5 of a small document whose font is `body`.
fn font_of(body: &str) -> Arc<FontInfo> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
        "<< >>".to_string(),
        body.to_string(),
    ];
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
    let doc = PdfDocument::from_bytes(pdf).expect("fixture opens");
    let font = doc
        .load_object(crate::object::ObjectRef::new(5, 0))
        .expect("font object");
    Arc::new(FontInfo::from_dict(&font, &doc).expect("font parses"))
}

fn helvetica() -> HashMap<String, Arc<FontInfo>> {
    let font = font_of(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    HashMap::from([("F1".to_string(), font)])
}

fn shown(bytes: &[u8]) -> Vec<Vec<u8>> {
    parse_content_stream(bytes)
        .expect("parses")
        .into_iter()
        .flat_map(|op| match op {
            Operator::Tj { text } => vec![text],
            Operator::TJ { array } => array
                .into_iter()
                .filter_map(|e| match e {
                    TextElement::String(s) => Some(s),
                    TextElement::Offset(_) => None,
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect()
}

#[test]
fn test_common_affixes_leave_the_changed_middle() {
    assert_eq!(common_affixes("Hello World", "Hello Earth"), (6, 0));
    assert_eq!(common_affixes("abcde", "abXde"), (2, 2));
    assert_eq!(common_affixes("aa", "aaa"), (2, 0));
    assert_eq!(common_affixes("same", "same"), (4, 0));
}

#[test]
fn test_only_the_changed_glyphs_are_rewritten() {
    let out = replace_text_in_stream(
        b"BT /F1 12 Tf (Hello World) Tj ET",
        &helvetica(),
        "Hello World",
        "Hello Earth",
    )
    .expect("replace");
    assert_eq!(out.replacements, 1);
    assert_eq!(shown(&out.bytes), vec![b"Hello Earth".to_vec()]);
}

#[test]
fn test_every_occurrence_in_every_operator_is_replaced() {
    let out = replace_text_in_stream(
        b"BT /F1 12 Tf (aXb aXb) Tj [(aX) 10 (b)] TJ ET",
        &helvetica(),
        "aXb",
        "aYb",
    )
    .expect("replace");
    // Two in the Tj, one in the TJ; the TJ's displacement lies outside
    // the changed middle and stays.
    assert_eq!(out.replacements, 3);
    assert_eq!(shown(&out.bytes), vec![b"aYb aYb".to_vec(), b"aY".to_vec(), b"b".to_vec()]);
}

#[test]
fn test_the_font_in_force_follows_the_graphics_state_stack() {
    let mut fonts = helvetica();
    fonts.insert(
        "F2".to_string(),
        font_of("<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"),
    );
    // After Q the font is F1 again; the Tj is shown in F1.
    let out =
        replace_text_in_stream(b"BT /F1 12 Tf q /F2 9 Tf Q (one) Tj ET", &fonts, "one", "two")
            .expect("replace");
    assert_eq!(shown(&out.bytes), vec![b"two".to_vec()]);
}

#[test]
fn test_a_character_outside_the_encoding_is_an_encode_error() {
    let err =
        replace_text_in_stream(b"BT /F1 12 Tf (abc) Tj ET", &helvetica(), "abc", "a\u{4e2d}c")
            .expect_err("no code");
    assert!(matches!(err, Error::Encode(_)), "{err:?}");
}

#[test]
fn test_a_match_split_across_operators_is_refused() {
    let err = replace_text_in_stream(b"BT /F1 12 Tf (ab) Tj (cd) Tj ET", &helvetica(), "bc", "xx")
        .expect_err("split");
    assert!(err.to_string().contains("split"), "{err}");
}

#[test]
fn test_text_that_is_absent_and_an_empty_search_are_errors() {
    let fonts = helvetica();
    assert!(replace_text_in_stream(b"BT /F1 12 Tf (abc) Tj ET", &fonts, "zzz", "y").is_err());
    assert!(replace_text_in_stream(b"BT /F1 12 Tf (abc) Tj ET", &fonts, "", "y").is_err());
}

#[test]
fn test_pure_insertion_and_pure_deletion_are_replacements_too() {
    let fonts = helvetica();
    let ins =
        replace_text_in_stream(b"BT /F1 12 Tf (ab) Tj ET", &fonts, "ab", "aXb").expect("insertion");
    assert_eq!(shown(&ins.bytes), vec![b"aXb".to_vec()]);
    let del =
        replace_text_in_stream(b"BT /F1 12 Tf (aXb) Tj ET", &fonts, "aXb", "ab").expect("deletion");
    assert_eq!(shown(&del.bytes), vec![b"ab".to_vec()]);
}

#[test]
fn test_other_operators_survive_the_rewrite() {
    let out = replace_text_in_stream(
        b"q 1 0 0 rg 0 0 5 5 re f Q BT /F1 12 Tf 1 0 0 1 10 20 Tm (x) Tj ET",
        &helvetica(),
        "x",
        "y",
    )
    .expect("replace");
    let ops = parse_content_stream(&out.bytes).expect("parses");
    assert!(ops.iter().any(|o| matches!(o, Operator::Rectangle { .. })));
    assert!(ops
        .iter()
        .any(|o| matches!(o, Operator::Tm { e, f, .. } if *e == 10.0 && *f == 20.0)));
}

#[test]
fn test_a_stream_of_forty_thousand_show_operators_is_handled_in_bounded_time() {
    let mut content = b"BT /F1 12 Tf ".to_vec();
    for _ in 0..40_000 {
        content.extend_from_slice(b"(ab) Tj ");
    }
    content.extend_from_slice(b"ET");
    let start = crate::test_clock::thread_cpu();
    let out = replace_text_in_stream(&content, &helvetica(), "ab", "ba").expect("replace");
    assert_eq!(out.replacements, 40_000);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(start) < std::time::Duration::from_secs(20),
        "{:?}",
        crate::test_clock::thread_cpu().saturating_sub(start)
    );
}

#[test]
fn test_a_subset_font_offers_only_the_codes_the_page_shows() {
    // The producer kept the /Widths of the glyphs it dropped from the
    // subset: a width says nothing about a glyph being there.
    let widths = vec!["500"; 95].join(" ");
    let font = font_of(&format!(
        "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Test /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
    ));
    let fonts = HashMap::from([("F1".to_string(), font)]);
    let content = b"BT /F1 12 Tf (ab) Tj ET";
    let ok = replace_text_in_stream(content, &fonts, "ab", "ba").expect("shown codes");
    assert_eq!(shown(&ok.bytes), vec![b"ba".to_vec()]);
    let err = replace_text_in_stream(content, &fonts, "ab", "az").expect_err("z never shown");
    assert!(matches!(err, Error::Encode(_)), "{err:?}");
}

/// Holding the following text in place writes the advance difference as a
/// TJ displacement after the replacement: Helvetica's "W" is 944 units and
/// "i" 222, so "i" -> "W" at 12 pt with Tc 1 is (944 - 222) + 0 (the same
/// glyph count) = 722 thousandths. A Tj becomes a TJ and a ' becomes T* TJ;
/// a replacement of the same advance needs no displacement and keeps the
/// operator.
#[test]
fn test_keeping_the_following_text_writes_the_advance_difference() {
    let keep = |content: &[u8], find: &str, replace: &str| {
        let out = replace_text_in_stream_with(
            content,
            &helvetica(),
            find,
            replace,
            TextEditLayout::KeepFollowingText,
        )
        .unwrap();
        parse_content_stream(&out.bytes).unwrap()
    };
    let ops = keep(b"BT /F1 12 Tf 1 Tc (aib) Tj ET", "i", "W");
    let array = ops
        .iter()
        .find_map(|op| match op {
            Operator::TJ { array } => Some(array.clone()),
            _ => None,
        })
        .expect("the Tj is written as a TJ");
    let offsets: Vec<f32> = array
        .iter()
        .filter_map(|e| match e {
            TextElement::Offset(n) => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(offsets.len(), 1, "{array:?}");
    assert!((offsets[0] - 722.0).abs() < 0.01, "{offsets:?}");

    let ops = keep(b"BT /F1 12 Tf 14 TL (aib) ' ET", "i", "W");
    let at = ops
        .iter()
        .position(|op| matches!(op, Operator::TStar))
        .expect("T*");
    assert!(matches!(ops[at + 1], Operator::TJ { .. }), "{ops:?}");

    // "i" -> "l": both 222 units, nothing to hold.
    let ops = keep(b"BT /F1 12 Tf (aib) Tj ET", "i", "l");
    assert!(ops.iter().any(|op| matches!(op, Operator::Tj { .. })), "{ops:?}");
}

#[test]
fn test_one_operator_with_many_matches_is_written_in_one_pass() {
    let n = 200_000usize;
    let mut content = b"BT /F1 12 Tf (".to_vec();
    content.extend(std::iter::repeat_n(b'a', n));
    content.extend_from_slice(b") Tj ET");
    let out = replace_text_in_stream(&content, &helvetica(), "a", "b").expect("replace");
    assert_eq!(out.replacements, n);
    // Every glyph and every new code is visited once: no per-match copy
    // of the rest of the string.
    assert!(out.work <= 2 * n + 16, "work {} for {n} matches", out.work);
    assert!(shown(&out.bytes)[0].iter().all(|&b| b == b'b'));
}

#[test]
fn test_a_malformed_string_fails_only_an_edit_that_is_about_it() {
    let font = font_of(
        "<< /Type /Font /Subtype /Type0 /BaseFont /T /Encoding /Identity-H \
             /DescendantFonts [<< /Type /Font /Subtype /CIDFontType2 /BaseFont /T \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>] >>",
    );
    let fonts = HashMap::from([("F1".to_string(), font)]);
    // An odd-length show, and a well-formed one: an edit that finds its
    // text only in the well-formed one is not stopped by the other.
    let content = b"BT /F1 12 Tf <000100020003> Tj <0001> Tj ET";
    let probe = replace_text_in_stream(content, &fonts, "zzz", "y");
    assert!(probe.is_err());
    assert!(!probe
        .expect_err("absent")
        .to_string()
        .contains("odd length"));
}

/// A program reading that finds none of the page's shown codes is not
/// trusted; one that finds some of them is.
#[test]
fn test_a_glyph_reading_with_none_of_the_shown_codes_is_not_trusted() {
    let seen: BTreeSet<u16> = [65u16, 66].into_iter().collect();
    let mut none = Box::new([false; 256]);
    none[90] = true;
    assert!(trusted_glyph_codes(Some(none), &seen).is_none());
    let mut some = Box::new([false; 256]);
    some[65] = true;
    assert!(trusted_glyph_codes(Some(some), &seen).is_some());
    assert!(trusted_glyph_codes(None, &seen).is_none());
    let empty = BTreeSet::new();
    assert!(trusted_glyph_codes(Some(Box::new([false; 256])), &empty).is_some());
}
