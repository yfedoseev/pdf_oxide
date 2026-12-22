/// The ASCII and sub-Hebrew shortcuts answer as the class table does for
/// every character.
#[test]
fn test_the_character_class_shortcuts_agree_with_the_class_table() {
    for cp in 0..=0x10FFFFu32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let class = unicode_bidi::bidi_class(c);
        let rtl = matches!(class, unicode_bidi::BidiClass::R | unicode_bidi::BidiClass::AL);
        let ltr = c.is_alphabetic() && matches!(class, unicode_bidi::BidiClass::L);
        assert_eq!(is_strong_rtl(c), rtl, "{cp:#x}");
        assert_eq!(is_strong_ltr(c), ltr, "{cp:#x}");
    }
}

#[test]
fn test_an_ascii_page_counts_its_letters_as_left_to_right() {
    assert!(!page_reads_right_to_left(["Hello, world 123"]));
    assert!(page_reads_right_to_left(["a \u{05D0}\u{05D1}\u{05D2}"]));
}

/// A right-to-left line's runs come back in logical order: its words
/// right to left, an embedded left-to-right word or number of any
/// script kept whole and in place.
#[test]
fn test_a_right_to_left_line_takes_its_logical_order() {
    // Visual: the last logical word stands leftmost.
    let visual = ["والنهر", " ", "Москва", " ", "المدينة"];
    let order = logical_order_of_line(&visual).unwrap();
    let logical: Vec<&str> = order.iter().map(|&i| visual[i]).collect();
    assert_eq!(logical, ["المدينة", " ", "Москва", " ", "والنهر"]);
    // Figures in a right-to-left row read cell by cell from the right.
    let visual = ["49", " ", "36", " ", "23", " ", "הגן"];
    let order = logical_order_of_line_on_page(&visual, Some(true)).unwrap();
    let logical: Vec<&str> = order.iter().map(|&i| visual[i]).collect();
    assert_eq!(logical, ["הגן", " ", "23", " ", "36", " ", "49"]);
    // A number beside a left-to-right word goes with it (W7).
    let visual = ["העיר", " ", "PDF", " ", "2023", " ", "הנהר"];
    let order = logical_order_of_line_on_page(&visual, Some(true)).unwrap();
    let logical: Vec<&str> = order.iter().map(|&i| visual[i]).collect();
    assert_eq!(logical, ["הנהר", " ", "PDF", " ", "2023", " ", "העיר"]);
    // Two left-to-right words keep their own order.
    let visual = ["והנהר", " ", "New", " ", "York", " ", "העיר"];
    let order = logical_order_of_line(&visual).unwrap();
    let logical: Vec<&str> = order.iter().map(|&i| visual[i]).collect();
    assert_eq!(logical, ["העיר", " ", "New", " ", "York", " ", "והנהר"]);
    // A left-to-right line is left alone.
    assert!(logical_order_of_line(&["the", " ", "river", " ", "הנהר"]).is_none());
    // On a left-to-right page a quoted right-to-left phrase is turned
    // round in its place; on a right-to-left page the whole line is.
    let quote = ["what", " ", "is", " ", "והנהר", " ", "העיר"];
    let order = logical_order_of_line_on_page(&quote, Some(false)).unwrap();
    let logical: Vec<&str> = order.iter().map(|&i| quote[i]).collect();
    assert_eq!(logical, ["what", " ", "is", " ", "העיר", " ", "והנהר"]);
    assert!(logical_order_of_line_on_page(&quote, Some(true)).is_some());
}

/// A line's own ends say its direction where only one reading fits
/// (UAX #9 P2, P3); the page's only breaks a tie.
#[test]
fn test_a_line_takes_its_direction_from_its_ends() {
    // An English line holding one Arabic word, on a right-to-left page.
    let visual = [
        "The word ",
        "\u{0633}\u{0644}\u{0627}\u{0645}",
        " means peace.",
    ];
    let logical: Vec<&str> = logical_order_of_line_on_page(&visual, Some(true))
        .map_or(visual.to_vec(), |o| o.iter().map(|&i| visual[i]).collect());
    assert_eq!(logical, visual);
    // An Arabic line beginning (at its right) with Arabic and ending (at
    // its left) with an English phrase: both readings fit; the page's
    // direction decides.
    let visual = [
        "New",
        " ",
        "York",
        " ",
        "\u{0645}\u{062F}\u{064A}\u{0646}\u{0629}",
    ];
    let order = logical_order_of_line_on_page(&visual, Some(true)).unwrap();
    let logical: Vec<&str> = order.iter().map(|&i| visual[i]).collect();
    assert_eq!(
        logical,
        [
            "\u{0645}\u{062F}\u{064A}\u{0646}\u{0629}",
            " ",
            "New",
            " ",
            "York"
        ]
    );
}

#[test]
fn test_direction_is_read_from_the_bidi_class() {
    for c in ['a', 'я', 'α', '河', 'ก', 'क'] {
        assert!(is_strong_ltr(c) && !is_strong_rtl(c), "{c}");
    }
    for c in ['א', 'ب', 'ܐ'] {
        assert!(is_strong_rtl(c) && !is_strong_ltr(c), "{c}");
    }
    for c in ['1', '٣', ' ', '.'] {
        assert!(!is_strong_ltr(c) && !is_strong_rtl(c), "{c}");
    }
}

use super::*;

/// L2 undone: a right-to-left line's left-to-right runs keep their order;
/// a left-to-right line reverses only its right-to-left runs.
#[test]
fn test_visual_to_logical_keeps_ltr_runs() {
    // Right-to-left paragraph with a Latin word and a number.
    assert_eq!(
        visual_to_logical("\u{062F}\u{0634} PDF \u{0645}\u{0627}\u{0644}\u{0633} 2009"),
        "2009 \u{0633}\u{0644}\u{0627}\u{0645} PDF \u{0634}\u{062F}"
    );
    // Two Latin words in one run keep their order and the space between.
    assert_eq!(
        visual_to_logical(
            "\u{06CC}\u{0627}\u{0631}\u{0628} Open Source \u{0632}\u{0627} \
                 \u{0631}\u{06A9}\u{0634}\u{062A}"
        ),
        "\u{062A}\u{0634}\u{06A9}\u{0631} \u{0627}\u{0632} Open Source \
             \u{0628}\u{0631}\u{0627}\u{06CC}"
    );
    // A line mostly Latin is a left-to-right paragraph: its Persian words
    // are reversed in place.
    assert_eq!(
        visual_to_logical("\u{0628}\u{0631} Open Source \u{0627}\u{0632}"),
        "\u{0631}\u{0628} Open Source \u{0632}\u{0627}"
    );
    // Left-to-right paragraph: only the Persian word reverses.
    assert_eq!(
        visual_to_logical("Problem of \"\u{0647}\u{0698}\u{06CC}\u{0648}\" fix too."),
        "Problem of \"\u{0648}\u{06CC}\u{0698}\u{0647}\" fix too."
    );
    // Nothing right-to-left: unchanged.
    assert_eq!(visual_to_logical("plain text 42"), "plain text 42");
    // All right-to-left: as the plain reversal.
    assert_eq!(
        visual_to_logical("\u{05D0}\u{05D1} 12"),
        reverse_rtl_keep_numbers("\u{05D0}\u{05D1} 12")
    );
}

/// UAX #9 W5: a terminator touching a number belongs to it.
///
/// "A sequence of European terminators adjacent to European numbers changes
/// to all European numbers." So the sign keeps the side of the digits it
/// was drawn on. Without this a visual-order `50%` in a right-to-left
/// paragraph came back as `%50` — the sign left its number.
#[test]
fn test_a_terminator_stays_with_its_number() {
    for (input, want) in [
        ("50%", "50%"),
        ("$50", "$50"),
        ("50°", "50°"),
        ("€99", "€99"),
    ] {
        assert_eq!(
            reverse_rtl_keep_numbers(input),
            want,
            "{input:?}: the sign must keep the side of the digits it was drawn on"
        );
    }
}

/// **The counter-case, and the one the fix could most easily break.**
///
/// Separators follow a DIFFERENT rule from terminators: they join a number
/// only *between* two digits. So the grouping comma in `1,000` is part of
/// the number, and a TRAILING comma is an ordinary neutral that still
/// reverses. Absorbing separators the way W5 absorbs terminators would fix
/// nothing and corrupt text that is correct today.
#[test]
fn test_separators_still_follow_their_own_rule() {
    assert_eq!(reverse_rtl_keep_numbers("1,000"), "1,000", "internal comma stays");
    assert_eq!(reverse_rtl_keep_numbers("3.14"), "3.14", "internal point stays");
    // A trailing separator is a neutral: it moves to the front on reversal.
    assert_eq!(
        reverse_rtl_keep_numbers("1,000,"),
        ",1,000",
        "a trailing comma is not part of the number and still reverses"
    );
}

/// W4 joins two numbers of one type: a separator between digits of two types is
/// a neutral, so the two numbers change places around it.
#[test]
fn test_a_separator_between_digits_of_two_types_joins_no_number() {
    assert_eq!(
        reverse_rtl_keep_numbers("12\u{060C}\u{0661}\u{0662}"),
        "\u{0661}\u{0662}\u{060C}12"
    );
    assert_eq!(reverse_rtl_keep_numbers("12,\u{06F1}\u{06F2}"), "12,\u{06F1}\u{06F2}");
}

/// U+060C has the class CS: W4 keeps it inside a number when digits stand
/// on both its sides, and elsewhere it is a neutral like any other.
#[test]
fn test_the_arabic_comma_joins_digits_as_the_other_common_separators_do() {
    let number = "\u{0664}\u{060C}\u{0661}\u{0667}\u{0666}";
    assert_eq!(reverse_rtl_keep_numbers(number), number);
    assert_eq!(reverse_rtl_keep_numbers("4\u{060C}176"), "4\u{060C}176");
    assert_eq!(
        reverse_rtl_keep_numbers("\u{0661}\u{0662}\u{060C}"),
        "\u{060C}\u{0661}\u{0662}",
        "after the last digit it is a neutral and reverses"
    );
    assert_eq!(
        reverse_rtl_keep_numbers("\u{0628}\u{060C}\u{0627}"),
        "\u{0627}\u{060C}\u{0628}",
        "between letters it is a neutral and reverses"
    );
}

/// Plain text with no number run reverses exactly as before.
#[test]
fn test_text_without_numbers_is_untouched_by_the_change() {
    assert_eq!(reverse_rtl_keep_numbers("abc"), "cba");
    assert_eq!(reverse_rtl_keep_numbers(""), "");
    assert_eq!(reverse_rtl_keep_numbers("%"), "%", "a lone terminator is just a char");
}

fn looks_rtl_pure_ascii_is_false() {
    assert!(!looks_rtl("hello world"));
    assert!(!looks_rtl(""));
}

#[test]
fn reverse_keep_numbers_digit_free_is_plain_reversal() {
    // No digits → byte-identical to chars().rev() so digit-free RTL
    // (the corpus-validated path) is untouched.
    for s in ["الثدييات", "שלום", "ab-cd!", ""] {
        let plain: String = s.chars().rev().collect();
        assert_eq!(reverse_rtl_keep_numbers(s), plain, "changed digit-free {s:?}");
    }
}

#[test]
fn reverse_keep_numbers_preserves_year() {
    // Visual-order Hebrew "ל-2009," → logical "ל-2009," (digits stay 2009,
    // a plain reversal would emit 9002). Visual input is the rendered order.
    assert_eq!(reverse_rtl_keep_numbers(",2009-ל"), "ל-2009,");
}

#[test]
fn reverse_keep_numbers_keeps_internal_separators() {
    // Thousands / decimal separators between digits stay with the number.
    assert_eq!(reverse_rtl_keep_numbers(",1,000-ל"), "ל-1,000,");
    assert_eq!(reverse_rtl_keep_numbers("3.14-ל"), "ל-3.14");
}

#[test]
fn looks_rtl_arabic_is_true() {
    assert!(looks_rtl("مرحبا"));
    // Mixed line containing any RTL char is true.
    assert!(looks_rtl("year 2024 عام"));
}

#[test]
fn looks_rtl_hebrew_is_true() {
    assert!(looks_rtl("שלום"));
}

#[test]
fn reorder_pure_ltr_is_identity() {
    let s = "Hello, world!";
    assert_eq!(reorder_visual_to_logical(s), s);
}

/// D7-fix documentation — `reorder_visual_to_logical` assumes the
/// input is in *visual* order and converts to logical. PDFs vary:
/// some store visual order (Arabic news papers, certain Acrobat
/// outputs) and some store logical order (most modern publishers,
/// a Hebrew reference file drawn right to left). Callers MUST
/// know which case they are in. The default markdown converter
/// no longer invokes this function for that reason — see
/// pipeline::converters::markdown.rs RTL emphasis-cleanup block.
/// This test pins the asymmetric behaviour as a contract.
#[test]
fn reorder_is_a_visual_to_logical_converter_not_idempotent() {
    let logical_hebrew = "בנימין";
    let after_first = reorder_visual_to_logical(logical_hebrew);
    // First call REVERSES (treating input as visual).
    assert_ne!(after_first, logical_hebrew);
    // Second call reverses again — back to the original.
    let after_second = reorder_visual_to_logical(&after_first);
    assert_eq!(after_second, logical_hebrew);
}

/// D7 RED — A visual-order Arabic line with embedded English
/// numerals must come back in logical order with the numerals
/// preserved in their natural reading direction. Reproduces the
/// `right_to_left_02` fixture pattern.
#[test]
fn reorder_arabic_with_numerals_keeps_digits_logical() {
    // Visual order (as PDF emits): "كان 2024 جيدا عام" reversed
    // for the Arabic runs, with "2024" embedded inline.
    // Logical (Unicode code-point) order: "عام 2024 كان جيدا".
    let logical = "عام 2024 كان جيدا";
    // Round-trip: reordering already-logical text should leave it
    // unchanged (the BiDi algorithm is idempotent on logical
    // strings whose paragraph direction matches the dominant
    // strong character).
    let result = reorder_visual_to_logical(logical);
    // Numerals must still be `2024`, not `4202`, regardless of the
    // surrounding RTL runs.
    assert!(result.contains("2024"), "expected `2024` in reordered line, got {:?}", result);
    // Length is preserved (no characters dropped or duplicated).
    assert_eq!(result.chars().count(), logical.chars().count());
}

#[test]
fn paragraph_is_rtl_for_arabic() {
    assert!(paragraph_is_rtl("هذا نص عربي"));
}

#[test]
fn paragraph_is_not_rtl_for_pure_english() {
    assert!(!paragraph_is_rtl("This is English"));
}

/// `looks_rtl` and `crate::text::rtl_detector::is_rtl_text` must
/// agree on every codepoint, since the bidi module delegates to
/// the detector. Pin the parity to catch any future drift in
/// either direction.
#[test]
fn looks_rtl_delegates_to_rtl_detector() {
    for cp in [
        // Edges of every supported block.
        0x058F, 0x0590, 0x05FF, 0x0600, 0x0633, 0x06FF, 0x0700, 0x074F, 0x0750, 0x077F, 0x0780,
        0x08A0, 0x08FF, 0x0900, 0xFB4F, 0xFB50, 0xFDFF, 0xFE00, 0xFE70, 0xFEFE, 0xFEFF, 0xFF00,
    ] {
        if let Some(c) = char::from_u32(cp) {
            let s = c.to_string();
            let bidi_says = looks_rtl(&s);
            let detector_says = crate::text::rtl_detector::is_rtl_text(cp);
            assert_eq!(
                bidi_says, detector_says,
                "U+{:04X}: looks_rtl={} but rtl_detector::is_rtl_text={}",
                cp, bidi_says, detector_says
            );
        }
    }
}

/// `paragraph_is_rtl` must reflect the *dominant* paragraph
/// direction (per UAX #9 §3.3.1 — the level of the first strong
/// character). A paragraph led by an LTR token but with RTL
/// chars further in (e.g. `Foo بار 1`) is logically LTR and
/// must not report as RTL just because some RTL characters
/// appear later. Earlier impl returned true on any string
/// containing RTL chars, conflating with `looks_rtl`.
#[test]
fn paragraph_is_rtl_respects_dominant_direction() {
    // Dominant LTR (first strong char is Latin) → false.
    assert!(!paragraph_is_rtl("Foo بار 1"));
    // Dominant RTL (first strong char is Arabic) → true.
    assert!(paragraph_is_rtl("بار Foo 1"));
}

/// D7 coverage — the looks_rtl quick-check spans every RTL Unicode
/// block we declare support for. Used as the converter's gate, so
/// any block we miss here would entirely bypass the bidi pass for
/// that script.
#[test]
fn looks_rtl_covers_all_supported_blocks() {
    let cases: &[(u32, &str)] = &[
        (0x0590, "Hebrew start"),
        (0x05F4, "Hebrew end-ish"),
        (0x0600, "Arabic start"),
        (0x06FF, "Arabic end"),
        (0x0750, "Arabic Supplement start"),
        (0x077F, "Arabic Supplement end"),
        (0x08A0, "Arabic Extended-A start"),
        (0x08FF, "Arabic Extended-A end"),
        (0xFB50, "Arabic Presentation Forms-A start"),
        (0xFDFF, "Arabic Presentation Forms-A end"),
        (0xFE70, "Arabic Presentation Forms-B start"),
        (0xFEFC, "Arabic Presentation Forms-B last letter"),
    ];
    for (cp, name) in cases {
        if let Some(c) = char::from_u32(*cp) {
            let s = c.to_string();
            assert!(looks_rtl(&s), "looks_rtl({:?} {}) should be true", s, name);
        }
    }
}

/// U+FEFF ends the Arabic Presentation Forms-B block but is not one of
/// its letters: its bidirectional class is BN (UAX #9), so it neither
/// starts a right-to-left run nor makes a line right-to-left.
#[test]
fn zero_width_no_break_space_has_no_direction() {
    use crate::text::rtl_detector::{is_arabic_presentation_form, is_rtl_text};
    assert!(!is_rtl_text(0xFEFF));
    assert!(is_rtl_text(0xFEFC), "the last Forms-B letter");
    assert!(!is_arabic_presentation_form(0xFEFF));
    assert!(matches!(classify('\u{FEFF}'), CharDir::Neutral));
    assert!(!looks_rtl("| \u{FEFF} | x |"));
    assert_eq!(wrap_rtl_isolates("| \u{FEFF} |  |", false), "| \u{FEFF} |  |");
    assert_eq!(wrap_rtl_isolates("AB12\u{FEFF}", false), "AB12\u{FEFF}");
}

/// D7 negative coverage — characters that LOOK like they could be
/// RTL but are actually neutral or LTR (CJK, math, common
/// punctuation, the BOM area near U+FEFF).
#[test]
fn looks_rtl_rejects_neutral_and_cjk() {
    for s in [
        "中文",   // CJK
        "日本語", // Japanese
        "α β γ",  // Greek (LTR)
        "1234567890",
        "!@#$%^&*()",
        "café",
        "naïve",
    ] {
        assert!(!looks_rtl(s), "looks_rtl({:?}) should be false", s);
    }
}

/// D7 coverage — reorder is byte-stable for pure-ASCII strings of
/// many shapes (no RTL means identity).
#[test]
fn reorder_pure_ltr_identity_extras() {
    for s in [
        "",
        "a",
        "Hello, world!",
        "Multi-line\nstays unchanged",
        "Numbers: 1234 5678",
        "Symbols: !@#$%^&*",
        "Whitespace   between   words",
    ] {
        assert_eq!(reorder_visual_to_logical(s), s, "identity broken on {:?}", s);
    }
}

/// D7 coverage — reorder preserves character count and never drops
/// or duplicates content. Property-style spot-check across mixed
/// inputs.
#[test]
fn reorder_preserves_character_count() {
    for s in [
        "عربي",
        "هذا نص عربي للاختبار",
        "year 2024 عام جيد",
        "שלום world",
        "Mixed: عربي + 123 + Latin",
    ] {
        let out = reorder_visual_to_logical(s);
        assert_eq!(
            out.chars().count(),
            s.chars().count(),
            "char count changed: {:?} -> {:?}",
            s,
            out
        );
    }
}

/// D7 coverage — embedded LTR runs (English brand names, codes)
/// inside an Arabic paragraph survive intact in the output. The
/// English token must still be findable as a contiguous substring,
/// not reversed.
#[test]
fn reorder_keeps_embedded_ltr_token_contiguous() {
    let line = "هذا منتج Microsoft الجديد";
    let result = reorder_visual_to_logical(line);
    assert!(
        result.contains("Microsoft"),
        "embedded LTR token reversed: {:?} -> {:?}",
        line,
        result
    );
}

/// D7 coverage — paragraph_is_rtl agrees with looks_rtl on edge
/// cases (empty string, whitespace, mixed-script).
#[test]
fn paragraph_is_rtl_edges() {
    assert!(!paragraph_is_rtl(""));
    assert!(!paragraph_is_rtl("   "));
    assert!(!paragraph_is_rtl("123 456"));
    // Mixed but RTL-dominated.
    assert!(paragraph_is_rtl("نص with English"));
}

// ==========================================================================
// reorder_mixed_rtl_line — whole-line UAX #9 §3.3.4 embedded-LTR pass
// ==========================================================================

/// The motivating BidiSample case: a confidently-RTL date line that
/// mixes Latin (`april`), European numerals (`1434`/`14`) and an
/// Arabic-Indic numeral run (`٤٣٤١`). The embedded LTR sub-runs must
/// read left-to-right and keep their relative position within the
/// line; char count is preserved (output is a permutation).
#[test]
fn reorder_mixed_rtl_line_date_keeps_ltr_subruns_left_to_right() {
    let line = "14 april 1434 ٤٣٤١";
    let out = reorder_mixed_rtl_line(line);
    // Embedded LTR tokens stay left-to-right (not reversed).
    assert!(out.contains("1434"), "`1434` reversed/lost: {:?} -> {:?}", line, out);
    assert!(out.contains("april"), "`april` reversed/lost: {:?} -> {:?}", line, out);
    assert!(out.contains("14 "), "leading `14` reversed/lost: {:?} -> {:?}", line, out);
    // Relative line position preserved: `14` precedes `april`, which
    // precedes `1434`, in the emitted (logical) order.
    let p14 = out.find("14").expect("14 present");
    let papril = out.find("april").expect("april present");
    let p1434 = out.find("1434").expect("1434 present");
    assert!(p14 < papril && papril < p1434, "LTR sub-run order changed: {:?}", out);
    // Char count preserved — no glyph dropped or duplicated.
    assert_eq!(
        out.chars().count(),
        line.chars().count(),
        "char count changed: {:?} -> {:?}",
        line,
        out
    );
}

/// A pure-Arabic line (no embedded digit/Latin) hits the "mixed"
/// gate and is returned byte-for-byte identical — pins the
/// no-regression contract for `right_to_left_02` / Hebrew fixtures.
#[test]
fn reorder_mixed_rtl_line_pure_arabic_is_byte_identical() {
    let line = "هذا نص عربي خالص";
    assert_eq!(reorder_mixed_rtl_line(line), line);
}

/// A pure-English line is LTR-dominant (first strong char Latin),
/// fails the RTL gate, and is returned byte-for-byte identical.
#[test]
fn reorder_mixed_rtl_line_pure_english_is_byte_identical() {
    let line = "This is plain English 2024";
    assert_eq!(reorder_mixed_rtl_line(line), line);
}

/// An ambiguous / LTR-first mixed line (first strong char is Latin
/// even though Arabic appears later) is left unchanged — the
/// confidence gate only acts on RTL-dominant lines.
#[test]
fn reorder_mixed_rtl_line_ltr_first_is_unchanged() {
    let line = "Invoice رقم 123";
    assert_eq!(reorder_mixed_rtl_line(line), line);
}

/// Char count is preserved across a spread of mixed RTL inputs
/// (property-style spot check) — output is always a permutation.
#[test]
fn reorder_mixed_rtl_line_preserves_char_count() {
    for s in [
        "14 april 1434 ٤٣٤١",
        "هذا منتج Microsoft الجديد",
        "عام 2024 كان جيدا",
        "السعر 99 دولار",
    ] {
        let out = reorder_mixed_rtl_line(s);
        assert_eq!(
            out.chars().count(),
            s.chars().count(),
            "char count changed: {:?} -> {:?}",
            s,
            out
        );
    }
}

// ==========================================================================
// detect_visual_order_run — geometric visual-vs-logical detector
// ==========================================================================

#[test]
fn detect_visual_run_short_run_is_ambiguous() {
    // < 4 RTL letters → not enough signal.
    let three_chars = [('ק', 0.0), ('ר', 6.0), ('ח', 12.0)];
    assert_eq!(detect_visual_order_run(&three_chars), RunOrder::Ambiguous);
}

#[test]
fn detect_visual_run_hebrew_visual_order() {
    // Hebrew word "מקלדת" (keyboard, 5 letters) emitted in visual
    // order: leftmost glyph first in stream, ascending x.
    let visual = [
        ('מ', 0.0),
        ('ק', 6.0),
        ('ל', 12.0),
        ('ד', 18.0),
        ('ת', 24.0),
    ];
    assert_eq!(detect_visual_order_run(&visual), RunOrder::Visual);
}

#[test]
fn detect_visual_run_hebrew_logical_order() {
    // Same letters, logical order: rightmost glyph first in stream
    // (descending x — the PDF producer ran its own bidi pass before
    // drawing).
    let logical = [
        ('מ', 24.0),
        ('ק', 18.0),
        ('ל', 12.0),
        ('ד', 6.0),
        ('ת', 0.0),
    ];
    assert_eq!(detect_visual_order_run(&logical), RunOrder::Logical);
}

#[test]
fn detect_visual_run_arabic_main_block_visual() {
    // Arabic main block (U+0600-U+06FF), no Presentation Forms.
    // Ascending x → Visual.
    let visual = [('ع', 0.0), ('ر', 7.0), ('ب', 14.0), ('ي', 21.0)];
    assert_eq!(detect_visual_order_run(&visual), RunOrder::Visual);
}

/// Arabic Presentation Forms are judged by their positions like any
/// other RTL letter. This test used to assert the opposite —
/// that a run carrying one returns `Ambiguous` so the assembler's
/// code-point pass could own it. That left the decision to a heuristic
/// that reverses every pre-shaped run, which is wrong for a producer
/// that has already placed the shaped glyphs right to left; the
/// positions are the signal, and the range of the code points is not.
#[test]
fn detect_visual_run_presentation_forms_are_judged_by_position() {
    let ascending = [
        ('\u{FE80}', 0.0), // Hamza isolated form
        ('\u{FE91}', 7.0), // Beh initial form
        ('\u{FE9A}', 14.0),
        ('\u{FEAB}', 21.0),
    ];
    assert_eq!(detect_visual_order_run(&ascending), RunOrder::Visual);
    let descending = [
        ('\u{FE80}', 21.0),
        ('\u{FE91}', 14.0),
        ('\u{FE9A}', 7.0),
        ('\u{FEAB}', 0.0),
    ];
    assert_eq!(detect_visual_order_run(&descending), RunOrder::Logical);
}

#[test]
fn detect_visual_run_ties_are_ambiguous() {
    // All chars at the same x (degenerate). No monotonicity signal.
    let ties = [('ק', 5.0), ('ר', 5.0), ('ח', 5.0), ('ל', 5.0)];
    assert_eq!(detect_visual_order_run(&ties), RunOrder::Ambiguous);
}

#[test]
fn detect_visual_run_mixed_signal_is_ambiguous() {
    // 4 RTL letters: 1 ascending pair, 2 descending pairs. With
    // only 3 monotonic pairs (asc=1, desc=2, total=3), neither
    // direction reaches the 90 % floor → Ambiguous.
    let mixed = [('ק', 0.0), ('ר', 6.0), ('ח', 3.0), ('ל', 1.0)];
    assert_eq!(detect_visual_order_run(&mixed), RunOrder::Ambiguous);
}

#[test]
fn detect_visual_run_ignores_non_rtl_chars() {
    // Embedded LTR digit ("2024") between Hebrew letters — filtered
    // out before the monotonicity check. Hebrew chars still need
    // to be ≥4 and monotonic.
    let with_digit = [
        ('ק', 0.0),
        ('ר', 6.0),
        ('2', 12.0), // ignored
        ('ח', 18.0),
        ('ל', 24.0),
    ];
    assert_eq!(detect_visual_order_run(&with_digit), RunOrder::Visual);
}

#[test]
fn detect_visual_run_kerning_tolerance() {
    // Tiny x differences within 0.5pt → treated as ties; can't
    // be the dominant signal on their own. Four pairs where dx
    // ≈ 0.3pt → all ties → Ambiguous.
    let kerning_noise = [('ק', 0.0), ('ר', 0.3), ('ח', 0.6), ('ל', 0.9), ('מ', 1.2)];
    assert_eq!(detect_visual_order_run(&kerning_noise), RunOrder::Ambiguous);
}

// ==========================================================================
// wrap_rtl_isolates — UAX #9 §2.4 bidi-isolation markers (follow-up).
// ==========================================================================

#[test]
fn wrap_rtl_isolates_pure_ltr_is_identity() {
    // Pure-LTR English in an LTR block — nothing to wrap, byte-
    // identical output. This is the no-regression contract: LTR-
    // only documents must not gain any markers anywhere.
    for s in [
        "",
        "Hello, world!",
        "The article is about greetings, page 42.",
        "Multiple\nlines\nstay clean",
        "Numbers 123 and punctuation: !?.,;",
    ] {
        assert_eq!(wrap_rtl_isolates(s, false), s, "pure-LTR identity broken on {:?}", s);
    }
}

#[test]
fn wrap_rtl_isolates_rtl_run_in_ltr_block_gets_rli_pdi() {
    // Hebrew phrase embedded in English — expect U+2067 (RLI)
    // before the Hebrew run and U+2069 (PDI) after it. The
    // canonical example from the v0.3.55 plan.
    let line = "The article שלום עולם is greetings.";
    let out = wrap_rtl_isolates(line, false);
    // Markers present.
    assert!(out.contains('\u{2067}'), "RLI missing in {:?}", out);
    assert!(out.contains('\u{2069}'), "PDI missing in {:?}", out);
    // No LRI (we're in an LTR block — LTR runs need no marker).
    assert!(!out.contains('\u{2066}'), "unexpected LRI in {:?}", out);
    // Original Hebrew text preserved verbatim between markers.
    let rli_idx = out.find('\u{2067}').expect("RLI present");
    let pdi_idx = out.find('\u{2069}').expect("PDI present");
    assert!(rli_idx < pdi_idx, "RLI must precede PDI in {:?}", out);
}

#[test]
fn wrap_rtl_isolates_ltr_run_in_rtl_block_gets_lri_pdi() {
    // English brand name embedded in a Hebrew sentence — expect
    // U+2066 (LRI) before the English run and U+2069 (PDI) after.
    let line = "הספר Microsoft חדש";
    let out = wrap_rtl_isolates(line, true);
    assert!(out.contains('\u{2066}'), "LRI missing in {:?}", out);
    assert!(out.contains('\u{2069}'), "PDI missing in {:?}", out);
    // RLI must NOT appear — we're in an RTL block, RTL runs are
    // unmarked.
    assert!(!out.contains('\u{2067}'), "unexpected RLI in {:?}", out);
    let lri_idx = out.find('\u{2066}').expect("LRI present");
    let pdi_idx = out.find('\u{2069}').expect("PDI present");
    assert!(lri_idx < pdi_idx, "LRI must precede PDI in {:?}", out);
}

#[test]
fn wrap_rtl_isolates_pure_rtl_in_rtl_block_is_identity() {
    // All-Hebrew line in an RTL block — no LTR runs to isolate,
    // byte-identical output.
    let line = "שלום עולם";
    assert_eq!(wrap_rtl_isolates(line, true), line);
}

#[test]
fn wrap_rtl_isolates_no_double_wrap_on_repeated_runs() {
    // Two separate Hebrew runs in one English line — each wrapped
    // independently with its own RLI/PDI pair.
    let line = "First שלום middle עולם last";
    let out = wrap_rtl_isolates(line, false);
    let rli_count = out.chars().filter(|&c| c == '\u{2067}').count();
    let pdi_count = out.chars().filter(|&c| c == '\u{2069}').count();
    assert_eq!(rli_count, 2, "expected 2 RLIs in {:?}", out);
    assert_eq!(pdi_count, 2, "expected 2 PDIs in {:?}", out);
}

#[test]
fn wrap_rtl_isolates_preserves_char_count_modulo_markers() {
    // The wrapped output must contain every original char exactly
    // once — markers are additive, never destructive.
    let line = "abc שלום def";
    let out = wrap_rtl_isolates(line, false);
    let stripped: String = out
        .chars()
        .filter(|c| !matches!(*c, '\u{2066}' | '\u{2067}' | '\u{2068}' | '\u{2069}'))
        .collect();
    assert_eq!(stripped, line);
}
