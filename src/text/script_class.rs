//! One classification of the East Asian scripts, for every decision that
//! turns on them.
//!
//! Word boundaries, number spacing, vertical-text assembly and table cell
//! joining each asked "is this character CJK?", each with its own list of
//! ranges, and the lists disagreed: one left out Hangul, another the
//! compatibility ideographs, another the later extensions. The answer a
//! character got depended on which question site met it first. The blocks
//! are named here once, after the Unicode block names, and each decision
//! asks the one of the combined questions below that it means.
//!
//! The distinction that matters most is Hangul. Chinese and Japanese are
//! written without spaces between words; Korean is written with them
//! (eojeol), so a gap between Hangul syllables is evidence of a word break,
//! and one between ideographs is not.

/// CJK Unified Ideographs, their extensions A to H, and the compatibility
/// ideographs.
pub(crate) fn is_han(c: char) -> bool {
    matches!(c as u32,
        0x3400..=0x4DBF      // Extension A
        | 0x4E00..=0x9FFF    // CJK Unified Ideographs
        | 0xF900..=0xFAFF    // Compatibility Ideographs
        | 0x20000..=0x2A6DF  // Extension B
        | 0x2A700..=0x2EBEF  // Extensions C to F
        | 0x2F800..=0x2FA1F  // Compatibility Ideographs Supplement
        | 0x30000..=0x323AF  // Extensions G and H
    )
}

/// Hiragana and katakana, the katakana phonetic extensions, and the
/// half-width katakana.
pub(crate) fn is_kana(c: char) -> bool {
    matches!(c as u32,
        0x3040..=0x309F      // Hiragana
        | 0x30A0..=0x30FF    // Katakana
        | 0x31F0..=0x31FF    // Katakana Phonetic Extensions
        | 0xFF66..=0xFF9F    // Half-width katakana
    )
}

/// Hangul syllables and jamo, in every form.
pub(crate) fn is_hangul(c: char) -> bool {
    matches!(c as u32,
        0x1100..=0x11FF      // Hangul Jamo
        | 0x3130..=0x318F    // Hangul Compatibility Jamo
        | 0xA960..=0xA97F    // Hangul Jamo Extended-A
        | 0xAC00..=0xD7AF    // Hangul Syllables
        | 0xD7B0..=0xD7FF    // Hangul Jamo Extended-B
        | 0xFFA0..=0xFFDC    // Half-width Hangul
    )
}

/// A precomposed Hangul syllable: one written word unit, as a line of
/// Korean text wraps between syllables. The jamo alone are letters of a
/// table or an alphabet, not the end of a wrapped word.
pub(crate) fn is_hangul_syllable(c: char) -> bool {
    matches!(c as u32, 0xAC00..=0xD7A3)
}

/// CJK symbols and punctuation (but not the ideographic space, U+3000, a
/// space like any other), and the full-width and half-width punctuation and
/// ASCII variants.
pub(crate) fn is_cjk_punctuation_or_fullwidth(c: char) -> bool {
    matches!(c as u32,
        0x3001..=0x303F      // CJK Symbols and Punctuation
        | 0xFF01..=0xFF60    // Full-width ASCII variants
        | 0xFF61..=0xFF65    // Half-width CJK punctuation
    )
}

/// An ideograph or kana: the characters of Chinese and Japanese text, which
/// take no spaces between words.
pub(crate) fn is_cjk_ideograph_or_kana(c: char) -> bool {
    is_han(c) || is_kana(c)
}

/// A character of a script written without spaces between words, with the
/// punctuation and full-width forms set among it: Chinese and Japanese, and
/// the scripts whose line breaks need a dictionary (UAX #14 class SA: Thai,
/// Lao, Khmer, Myanmar and the like). A gap between two of them is spacing
/// unless it is a separation of its own (`UNSPACED_SEPARATION_EM`). Hangul
/// is not one (see the module text).
pub(crate) fn is_spaceless_script_char(c: char) -> bool {
    is_cjk_ideograph_or_kana(c)
        || is_cjk_punctuation_or_fullwidth(c)
        || unicode_linebreak::break_property(c as u32)
            == unicode_linebreak::BreakClass::ComplexContext
}

/// The gap, in em, past which two characters of text written without
/// spaces are set apart: most of a full-width cell, the advance of the
/// ideographic space. Narrower gaps are the producer's spacing — a text
/// layer that places every glyph on its own, on a pitch wider than the
/// glyphs, leaves one between every pair. Text extractors close a word at
/// about this distance in every script (0.8 em in MuPDF).
pub(crate) const UNSPACED_SEPARATION_EM: f32 = 0.8;

/// The gap, in em, past which a pre-base vowel sign stands first in the next
/// syllable rather than after its consonant: less than a word space.
pub(crate) const PRE_BASE_SIGN_GAP_EM: f32 = 0.2;

/// The base a text's last character sits on: the nearest character before
/// it that is not itself a combining mark (a nukta or a second sign rides on
/// the same base). For `continues_cluster`'s `prev_base`.
pub(crate) fn base_before_last(text: &str) -> Option<char> {
    text.chars()
        .rev()
        .skip(1)
        .find(|&c| !unicode_normalization::char::is_combining_mark(c))
}

/// Whether `next`, drawn `gap_em` after `prev` (itself after `prev_base`),
/// belongs to the same grapheme cluster or syllable, so the gap is no word
/// break:
///
/// - `next` is a combining mark (General_Category M) or a zero-width joiner
///   or non-joiner, whatever the gap — but not a pre-base vowel sign more
///   than a word space on, which a producer mapping in visual order draws
///   first in the next syllable
///   (`complex_script_detector::is_pre_base_vowel_sign`), nor a mark more
///   than a word space after a character that is neither a letter nor a
///   mark, which is set on the glyph after it;
/// - or `prev` is a mark of a script's own (a vowel sign, virama, anusvara;
///   not an inherited accent) that sits on a letter of that script, and
///   `next` is a letter of that script: in the abugidas the marks shape the
///   syllable, the glyphs are reordered and repositioned, and the advances a
///   run carries do not end where its ink does, so the gap after such a
///   mark measures nothing, at any size. Not in a right-to-left script,
///   where a word may end on an optional point (Hebrew niqqud, Arabic
///   harakat) and a word gap follows; and not after a mark on a placeholder
///   (a character chart's dotted circle), whose next cell is no syllable of
///   it.
pub(crate) fn continues_cluster(
    prev_base: Option<char>,
    prev: char,
    next: char,
    gap_em: f32,
) -> bool {
    use unicode_normalization::char::is_combining_mark;
    use unicode_script::{Script, UnicodeScript};
    let opens_next_syllable = crate::text::complex_script_detector::is_pre_base_vowel_sign(next)
        && gap_em > PRE_BASE_SIGN_GAP_EM;
    // A mark drawn a word space after a symbol, digit or punctuation mark
    // (neither a letter nor a mark) is set on the glyph after it (the
    // `\not` overlay before `=`): nothing before it carries it, and taking
    // the gap for the inside of a cluster folded it into the symbol before
    // (`∥` and the slash read `∦`).
    let overlays_the_next =
        !prev.is_alphabetic() && !is_combining_mark(prev) && gap_em > PRE_BASE_SIGN_GAP_EM;
    if (is_combining_mark(next) && !opens_next_syllable && !overlays_the_next)
        || matches!(next, '\u{200C}' | '\u{200D}')
    {
        return true;
    }
    let script = prev.script();
    let rtl = |c: char| {
        matches!(
            unicode_bidi::bidi_class(c),
            unicode_bidi::BidiClass::R | unicode_bidi::BidiClass::AL
        )
    };
    is_combining_mark(prev)
        && !matches!(script, Script::Inherited | Script::Common)
        && prev_base.is_some_and(|b| b.is_alphabetic() && b.script() == script && !rtl(b))
        && next.is_alphabetic()
        && next.script() == script
}

/// An ideograph, kana or Hangul character: a character of Chinese, Japanese
/// or Korean text, for decisions that hold for all three, such as where
/// East Asian text meets Latin.
pub(crate) fn is_cjk_or_hangul(c: char) -> bool {
    is_cjk_ideograph_or_kana(c) || is_hangul(c)
}

/// A full-width or mathematical operator set inside East Asian text without
/// spaces (`25000≤Q＜40000`): its advance is wider than a Latin glyph's, so a
/// gap test alone would take its sides for word gaps.
pub(crate) fn is_fullwidth_or_math_op(c: char) -> bool {
    matches!(c,
        '\u{FF0B}' |                // ＋
        '\u{FF0D}' |                // －
        '\u{FF1A}' |                // ：
        '\u{FF1B}' |                // ；
        '\u{FF1C}'..='\u{FF1E}' |   // ＜ ＝ ＞
        '\u{2260}' |                // ≠
        '\u{2248}' |                // ≈
        '\u{2264}'..='\u{2265}'     // ≤ ≥
    )
}

/// The width of `text` in display columns (Unicode East Asian Width, UAX
/// #11): an ideograph, kana, Hangul syllable or full-width form takes two,
/// any other character one. A length bound in columns holds a line of
/// Chinese and a line of English set to the same measure alike, where a
/// count of characters made the Chinese half as long and a count of
/// segmented words twice as long.
pub(crate) fn display_columns(text: &str) -> usize {
    // No ASCII glyph is wide.
    if text.is_ascii() {
        return text.len();
    }
    text.chars().map(|c| if is_wide(c) { 2 } else { 1 }).sum()
}

/// How many display columns the glyphs of `text` take: a combining mark none,
/// a wide glyph two, the rest one; white space only where `with_spaces`.
pub(crate) fn display_columns_of(text: &str, with_spaces: bool) -> usize {
    if text.is_ascii() {
        return if with_spaces {
            text.len()
        } else {
            // `char::is_whitespace` on ASCII.
            text.bytes()
                .filter(|b| !matches!(b, b' ' | 0x09..=0x0D))
                .count()
        };
    }
    text.chars()
        .map(|c| {
            if !with_spaces && c.is_whitespace() {
                0
            } else if c.is_ascii() {
                // Never a combining mark, never wide.
                1
            } else if unicode_normalization::char::is_combining_mark(c) {
                0
            } else if is_wide(c) {
                2
            } else {
                1
            }
        })
        .sum()
}

/// Whether `c` is set wide (Unicode East Asian Width F or W, UAX #11): an
/// ideograph, kana, Hangul syllable or full-width form, a full em where a
/// font gives it its usual advance.
pub(crate) fn is_wide(c: char) -> bool {
    is_cjk_or_hangul(c) || matches!(c as u32, 0xFF01..=0xFF60 | 0xFFE0..=0xFFE6)
}

/// How many words `text` holds, by Unicode word segmentation (UAX #29)
/// within each space-separated token: a line of Chinese holds no space and a
/// dozen words, and a count of spaces called it one. Structure decisions
/// that weigh text by its words count them this way, so a rule reads the
/// same layout alike in every script.
pub(crate) fn word_count(text: &str) -> usize {
    use unicode_segmentation::UnicodeSegmentation;
    text.split_whitespace()
        .map(|token| {
            // No rule breaks between two ASCII letters (UAX #29 WB5), so an
            // ASCII token is one word.
            if token.is_ascii() {
                return 1;
            }
            let segments: Vec<&str> = token.split_word_bounds().collect();
            1 + segments
                .windows(2)
                .filter(|w| {
                    w[0].chars().next_back().is_some_and(char::is_alphabetic)
                        && w[1].chars().next().is_some_and(char::is_alphabetic)
                })
                .count()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Word counting without the ASCII shortcut: every token segmented.
    fn word_count_by_segmenting(text: &str) -> usize {
        use unicode_segmentation::UnicodeSegmentation;
        text.split_whitespace()
            .map(|token| {
                let segments: Vec<&str> = token.split_word_bounds().collect();
                1 + segments
                    .windows(2)
                    .filter(|w| {
                        w[0].chars().next_back().is_some_and(char::is_alphabetic)
                            && w[1].chars().next().is_some_and(char::is_alphabetic)
                    })
                    .count()
            })
            .sum()
    }

    #[test]
    fn test_ascii_words_are_counted_as_segmenting_them_counts() {
        let printable: Vec<char> = (0x20u8..0x7F).map(char::from).collect();
        let mut s = String::new();
        for &a in &printable {
            for &b in &printable {
                for &c in &printable {
                    for &d in &['a', '.', '\'', '1', '_'] {
                        s.clear();
                        s.extend([a, b, c, d]);
                        assert_eq!(word_count(&s), word_count_by_segmenting(&s), "{s:?}");
                    }
                }
            }
        }
    }

    /// Each block answers for itself, and the combined questions follow from
    /// the blocks.
    #[test]
    fn test_each_script_block_is_classified_once() {
        for c in [
            '中',
            '\u{3400}',
            '\u{F900}',
            '\u{20000}',
            '\u{2B740}',
            '\u{30000}',
        ] {
            assert!(is_han(c), "{c:?} is an ideograph");
            assert!(is_spaceless_script_char(c) && is_cjk_or_hangul(c));
        }
        for c in ['あ', 'カ', 'ｶ', '\u{31F0}'] {
            assert!(is_kana(c), "{c:?} is kana");
            assert!(is_spaceless_script_char(c));
        }
        for c in ['한', '\u{1100}', '\u{3131}', '\u{FFA1}'] {
            assert!(is_hangul(c), "{c:?} is Hangul");
            assert!(is_cjk_or_hangul(c));
            assert!(!is_spaceless_script_char(c), "Korean takes spaces between words");
            assert!(!is_cjk_ideograph_or_kana(c));
        }
        for c in ['。', '、', '！', '（'] {
            assert!(is_cjk_punctuation_or_fullwidth(c), "{c:?}");
            assert!(is_spaceless_script_char(c) && !is_cjk_or_hangul(c));
        }
        for c in ['a', '1', ' ', '\u{3000}', 'é', 'Ж'] {
            assert!(!is_cjk_or_hangul(c) && !is_spaceless_script_char(c), "{c:?}");
        }
        // Thai is written without word spaces too, but is not East Asian.
        assert!(!is_cjk_or_hangul('ก') && is_spaceless_script_char('ก'));
        assert!(is_fullwidth_or_math_op('≤') && !is_fullwidth_or_math_op('<'));
        assert!(is_hangul_syllable('한') && !is_hangul_syllable('\u{3131}'));
    }

    /// A sentence holds about as many words in every script.
    #[test]
    fn test_words_are_counted_alike_in_every_script() {
        assert_eq!(word_count("The quick brown fox"), 4);
        assert!(
            word_count("今天天气很好我们去公园") >= 8,
            "{}",
            word_count("今天天气很好我们去公园")
        );
        assert_eq!(word_count("Сегодня хорошая погода"), 3);
        assert_eq!(word_count(""), 0);
    }

    #[test]
    fn test_a_mark_continues_its_cluster_in_every_script() {
        // Vowel signs, viramas and tone marks after their base letters.
        for (base, mark) in [
            ('\u{0915}', '\u{093E}'), // Devanagari aa sign
            ('\u{0A95}', '\u{0ABE}'), // Gujarati aa sign
            ('\u{0B15}', '\u{0B4D}'), // Odia virama
            ('\u{0E81}', '\u{0EC8}'), // Lao tone mark
            ('\u{1000}', '\u{102C}'), // Myanmar aa sign
            ('\u{0F40}', '\u{0F72}'), // Tibetan i sign
        ] {
            assert!(continues_cluster(None, base, mark, 0.6), "{base} {mark}");
            assert!(continues_cluster(None, base, mark, 3.0), "{base} {mark} far");
        }
        // A letter after its script's own mark, on a letter of that script,
        // continues the syllable at any gap; the shaped run's advances do
        // not end where its ink does.
        assert!(continues_cluster(Some('\u{0A95}'), '\u{0ABE}', '\u{0A95}', 0.7));
        assert!(continues_cluster(Some('\u{092E}'), '\u{0902}', '\u{0938}', 1.2));
        assert!(continues_cluster(Some('\u{0BA9}'), '\u{0BC8}', '\u{0BA4}', 0.9));
        // The base of a sign after a nukta is the consonant under both.
        let before = "\u{09AC}\u{09BF}\u{09A1}\u{09BC}\u{09BE}";
        assert_eq!(base_before_last(before), Some('\u{09A1}'));
        assert!(continues_cluster(base_before_last(before), '\u{09BE}', '\u{09B2}', 0.6));
        // Two base letters do not, nor a Latin letter after an inherited
        // accent: those are left to the gap.
        assert!(!continues_cluster(Some('\u{0A95}'), '\u{0A95}', '\u{0A96}', 0.3));
        assert!(!continues_cluster(Some('e'), '\u{0301}', 't', 0.3));
        assert!(!continues_cluster(None, 'a', 'b', 0.0));
        // A word ending in a Hebrew point and the next a word gap on are two.
        assert!(!continues_cluster(Some('\u{05D1}'), '\u{05B8}', '\u{05D0}', 0.3));
        // A mark shown on a placeholder in a chart: its next cell is no syllable.
        assert!(!continues_cluster(Some('$'), '\u{11C30}', '\u{11C40}', 0.8));
        // A pre-base vowel sign a word gap on, mapped in visual order, opens
        // the next word; one drawn on its consonant stays with it.
        assert!(!continues_cluster(Some('\u{0995}'), '\u{09AE}', '\u{09BF}', 0.3));
        assert!(continues_cluster(None, '\u{0915}', '\u{093F}', -0.4));
        // A virama joins the next consonant into a conjunct.
        assert!(continues_cluster(Some('\u{0928}'), '\u{094D}', '\u{0926}', 0.25));
        // An overlay a word space after a symbol is set on the glyph after
        // it (`\not` before `=`), not folded into the symbol; drawn on the
        // symbol it is still that symbol's.
        assert!(!continues_cluster(None, '\u{2225}', '\u{0338}', 0.22));
        assert!(!continues_cluster(None, '7', '\u{0338}', 0.5));
        assert!(continues_cluster(None, '\u{2225}', '\u{0338}', -0.3));
        assert!(continues_cluster(None, 'e', '\u{0301}', 0.5));
        // A mark on a mark, and a joiner after a symbol, still continue.
        assert!(continues_cluster(None, '\u{0301}', '\u{0308}', 0.5));
        assert!(continues_cluster(None, '\u{2225}', '\u{200D}', 0.5));
    }

    #[test]
    fn test_text_without_word_spaces_is_known_by_its_line_break_class() {
        for c in [
            '中', 'か', '、', '\u{0E01}', '\u{0E81}', '\u{1780}', '\u{1000}',
        ] {
            assert!(is_spaceless_script_char(c), "{c}");
        }
        for c in ['가', 'a', '\u{0915}', '\u{3000}'] {
            assert!(!is_spaceless_script_char(c), "{c}");
        }
    }
}
