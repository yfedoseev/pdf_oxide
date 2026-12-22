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
