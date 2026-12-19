//! Numbers in any script: the digits a figure is written with, and the
//! marks that stand inside and around it.
//!
//! A table of figures, a list's number, a folio are recognised by their
//! digits, and a digit is not only `0`–`9`: Arabic-Indic, Devanagari, Thai
//! and full-width digits are Unicode decimal digits (`Nd`), and Chinese and
//! Japanese write figures with the ideographs Unihan gives a numeric value.

/// The CJK ideographs written as figures (Unihan `kPrimaryNumeric`): the
/// digits, the powers of ten, and the forms financial and simplified
/// writing use for them.
const CJK_NUMERALS: &[char] = &[
    '〇', '零', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千', '万', '萬',
    '億', '亿', '兆',
];

/// Whether `c` is a digit in any script: a Unicode number (`Nd`, `Nl`,
/// `No` — ASCII, Arabic-Indic, Devanagari, Thai and full-width digits among
/// them) or a CJK numeral.
pub(crate) fn is_digit(c: char) -> bool {
    c.is_numeric() || CJK_NUMERALS.contains(&c)
}

/// Whether `c` stands inside or beside a written number without being a
/// digit: a decimal or grouping separator (`.` `,` `'`, the Arabic decimal
/// and thousands separators, a thin or no-break space), a percent sign or a
/// sign, in their ASCII, Arabic and full-width forms.
pub(crate) fn is_number_mark(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | '\'' | '%' | '+' | '-'
            | '\u{2212}' // minus sign
            | '\u{066A}' // Arabic percent sign
            | '\u{066B}' // Arabic decimal separator
            | '\u{066C}' // Arabic thousands separator
            | '\u{2009}' // thin space
            | '\u{202F}' // narrow no-break space
            | '\u{00A0}' // no-break space
            | '\u{FF05}' // full-width percent
            | '\u{FF0B}' // full-width plus
            | '\u{FF0C}' // full-width comma
            | '\u{FF0D}' // full-width hyphen-minus
            | '\u{FF0E}' // full-width full stop
    )
}

/// Whether `c` separates the groups of a number's integer part: a comma, a
/// full stop (`1.234,56`), an apostrophe (`1'234`), a thin, narrow or
/// no-break space (`1 234`), or the Arabic thousands separator.
fn is_group_separator(c: char) -> bool {
    matches!(
        c,
        ',' | '.' | '\'' | '\u{2009}' | '\u{202F}' | '\u{00A0}' | ' ' | '\u{066C}' | '\u{FF0C}'
    )
}

/// Whether `c` separates a number's whole part from its fraction.
fn is_decimal_separator(c: char) -> bool {
    matches!(c, '.' | ',' | '\u{066B}' | '\u{FF0E}' | '\u{FF0C}')
}

/// Whether `t` is the magnitude of a figure — digits of any script, grouped
/// or not, with a fraction or not — after its sign, currency and percent
/// sign are taken off. Grouped digits run in threes after a first group of
/// one to three (`12,345,678`, `1.234.567`, `1 234`), or in twos before the
/// last three as Indian numbering groups them (`2,50,000`); a fraction
/// follows the other separator (`1.234,56`, `12,345.6`). An ungrouped whole
/// part stays short — seven digits — so a long identifier is not a figure.
pub(crate) fn is_magnitude(t: &str) -> bool {
    // Most words are not figures: answered from the characters alone, before
    // anything is collected — a figure holds a digit and nothing but digits
    // and separators.
    if !t.chars().any(is_digit)
        || !t
            .chars()
            .all(|c| is_digit(c) || is_group_separator(c) || is_decimal_separator(c))
    {
        return false;
    }
    let chars: Vec<char> = t.chars().collect();
    // Runs of digits and the separators between them.
    let mut runs: Vec<usize> = Vec::new();
    let mut seps: Vec<char> = Vec::new();
    let mut run = 0usize;
    for &c in &chars {
        if is_digit(c) {
            run += 1;
        } else if is_group_separator(c) || is_decimal_separator(c) {
            if run == 0 {
                return false;
            }
            runs.push(run);
            seps.push(c);
            run = 0;
        } else {
            return false;
        }
    }
    if run == 0 {
        return false;
    }
    runs.push(run);
    // A fraction: the last separator differs from the grouping before it,
    // or stands alone after a short whole part.
    let (whole, whole_seps) = match seps.last() {
        Some(&last)
            if is_decimal_separator(last)
                && (seps.len() == 1 && runs[runs.len() - 1] != 3
                    || seps[..seps.len() - 1].iter().any(|&s| s != last)
                    || seps.len() == 1 && runs[0] > 3) =>
        {
            (&runs[..runs.len() - 1], &seps[..seps.len() - 1])
        },
        _ => (&runs[..], &seps[..]),
    };
    if whole_seps.is_empty() {
        return whole[0] <= 7;
    }
    if whole_seps.iter().any(|&s| s != whole_seps[0]) {
        return false;
    }
    let (first, rest) = (whole[0], &whole[1..]);
    let (last, middle) = (rest[rest.len() - 1], &rest[..rest.len() - 1]);
    let western = (1..=3).contains(&first) && rest.iter().all(|&g| g == 3);
    let indian = (1..=2).contains(&first) && middle.iter().all(|&g| g == 2) && last == 3;
    western || indian
}

/// The zero of each run of ten decimal digits (Unicode `Nd`) in the Basic
/// Multilingual Plane: ASCII, Arabic-Indic, Extended Arabic-Indic, NKo, the
/// Indic scripts, Sinhala, Thai, Lao, Tibetan, Myanmar, Khmer, Mongolian,
/// Limbu, New Tai Lue, Tai Tham, Balinese, Sundanese, Lepcha, Ol Chiki,
/// Vai, Saurashtra, Kayah Li, Javanese, Myanmar extensions, Cham, Meetei
/// Mayek and the full-width forms.
const DIGIT_ZEROS: &[u32] = &[
    0x0030, 0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6,
    0x0D66, 0x0DE6, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80,
    0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0,
    0xFF10,
];

/// The value of `c` as a decimal digit of any script.
pub(crate) fn digit_value(c: char) -> Option<u32> {
    let cp = c as u32;
    DIGIT_ZEROS
        .iter()
        .find(|&&zero| (zero..zero + 10).contains(&cp))
        .map(|&zero| cp - zero)
}

/// The value of a figure written in CJK numerals up to ninety-nine (`三`,
/// `十`, `十二`, `二十`, `二十三`), as a list numbers its items.
pub(crate) fn cjk_numeral_value(t: &str) -> Option<u32> {
    let unit = |c: char| {
        "〇一二三四五六七八九"
            .chars()
            .position(|d| d == c)
            .map(|v| v as u32)
    };
    let chars: Vec<char> = t.chars().collect();
    match chars.as_slice() {
        [c] if *c == '十' => Some(10),
        [c] => unit(*c),
        ['十', c] => unit(*c).map(|v| 10 + v),
        [c, '十'] => unit(*c).map(|v| v * 10),
        [a, '十', b] => Some(unit(*a)? * 10 + unit(*b)?),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_digits_of_every_script_are_digits() {
        for c in ['7', '٧', '۷', '७', '๗', '７', '〇', '七', '十', '万'] {
            assert!(is_digit(c), "{c}");
        }
        for c in ['a', 'я', 'の', '河', '.', '%'] {
            assert!(!is_digit(c), "{c}");
        }
    }

    #[test]
    fn test_digits_and_numerals_have_their_values() {
        for (c, v) in [
            ('7', 7),
            ('٧', 7),
            ('७', 7),
            ('๗', 7),
            ('７', 7),
            ('၇', 7),
            ('៧', 7),
        ] {
            assert_eq!(digit_value(c), Some(v), "{c}");
        }
        assert_eq!(digit_value('a'), None);
        for (t, v) in [
            ("三", 3),
            ("十", 10),
            ("十二", 12),
            ("二十", 20),
            ("二十三", 23),
        ] {
            assert_eq!(cjk_numeral_value(t), Some(v), "{t}");
        }
        for t in ["", "河", "十十", "三四"] {
            assert_eq!(cjk_numeral_value(t), None, "{t}");
        }
    }

    #[test]
    fn test_figures_are_read_in_every_convention() {
        for t in [
            "12",
            "1234567",
            "12,345,678",
            "12,345.67",
            "1.234.567",
            "1.234,56",
            "1 234,5",
            "1'234.5",
            "2,50,000",
            "0.69",
            "٢٣",
            "١٢٣٬٤٥٦٫٧٨",
            "२,५०,०००",
            "一二三",
            "１２．５",
        ] {
            assert!(is_magnitude(t), "{t}");
        }
    }

    #[test]
    fn test_words_and_identifiers_are_not_figures() {
        for t in [
            "",
            "abc",
            "12a",
            "12345678",
            "1,23,4",
            "1..2",
            ".5,",
            "12,34,567,89",
            "2023-01-05",
        ] {
            assert!(!is_magnitude(t), "{t}");
        }
    }
}
