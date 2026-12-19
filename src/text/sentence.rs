//! Where a sentence ends, in any script.
//!
//! Unicode's sentence-break property (UAX #29) names the characters that
//! end a sentence: `STerm` (`!`, `?`, `。`, `।`, `؟` …) and `ATerm` (`.`).
//! A paragraph's last line ending on one of them ends the sentence however
//! the script writes its full stop.

/// Whether `c` ends a sentence: a character of Unicode's `STerm` or
/// `ATerm` sentence-break class, in the scripts a page of text is set in.
pub(crate) fn ends_sentence(c: char) -> bool {
    matches!(
        c,
        '.' | '!' | '?'
            | '\u{0589}' // Armenian full stop
            | '\u{061F}' // Arabic question mark
            | '\u{06D4}' // Arabic full stop
            | '\u{0700}'..='\u{0702}' // Syriac
            | '\u{07F9}' // NKo exclamation
            | '\u{0964}' | '\u{0965}' // Devanagari danda, double danda
            | '\u{104A}' | '\u{104B}' // Myanmar
            | '\u{1362}' | '\u{1367}' | '\u{1368}' // Ethiopic
            | '\u{166E}' // Canadian syllabics full stop
            | '\u{17D4}' | '\u{17D5}' // Khmer
            | '\u{1803}' | '\u{1809}' // Mongolian
            | '\u{203C}' | '\u{203D}' | '\u{2047}'..='\u{2049}' // ‼ ‽ ⁇ ⁈ ⁉
            | '\u{3002}' // ideographic full stop
            | '\u{A4FF}' | '\u{A60E}' | '\u{A60F}' | '\u{A6F3}' | '\u{A6F7}'
            | '\u{FE12}' | '\u{FE52}' | '\u{FE56}' | '\u{FE57}' // vertical and small forms
            | '\u{FF01}' | '\u{FF0E}' | '\u{FF1F}' | '\u{FF61}' // full-width ！ ． ？ and ｡
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sentence_ends_of_every_script_end_a_sentence() {
        for c in [
            '.', '!', '?', '。', '！', '？', '।', '॥', '؟', '۔', '።', '၊', '។',
        ] {
            assert!(ends_sentence(c), "{c}");
        }
        for c in [',', ';', ':', '、', '，', '-', 'a', '河'] {
            assert!(!ends_sentence(c), "{c}");
        }
    }
}
